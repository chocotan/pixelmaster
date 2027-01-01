//! Full S1-S7 job using native source-owned materials and bounded window producers.
use super::{materials::{MaskBank,OccupancyReader}, *};
use crate::{aux::local_controls::{control_extent,LocalControlsPass},
    export::{moisture_consumer::{ConsumerEpoch,MaskProjection}, moisture_pyramid::PyramidEpoch,
        portrait_checkpoint::CheckpointEpoch, portrait_stream::{PortraitStreamPlan,StreamEpoch,StreamPins,SemanticReader},
        ExportJob,SourceReader,SourceDescriptor}, graph::node::fingerprint,
    passes::{beauty_makeup::*,portrait_beauty::{composition::{CompositionPlan,Operation},correction::CorrectionKey,
        resource_plan::MaskCoverage,statistics::{StatisticsKey,StatisticsMask,StatisticsOrigin}},
        s1_geometry::window::*,s2_denoise_dehaze::DenoiseDehazePass,s5_tone_local::hdr::NativeHdrParams,
        skin_tone::{SkinToneInputs,SkinMasks}}, texture_pool::{PoolTexture,TextureKey},
    uniforms::{RenderParams,portrait::PortraitParams,local::LocalControlRecord,local_color::LocalColorSidecars,color::ColorSidecars}};
use anyhow::{ensure,Result};
use pm_render_contract::{ElementType,RenderExtent,RenderPurpose,SourceEncoding};
use std::path::Path;
fn compiled_rules_pin()->[u8;32] {
    let source=include_bytes!("../../../../pm-render-contract/src/lib.rs");
    let mut pin=[0;32];
    for (i,word) in pin.chunks_exact_mut(8).enumerate(){word.copy_from_slice(&fingerprint(&("S3-rules8-current",i,source)).to_le_bytes());}
    pin
}

/// Inputs are the actual backend-packed controls, source sidecars and immutable job snapshot.
/// `consume` must finish encoding/atomic publication while these exact resources remain lent.
#[allow(clippy::too_many_arguments)]
pub fn with_product_renderer<C:JobSnapshotCurrent,R>(resources:ExportResourceBorrow<'_>,job:&ExportJob,
    params:RenderParams,portrait:PortraitParams,hdr:Option<NativeHdrParams>,curves:&ColorSidecars,
    records:&[LocalControlRecord],local_color:&LocalColorSidecars,directory:&Path,snapshot:&JobSnapshot,current:&C,
    consume:impl FnOnce(&mut dyn SourceReader,&mut ExportProductRenderer<'_,'_,C>)->Result<R>)->Result<R> {
    snapshot.validate()?;portrait.validate()?;curves.validate()?;
    let mut params = params;
    params.geometry.protect_body_background |= resources.sidecars.has_subject_warp();
    ensure!(resources.source.identity==(snapshot.revisions.source_id,snapshot.revisions.source_revision),"backend source differs from product snapshot");
    ensure!(params.geometry.tile_origin==[0,0]&&job.plan().roi_origin()==[0,0]
        &&job.plan().canvas()==job.plan().output_extent(),"production file export requires the complete canvas");
    let native=&resources.witness.sidecars;
    ensure!(native.portrait_mask==snapshot.revisions.sidecars.face_mask&&native.ai_mask==snapshot.revisions.sidecars.ai_mask
        &&native.repair==snapshot.revisions.sidecars.inpaint,"backend actual masks/repair differ from snapshot");
    let (face_material,(semantic_metadata,semantic_bytes))=resources.sidecars.export_mask_banks();
    let hlf_material=resources.sidecars.export_hlf_materials();
    let eye_bank=resources.sidecars.export_eye_highlight();
    let eyelight=resources.sidecars.export_eyelight();
    let light_active=portrait.makeup.eyelight.active();
    let skin_bank=resources.sidecars.export_skin_texture();
    if let Some(bank)=&skin_bank {
        ensure!(bank.full_extent==params.geometry.full_size,"skin texture bank and export source differ");
    }
    let has_face=face_material.is_some();
    let selected=match portrait.skin.active_face {crate::uniforms::skin::ActiveFace::All=>-1,crate::uniforms::skin::ActiveFace::Index(i)=>i as i32};
    ensure!(!has_face||native.active_face==selected,"packed active face differs from the actual published portrait bank");
    ensure!(has_face||portrait.is_identity(),"active portrait controls require the actual published face bank");
    let missing_revision=fingerprint(&(snapshot.pins.ai_aux,"source-owned absent face bank")).max(1);
    let (face_metadata,face_bytes)=face_material.unwrap_or((crate::aux::local_controls::MaskMetadata {width:1,height:1,channels:4},std::sync::Arc::from([0u8;4])));
    let face_revision=if has_face{native.portrait_mask}else{missing_revision};
    let semantic_revision=if semantic_metadata.is_semantic(){native.ai_mask}else{0};
    let mut face=MaskBank::new_host(&resources,face_metadata,face_bytes,face_revision)?;
    let hlf_bank=if let Some((meta,bytes,_,rev,_))=&hlf_material {
        Some(MaskBank::new_host(&resources,*meta,bytes.clone(),*rev)?)
    } else {None};
    let mut semantics=if semantic_metadata.is_semantic(){Some(MaskBank::new_host(&resources,semantic_metadata,semantic_bytes,semantic_revision)?)}else{None};
    let has_coverage=has_face&&face.bytes.iter().any(|v|*v>0);
    let beauty_coverage=has_coverage||(portrait.skin_texture_active()&&skin_bank.as_ref().is_some_and(|b|!b.faces.is_empty()||b.global_grid.is_some()));
    let has_skin=has_face&&face.bytes.chunks_exact(4).any(|p|p[0].max(p[2])>0&&p[1]<255);
    let source_id=snapshot.revisions.source_id;
    let original_descriptor=resources.source_input_descriptor(&portrait,hdr.is_some());
    let ExportResourceBorrow {context:ctx,pool,registry,source,assets:old_assets,ledger,sidecars,..}=resources;
    let mut linear_original=OriginalLinearReader::new(source);
    let factory=SourceMipFactory::new(ctx)?;
    let mip_edge = job.plan().core_edge().min(512);
    let mut mips=factory.prepare(ctx,pool,&mut linear_original,0,directory,mip_edge,ledger.clone(),snapshot,current)?;
    let guide=prepare_detail_guide(ctx,pool,&DenoiseDehazePass::new_f32(&ctx.device),&mut mips.guide,
        original_descriptor.extent,mips.guide_level,ledger.clone(),snapshot,current)?;
    let tone_statistics=measure_tone_statistics(&mut linear_original,snapshot,current)?;
    let mut original:Box<dyn SourceReader+'_>=if original_descriptor.element_type==ElementType::F16 {
        Box::new(super::mips::OriginalLinear16Reader::new(source))}else{Box::new(OriginalLinearReader::new(source))};
    let statistics_key=StatisticsKey::new([source_id,snapshot.revisions.source_revision],snapshot.revisions.source_analysis_revision,
        face_revision,semantic_revision,portrait.skin.active_face,StatisticsOrigin::Original)?;
    fn bank_mask(bank:&MaskBank)->StatisticsMask<'_> {StatisticsMask {extent:[bank.metadata.width,bank.metadata.height],channels:bank.metadata.channels,bytes:&bank.bytes}}
    let statistics=measure_global_portrait_statistics(&mut mips.guide,mips.guide_level,
        Some(bank_mask(&face)),semantics.as_ref().map(bank_mask),statistics_key,ledger.clone(),snapshot,current)?;
    let poses=semantics.as_ref().map(|s|measure_original_poses(s.metadata,&s.bytes,params.geometry.full_size,ledger.clone(),snapshot,current)).transpose()?;
    drop(mips);
    current.check(snapshot,ExportPoint::BeforeUpload)?;
    let tone=crate::uniforms::local::tone_records(records)?;
    let active_local=!tone.is_empty();
    if active_local {
        sidecars.ensure_resident(ctx,pool,source.identity)?;
    }
    sidecars.ensure_warp(ctx,pool,source.identity,params.geometry.full_size)?;
    let warp=sidecars.warp_texture().map(|t|(t.texture.clone(),t.revision));
    sidecars.ensure_optical_lut(ctx,pool,source.identity)?;
    let optical_lut=sidecars.optical_lut_snapshot();
    if params.relight.is_active() {
        sidecars.ensure_relight_sidecar(ctx,pool,source.identity)?;
    }
    let relight_sidecar=sidecars.relight_snapshot();
    let _person_host=Reservation::new(ledger.clone(),crate::export::portrait_checkpoint::CheckpointMemory {
        host_bytes:if params.geometry.needs_person_mask()&&sidecars.export_person_host_bytes()==0&&semantic_metadata.is_semantic() {
            u64::from(semantic_metadata.width)*u64::from(semantic_metadata.height)*4}else{0},..Default::default()})?;
    let person=if params.geometry.needs_person_mask() {sidecars.person_mask(ctx,pool,source.identity)?.map(|t|(t.texture.clone(),t.revision))}else{None};
    let color=match sidecars.local_color(ctx,pool,source.identity,records,local_color)? {
        Some(c)=>Some(c),
        None if params.color.vignette_extra[3]>1e-4&&params.color.calibration_sat[3]>1e-4 => {
            sidecars.ai_skin_mask_bindings(ctx,pool,source.identity)?
        }
        None=>None,
    };
    let records=tone.as_ref();
    let mut repair=sidecars.repair_frame(ctx,pool)?;
    if let Some(r)=repair.as_mut(){r.strength=portrait.beauty.repair[0].max(0.); }
    let accepted=repair.as_ref().map(|r|crate::aux::repair::AcceptedRepairs::new(r.epoch,
        r.bundle.mapping_descriptor(r.epoch.source_id,r.epoch.inpaint_revision)?,&r.bundle.bytes)).transpose()?;
    let repair_canvas=||repair.as_ref().zip(accepted.as_ref()).map(|(r,a)|RepairCanvas {accepted:a,atlas:&r.atlas,metadata:&r.metadata,strength:r.strength,epoch:r.epoch});
    let warp_window=warp.as_ref().map(|(t,v)|GeometryWindowTexture::new(&ctx.device,t,*v));
    let person_window=person.as_ref().map(|(t,v)|GeometryWindowTexture::new(&ctx.device,t,*v));
    let optical_window=optical_lut.as_ref().map(|o|o.binding(&ctx.device));
    let mut temporary:Vec<PoolTexture>=vec![];
    let result=(|| {
        let local=if active_local {
            let (ai,custom)=sidecars.masks();
            let source_target=(params.geometry.full_size[0],params.geometry.full_size[1]);
            let extent=control_extent(source_target,ai.metadata,custom.map(|m|m.metadata),RenderPurpose::ExportTile)?;
            let key=TextureKey {width:extent.0,height:extent.1,format:wgpu::TextureFormat::Rgba32Float};
            temporary.push(pool.acquire_array(&ctx.device,key,crate::uniforms::local::LOCAL_CONTROL_LAYERS)?);let controls=temporary.last().unwrap().texture.clone();
            temporary.push(pool.acquire(&ctx.device,key)?);let weight=&temporary.last().unwrap().texture;
            let _buffers=pool.reserve_external(32+records.len().max(1)as u64*std::mem::size_of::<LocalControlRecord>()as u64)?;
            let mut encoder=ctx.device.create_command_encoder(&Default::default());
            LocalControlsPass::new_cached(&ctx.device,ctx.pipeline_cache()).encode(&ctx.device,&mut encoder,ai,custom,records,
                source_target,RenderPurpose::ExportTile,&controls,weight)?;
            current.check(snapshot,ExportPoint::BeforeSubmit)?;ctx.check()?;ctx.queue.submit([encoder.finish()]);ctx.device.poll(wgpu::Maintain::Wait);ctx.check()?;
            if color.is_none() {
                sidecars.release_mask_banks(pool)?;
            }
            Some(controls)
        }else{None};
        let mip=WholeSourceMip {extent:params.geometry.full_size,level:0};
        let face_hlf_plan=if let Some((_,_,regions,rev,body_planned))=&hlf_material {
            crate::passes::portrait_beauty::hlf_math::project_face_hlf_regions(
                regions,
                params.geometry.full_size,
                params.geometry.canvas_size,
                [0,0],
                params.geometry.canvas_size,
                params.geometry.crop_affine,
                *rev,
                *body_planned,
            )
        } else {
            crate::passes::portrait_beauty::hlf_math::FaceHlfPlan::LegacyFullFrame
        };
        let composition=CompositionPlan::with_skin_texture(
            params.geometry.canvas_size[0],
            params.geometry.canvas_size[1],
            params.geometry.canvas_size[0],
            params.geometry.canvas_size[1],
            &portrait.beauty,
            if beauty_coverage{MaskCoverage::Present}else{MaskCoverage::Empty},
            false,
            face_hlf_plan,
            [0,0],
            skin_bank.as_deref(),
            &portrait.skin_texture_overrides,
            params.geometry.crop_affine,
        )?;
        // A zero override or missing material must not change upstream precision.
        let s3_active=!composition.is_identity();
        let s3_wide=s3_active&&crate::passes::portrait_beauty::composition::needs_wide_input(&portrait.beauty);
        let local_dehaze=records.iter().any(|r|r.values[9]!=0.);
        let s2_active=params.denoise.global_active()||local_dehaze;
        let portrait_active=!portrait.skin.is_identity();
        let s1_wide=hdr.is_some()||source.is_f32()||s3_wide||((has_coverage||light_active)&&portrait_active&&!s2_active)||repair.is_some()||source.alpha_is_wide();
        let s1_format=if s1_wide{wgpu::TextureFormat::Rgba32Float}else{wgpu::TextureFormat::Rgba16Float};
        let s2_format=if hdr.is_some()||s3_wide{wgpu::TextureFormat::Rgba32Float}else{wgpu::TextureFormat::Rgba16Float};
        let working_format=if has_skin&&!portrait.skin.is_identity()||s3_wide {wgpu::TextureFormat::Rgba32Float}
            else if s2_active{s2_format}else{s1_format};
        let optical_key=optical_lut.as_ref().map(|o|(o.revision,o.content_hash));
        let prepared_revision=fingerprint(&(format!("{snapshot:?}{params:?}"),optical_key,"S2-global-prepared-f32")).max(1);
        let prepared=S1S2Factory::for_precision(ctx,pool,ledger.clone(),s1_format,s2_format)?.prepare_with_optical(pool,original.as_mut(),params.geometry,mip,job.plan(),prepared_revision,
            &guide,&tone_statistics,params.denoise,warp_window,person_window,optical_window,local.as_ref().filter(|_|local_dehaze),repair_canvas(),directory,ledger.clone(),snapshot,current)?;
        let requires_moisture=composition.operations().iter().any(|o|matches!(o,Operation::Moisture {..}));
        // Only S3 consumes this window reader. Leave S4/S6 and their original
        // skin statistics/owner selection on the untouched face bank.
        let mut face_reader=face.reader(source_id).with_face_exclusion(sidecars.face_skin_exclusion())?;
        let mut hlf_reader=if composition.uses_hlf_mask() {hlf_bank.as_ref().map(|b|b.reader(source_id))} else {None};
        let mut semantic_reader=semantics.as_ref().map(|s|s.reader(source_id));
        let rectangles=repair.as_ref().map(|r|r.bundle.header.patches.iter().map(|p|p.source_rect).collect::<Vec<_>>()).unwrap_or_default();
        let occupancy_extent=if rectangles.is_empty(){RenderExtent {width:1,height:1}}else{original_descriptor.extent};
        let mut occupancy=OccupancyReader {descriptor:SourceDescriptor {extent:occupancy_extent,identity:(source_id,snapshot.revisions.sidecars.inpaint.max(1)),
            encoding:SourceEncoding::GammaSrgb,element_type:ElementType::U8},rectangles};
        let prepared_epoch=CheckpointEpoch {key:CorrectionKey {source_id,source_revision:snapshot.revisions.source_revision,mask_revision:face_revision,
            geometry_revision:prepared.source_fields.descriptor().identity.1,repair_revision:snapshot.revisions.sidecars.inpaint,canvas:params.geometry.canvas_size},
            analysis_revision:snapshot.revisions.source_analysis_revision,prepared_revision,mip_level:guide.mip_level,mip_revision:snapshot.revisions.source_analysis_revision,mip_extent:guide.source.extent};
        let pins=StreamPins {source:snapshot.pins.source,provider:snapshot.pins.provider,model:snapshot.pins.model,executable:snapshot.pins.executable,
            assets:snapshot.pins.assets,shader:snapshot.pins.shaders,ai_aux:snapshot.pins.ai_aux,tensor:snapshot.pins.tensor,upstream_params:snapshot.pins.prepared,
            rules8_current:compiled_rules_pin(),device_revision:fingerprint(&snapshot.pins.device).max(1)};
        let moisture=requires_moisture.then(||ConsumerEpoch {pyramid:PyramidEpoch {prepared:prepared_epoch.clone(),working_revision:fingerprint(&(prepared_revision,"S3-moisture-working")).max(1),
            upstream_params:pins.upstream_params,upstream_arithmetic:snapshot.pins.shaders},mask:SourceReader::descriptor(&face_reader),fields:Some(prepared.source_fields.descriptor()),
            projection:MaskProjection::SourceFields,amount_bits:[portrait.beauty.moisturize[0].max(0.).to_bits(),portrait.beauty.moisturize[1].max(0.).to_bits()],
            output_revision:fingerprint(&(prepared_revision,"S3-moisture-output")).max(1),device_revision:pins.device_revision,source_hash:pins.source,rules8_current:pins.rules8_current,
            provider_hash:pins.provider,model_hash:pins.model,shader_hash:pins.shader});
        let epoch=StreamEpoch {prepared:prepared_epoch,source:prepared.scene.descriptor(),face_body:SourceReader::descriptor(&face_reader),hlf_mask:hlf_reader.as_ref().map(SourceReader::descriptor),fields:prepared.source_fields.descriptor(),
            occupancy:occupancy.descriptor,semantics:semantic_reader.as_ref().map(SemanticReader::descriptor),statistics:statistics_key,pins,params_bits:StreamEpoch::parameter_bits(&portrait.beauty),
            output_revision:StreamEpoch::composition_revision(prepared_revision, composition.skin_revision),moisture};
        let edge=job.plan().tiles().next().unwrap().region.extent.width.min(512);
        let plan=PortraitStreamPlan::new(composition,epoch,edge)?;
        let mut candidate=prepared.run_portrait(ctx,pool,&plan,&mut face_reader,hlf_reader.as_mut().map(|r|r as &mut dyn crate::export::moisture_consumer::VerifiedReader),&mut occupancy,
            semantic_reader.as_mut().map(|r|r as &mut dyn SemanticReader),statistics.statistics.as_ref(),directory,ledger.clone(),current)?;
        let mut scene=candidate.output()?;let prepared_window_pixels=scene.max_window_pixels();
        let assets_plan=MakeupResourcePlan::new(1,1,&Default::default(),false)?;
        let assets=if let Some(a)=old_assets {a}else {
            temporary.push(pool.acquire(&ctx.device,assets_plan.keys[0])?);let curves=temporary.last().unwrap().texture.clone();
            temporary.push(pool.acquire_array(&ctx.device,assets_plan.keys[1],2)?);[curves,temporary.last().unwrap().texture.clone()]
        };
        temporary.push(pool.acquire(&ctx.device,assets_plan.keys[2])?);let raw=temporary.last().unwrap().texture.clone();
        temporary.push(pool.acquire(&ctx.device,assets_plan.keys[3])?);let horizontal=temporary.last().unwrap().texture.clone();
        let makeup_assets=MakeupResources {curves:&assets[0],contour:&assets[1],catchlight_raw:&raw,catchlight_horizontal:&horizontal};
        let _upload=pool.reserve_external(139264)?;makeup_assets.upload_assets(&ctx.queue)?;ctx.queue.submit([]);ctx.device.poll(wgpu::Maintain::Wait);ctx.check()?;drop(_upload);
        let need_masks_gpu=has_face&&((!portrait.skin.is_identity()&&has_skin)||(!portrait.makeup.is_identity()&&(has_coverage||light_active)));
        face.prepare_gpu(ctx,pool,need_masks_gpu,None)?;
        if let Some(sem)=semantics.as_mut() {
            let shared=sidecars.resident_ai().filter(|m|m.metadata==sem.metadata);
            sem.prepare_gpu(ctx,pool,need_masks_gpu,shared)?;
        }
        let producer=MakeupTileProducerKey {source_id,source_epoch:snapshot.revisions.source_revision,source_fields:source_fields_producer_with_optical(snapshot,params.geometry,mip,optical_window)?,
            semantics:semantic_revision,selected_face:face_revision,makeup_pose:fingerprint(&(format!("{poses:?}"),eye_bank.as_ref().map(|b|b.revision()),eyelight.as_ref().map(|b|b.revision()))),input_domain:fingerprint(&(format!("{snapshot:?}{params:?}{portrait:?}{hdr:?}"),optical_key))};
        let boundary=if hdr.is_some(){MakeupBoundary::NativeDisplaySrgbF32}else if working_format==wgpu::TextureFormat::Rgba16Float {MakeupBoundary::LegacyLinearF16}else{MakeupBoundary::LegacyLinearF32};
        let windows=ProductWindows {full_source:params.geometry.full_size,full_canvas:params.geometry.canvas_size,mip,boundary,makeup:portrait.makeup,has_coverage,producer};
        let skin=SkinToneInputs {masks:has_face.then(||SkinMasks {face:face.packed(),semantics:semantics.as_ref().map(MaskBank::packed),active_face:portrait.skin.active_face,has_skin}),
            geometry:None,statistics:statistics.statistics.as_ref().map(|s|s.mean()),revision_hash:producer.input_domain};
        let makeup_slot_mask = semantics.as_ref().map_or(0u64, |s| {
            crate::sidecars::portrait::resolve_selected_slot_mask(
                portrait.makeup.active_face,
                [face.metadata.width, face.metadata.height],
                &face.bytes,
                [s.metadata.width, s.metadata.height],
                s.metadata.channels,
                &s.bytes,
            )
        });
        let makeup=MakeupTileInputs {full_source:params.geometry.full_size,producer,mask_owner:&ctx.device,
            masks:MakeupMasks {face:face.packed(),semantics:semantics.as_ref().map(MaskBank::packed),active_face:portrait.makeup.active_face,has_coverage},poses,eye_highlight:eye_bank.as_deref()};
        let mut renderer=ExportProductRenderer::for_precision(ctx,ProductResources {pool,registry,original_mip:original_descriptor,prepared_scene:&mut scene,prepared_window_pixels,
            warp:warp_window,person:person_window,optical_lut:optical_window,relight_sidecar:relight_sidecar.as_ref(),guide:&guide,statistics:&tone_statistics,local_controls:local.as_ref(),local_color:color.as_ref(),skin,makeup,makeup_assets,
            repair:repair_canvas(),curves},params,portrait,hdr,windows,ledger.clone(),snapshot,current,s1_format,working_format)?
            .with_makeup_slot_mask(makeup_slot_mask,eyelight.as_deref());
        consume(original.as_mut(),&mut renderer)
    })();
    if result.is_err() {ctx.queue.submit([]);ctx.device.poll(wgpu::Maintain::Wait);}
    for texture in temporary {pool.recycle(texture);}
    result
}
