use super::{renderer::ExportProductRenderer,source_windows::{GatheredOriginal,ProductSourceWindows},
    checked_reader::CheckedReader,prepare::copy_core,gpu,ExportPoint,JobSnapshotCurrent,Reservation};
use crate::{export::{portrait_checkpoint::CheckpointMemory,RenderedTile,ResourceRequirements,
    SourceWindow,SourceWindowData,TilePixels,TileRenderer,TileRequest},graph::node::RenderPassNode,
    passes::{beauty_makeup::{MakeupResources,MakeupTileBudget,MakeupTileImages,MakeupTileTexture},
    s1_geometry::window::{GeometryWindowTexture,SourceWindowBudget},s5_tone_local::{ToneAux,hdr::NativeToneOutput},
    s7_color_finish::hdr::NativeColorInputs},texture_pool::TextureKey};
use anyhow::{ensure,Result};
use pm_render_contract::{ElementType,RenderExtent};
use std::sync::atomic::AtomicBool;

impl<'a,'ctx,C:JobSnapshotCurrent> ExportProductRenderer<'a,'ctx,C> {
    pub fn source_windows(&self)->ProductSourceWindows<'a,'ctx,C> {
        ProductSourceWindows {ctx:self.ctx,pool:self.pool.clone(),factory:self.s1.clone(),binding:self.binding.clone(),windows:self.windows.clone(),
            original:self.original,geometry:self.params.geometry,warp:self.warp,person:self.person,optical_lut:self.optical_lut,ledger:self.ledger.clone(),snapshot:self.snapshot,current:self.current}
    }
    fn texture_keys(&self,request:&TileRequest<'_>)->Result<Vec<TextureKey>> {
        let p=self.windows.plan(request.tile)?;let w=p.source_window.extent;let core=p.output_window.extent;let wide=[w[0]+8,w[1]+8];
        let f32key=|size:[u32;2]|TextureKey {width:size[0],height:size[1],format:wgpu::TextureFormat::Rgba32Float};
        let mut keys=[wide,wide,w,w,w,w,w,w,w,w,core,core,core,core,core,[1,1],[1,1],core].map(f32key).to_vec();
        keys[0].format=self.s1_format;keys[3].format=self.s1_format;keys[12].format=self.s1_format;
        keys[8].format=self.tone_format;keys[17].format=self.tone_format;
        keys[9].format=wgpu::TextureFormat::R32Float;keys[10].format=self.windows.boundary.output_format();
        keys[13].format=wgpu::TextureFormat::R32Float;keys[14].format=if self.hdr.is_some(){wgpu::TextureFormat::Rgba32Float}else{wgpu::TextureFormat::Rgba8Unorm};
        [keys[15],keys[16]]=p.scratch_keys();
        if self.repair.is_some(){keys.extend([wide,wide,w].map(f32key));}
        Ok(keys)
    }
}
impl<C:JobSnapshotCurrent> TileRenderer for ExportProductRenderer<'_,'_,C> {
    fn resources(&self,r:&TileRequest<'_>)->Result<ResourceRequirements> {
        self.current.check(self.snapshot,ExportPoint::BeforeTile)?;self.ctx.check()?;
        ensure!(r.source==self.original && (r.output.format()==crate::export::ExportFormat::HdrRgba32Float)==self.hdr.is_some(),"product request source/domain differs");
        if let Some(hdr)=&self.hdr {
            ensure!(r.output.hdr().is_some_and(|m|m.peak_linear.to_bits()==hdr.peak().to_bits()),"product output/native HDR headroom contract differs");
        }
        let binding=self.binding.borrow();let binding=binding.as_ref().ok_or_else(||anyhow::anyhow!("product original tap proof was not planned"))?;
        ensure!(binding.window()==r.window,"product gather does not match the actual S1 proof");
        let source=r.window.byte_len(r.source)? as u64;
        let p=self.windows.plan(r.tile)?;let wp=p.source_window.pixels();
        let working=self.texture_keys(r)?.iter().map(|k|u64::from(k.width)*u64::from(k.height)*match k.format {wgpu::TextureFormat::Rgba32Float=>16,wgpu::TextureFormat::Rgba16Float=>8,_=>4}).sum::<u64>();
        Ok(ResourceRequirements {resident_gpu_bytes:self.pool.borrow().allocated_bytes(),working_gpu_bytes:working+source+65536+crate::lut_registry::DEFAULT_LUT_BUDGET,
            upload_staging_gpu_bytes:source+wp*16,readback_slots:1,resident_host_bytes:0,
            working_host_bytes:source*2+wp*32+self.curves.packed_byte_len()+65536})
    }
    fn render(&mut self,r:&TileRequest<'_>,source:SourceWindowData<'_>)->Result<RenderedTile> {
        self.current.check(self.snapshot,ExportPoint::BeforeUpload)?;self.prepared_scene.verify()?;
        let p=self.windows.plan(r.tile)?;let w=p.source_window;let core=p.output_window;let offset=[core.origin[0]-w.origin[0],core.origin[1]-w.origin[1]];
        let descriptor=self.prepared_scene.descriptor();
        ensure!(descriptor.element_type==ElementType::F32 && descriptor.identity.0==self.snapshot.revisions.source_id
            && descriptor.extent==RenderExtent {width:self.windows.full_canvas[0],height:self.windows.full_canvas[1]},"not actual prepared global S3 F32 scene");
        let keys=self.texture_keys(r)?;let ctx=self.ctx;let mut pool=self.pool.borrow_mut();
        let tile_budget=p.preflight(&mut pool,MakeupTileBudget {external_gpu_bytes:0,additional_asset_bytes:crate::lut_registry::DEFAULT_LUT_BUDGET,
            upload_bytes:0,readback_bytes:0,resident_host_bytes:0,transient_host_bytes:0,host_limit:u64::MAX})?;
        let binding=self.binding.borrow_mut().take().ok_or_else(||anyhow::anyhow!("missing original S1 tap proof"))?;
        ensure!(binding.window()==source.window && source.descriptor==self.original,"original gather/proof differs");
        let n=source.window.byte_len(self.original)? as u64;let pitch=(u64::from(source.window.extent.width)*16).div_ceil(256)*256;
        let _s1_host=Reservation::new(self.ledger.clone(),CheckpointMemory {host_bytes:n+pitch*u64::from(source.window.extent.height)+176,..Default::default()})?;
        let result=gpu::with_textures(ctx,&mut pool,&keys,|pool,t| {
            let stop=AtomicBool::new(false);let mut original=GatheredOriginal {data:source};
            let mut checked=CheckedReader::new(&mut original,self.current,self.snapshot,&stop);
            let result=self.s1.render_with_optical(ctx,pool,&binding,&mut checked,GeometryWindowTexture::new(&ctx.device,&t[0].texture,self.snapshot.revisions.params_revision),
                Some(GeometryWindowTexture::new(&ctx.device,&t[1].texture,self.windows.producer.source_fields)),self.warp,self.person,self.optical_lut,
                SourceWindowBudget {resident_host_bytes:0,host_limit:u64::MAX},&stop);
            checked.finish(result)?;
            let mut encoder=ctx.device.create_command_encoder(&Default::default());
            copy_core(&mut encoder,&t[1].texture,&t[2].texture,[4,4]);copy_core(&mut encoder,&t[0].texture,&t[3].texture,[4,4]);
            // Submit the coordinate copies before S4 consumes them.
            self.current.check(self.snapshot,ExportPoint::BeforeSubmit)?;ctx.queue.submit([encoder.finish()]);ctx.device.poll(wgpu::Maintain::Wait);ctx.check()?;
            let _gather=Reservation::new(self.ledger.clone(),CheckpointMemory {host_bytes:w.pixels()*16,..Default::default()})?;
            let mut prepared=vec![0;w.pixels()as usize*16];
            self.current.check(self.snapshot,ExportPoint::BeforeGather)?;
            for dy in 0..w.extent[1] {
                let mut x = 0;
                while x < w.extent[0] {
                    let width = u64::from(w.extent[0]-x).min(self.prepared_window_pixels) as u32;
                    let at = (dy as usize*w.extent[0] as usize+x as usize)*16;
                    self.current.check(self.snapshot,ExportPoint::BeforeGather)?;
                    self.prepared_scene.read_window(SourceWindow {origin:[w.origin[0]+x,w.origin[1]+dy],extent:RenderExtent {width,height:1}},
                        &mut prepared[at..at+width as usize*16])?;
                    x += width;
                }
            }
            self.prepared_scene.verify()?;ensure!(self.prepared_scene.descriptor()==descriptor,"S3 source changed during gather");
            self.current.check(self.snapshot,ExportPoint::AfterGather)?;
            gpu::upload(ctx,pool,&t[4].texture,&prepared,16,self.ledger.clone(),&mut ||self.current.check(self.snapshot,ExportPoint::BeforeUpload))?;
            drop(prepared);
            let _buffers=pool.reserve_external(65536+self.curves.packed_byte_len())?;
            let mut inputs=self.skin_inputs;inputs.geometry=Some(&t[2].texture);
            let node=self.s4.prepare_for_format(ctx,pool,self.registry,&self.portrait.skin,inputs,wgpu::TextureFormat::Rgba32Float)?;
            let identity=node.is_identity();let mut encoder=ctx.device.create_command_encoder(&Default::default());
            if !identity {node.encode(&ctx.device,&mut encoder,&t[4].texture,&t[5].texture)?;}
            self.current.check(self.snapshot,ExportPoint::BeforeSubmit)?;ctx.queue.submit([encoder.finish()]);ctx.device.poll(wgpu::Maintain::Wait);ctx.check()?;drop(node);
            let working=if identity{&t[4].texture}else{&t[5].texture};
            let working=if let Some(relight_pass)=&self.relight {
                let (src_tex,dst_tex)=if identity{(&t[4].texture,&t[5].texture)}else{(&t[5].texture,&t[4].texture)};
                let _relight_buf=pool.reserve_external(std::mem::size_of::<crate::uniforms::relight::RelightParams>()as u64)?;
                let mut encoder=ctx.device.create_command_encoder(&Default::default());
                relight_pass.encode(&ctx.device,&ctx.queue,&mut encoder,src_tex,dst_tex,&t[2].texture,
                    self.relight_sidecar.map(|s|s.textures()),&self.params.relight)?;
                self.current.check(self.snapshot,ExportPoint::BeforeSubmit)?;ctx.queue.submit([encoder.finish()]);ctx.device.poll(wgpu::Maintain::Wait);ctx.check()?;
                dst_tex
            }else{working};
            let mut tone=self.params.tone;tone.statistics=[self.statistics.ev[0],self.statistics.ev[1],self.statistics.ev[2],1.];tone.source[3]=f32::from(self.repair.is_some());tone.resources=[0;4];
            let need=tone.needs_guide()||self.local_controls.is_some()||self.repair.is_some();
            let mut encoder=ctx.device.create_command_encoder(&Default::default());
            let sampled=if let Some(repair)=&self.repair {
                let prepared=crate::aux::repair::PreparedComposition::with_rgba_coverage(repair.accepted,[w.extent[0]+8,w.extent[1]+8],repair.strength)?;
                ensure!(prepared.epoch()==repair.epoch,"tone repair producer differs");
                // Repair math and resources are shared with the existing source composition pass.
                self.repair_pass.encode(&ctx.device,&mut encoder,&prepared,repair.epoch,&crate::aux::repair::CompositionResources {scene:&t[0].texture,
                    geometry:crate::aux::repair::SourceGeometry {epoch:repair.epoch,texture:&t[1].texture},atlas:repair.atlas,metadata:repair.metadata,
                    output:&t[18].texture,coverage:&t[19].texture},prepared.resource_plan().total_bytes)?;
                copy_core(&mut encoder,&t[19].texture,&t[20].texture,[4,4]);&t[18].texture
            }else{&t[0].texture};
            if need {self.fields.encode(&ctx.device,&mut encoder,sampled,&t[2].texture,self.guide.texture(),&t[6].texture,&t[7].texture,[4,4],self.repair.as_ref().map(|_|&t[20].texture))?;}
            let aux=ToneAux {detail:need.then_some(&t[6].texture),support:need.then_some(&t[7].texture),local_controls:self.local_controls,
                local_coordinates:self.local_controls.map(|_|&t[2].texture)};
            if let Some(hdr)=&self.hdr {self.s5.encode_native_hdr(&ctx.device,&mut encoder,working,NativeToneOutput {display_srgb:&t[8].texture,headroom:&t[9].texture},&tone,hdr,aux)?;}
            else {self.s5.encode_with_aux(&ctx.device,&mut encoder,working,&t[8].texture,&tone,aux)?;}
            copy_core(&mut encoder,&t[2].texture,&t[11].texture,offset);copy_core(&mut encoder,&t[3].texture,&t[12].texture,offset);
            copy_core(&mut encoder,&t[8].texture,&t[17].texture,offset);if self.hdr.is_some(){copy_core(&mut encoder,&t[9].texture,&t[13].texture,offset);}
            self.current.check(self.snapshot,ExportPoint::BeforeSubmit)?;ctx.queue.submit([encoder.finish()]);ctx.device.poll(wgpu::Maintain::Wait);ctx.check()?;
            let resources=MakeupResources {curves:self.makeup_assets.curves,contour:self.makeup_assets.contour,catchlight_raw:&t[15].texture,catchlight_horizontal:&t[16].texture};
            let images=MakeupTileImages {source:MakeupTileTexture::new(&ctx.device,&t[8].texture,w),source_fields:MakeupTileTexture::new(&ctx.device,&t[2].texture,w),
                output:MakeupTileTexture::new(&ctx.device,&t[10].texture,core),resources,resource_owner:&ctx.device};
            let node=self.s6.prepare_with_slot_mask(pool,self.registry,&p,&self.portrait.makeup,self.makeup_inputs,images,&tile_budget,self.makeup_slot_mask,self.eyelight)?;
            let active=!node.is_identity();
            if active {node.submit(&self.windows.producer,|_|self.current.check(self.snapshot,ExportPoint::BeforeSubmit))?;}drop(node);
            let input=if active{&t[10].texture}else{&t[17].texture};
            let mut color=self.params.color;color.canvas=[self.windows.full_canvas[0]as f32,self.windows.full_canvas[1]as f32,core.origin[0]as f32,core.origin[1]as f32];color.guide_options[1]=1.;
            let mut encoder=ctx.device.create_command_encoder(&Default::default());
            if let Some(hdr)=&self.hdr {self.s7.encode_native_hdr(&ctx.device,&mut encoder,NativeColorInputs {display_srgb:input,headroom:&t[13].texture,s1_base:&t[12].texture},
                self.guide.texture(),Some(&t[11].texture),&t[14].texture,&color,self.curves,self.local_color,hdr)?;}
            else {self.s7.encode_with_alpha_source(&ctx.device,&mut encoder,input,self.guide.texture(),Some(&t[11].texture),&t[14].texture,&color,self.curves,self.local_color,
                (self.s1_format==wgpu::TextureFormat::Rgba32Float).then_some(&t[12].texture))?;}
            self.current.check(self.snapshot,ExportPoint::BeforeSubmit)?;ctx.queue.submit([encoder.finish()]);ctx.device.poll(wgpu::Maintain::Wait);ctx.check()?;
            let bytes=gpu::readback(ctx,pool,&t[14].texture,if self.hdr.is_some(){16}else{4},self.ledger.clone(),&mut ||self.current.check(self.snapshot,ExportPoint::AfterGpu))?;
            let pixels=if self.hdr.is_some(){TilePixels::Rgba32Float(bytes.bytes.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect())}else{TilePixels::Rgba8(bytes.bytes)};
            r.output.validate_pixels(&pixels,r.tile.region.extent.pixels())?;Ok(RenderedTile {snapshot:r.snapshot,pixels})
        })?;
        self.current.check(self.snapshot,ExportPoint::AfterGpu)?;Ok(result)
    }
}
