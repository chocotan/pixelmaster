//! Domain-aware HLF windows and exact integer row accumulation. Floating image
//! arithmetic and the single global mean_finish remain the production GPU kernels.
use super::{compute::State, spool::Spool, *};
use crate::passes::portrait_beauty::composition::{Compute, TextureRef};
use anyhow::{ensure, Context, Result};
use pm_render_contract::RenderExtent;

pub(super) fn word(bytes: &[u8], offset: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(bytes.get(offset..offset+4).context("HLF uniform/resize coefficient truncated")?.try_into()?))
}
fn extent(size: [u32; 2]) -> RenderExtent { RenderExtent {width:size[0], height:size[1]} }
/// Peak live window resources, not full-frame textures. The 384MiB admission
/// limit is unchanged; LUT residency is added separately by the stream plan.
pub(super) fn working_memory(plan: &crate::passes::portrait_beauty::composition::CompositionPlan, edge:u32) -> Result<(u64,u64,u64)> {
    use crate::passes::portrait_beauty::composition::Operation;
    let mut textures=0u64;let mut metadata=0u64;let mut max_axes=0u64;let mut row_host=0u64;
    for op in plan.operations() {let Operation::Compute(op)=op else {continue};if op.module!="frequency" {continue;}
        metadata+=op.data.len() as u64+op.uniform.len() as u64;max_axes=max_axes.max(op.data.len() as u64);
        let output=[word(&op.uniform,0)?,word(&op.uniform,4)?];
        let core=[edge.min(output[0]),edge.min(output[1])];let pixels=u64::from(core[0])*u64::from(core[1]);
        let bytes=match op.entry {
            "resize_byte"=>{
                let source=[word(&op.uniform,8)?,word(&op.uniform,12)?];
                let span:[u32;2]=std::array::from_fn(|i|((u64::from(core[i])*u64::from(source[i])).div_ceil(u64::from(output[i]))+2).min(u64::from(source[i])) as u32);
                (u64::from(span[0])*u64::from(span[1])+pixels)*4
            },
            "triangular"|"surface"|"surface_joint_rgb_1d"=>{
                let radius=word(&op.uniform,if op.entry=="triangular" {20} else {24})?;
                let halo=if op.entry=="surface" {[radius;2]} else if word(&op.uniform,48)?==0 {[radius,0]} else {[0,radius]};
                let input:[u32;2]=std::array::from_fn(|i|(core[i]+halo[i]*2).min(output[i]));
                (u64::from(input[0])*u64::from(input[1])+pixels)*4
            },
            "extract_face_roi"=>pixels*32,
            "mean_rows"=>{row_host=row_host.max(pixels*12+u64::from(core[1])*96);0},
            "mean_finish"=>u64::from(output[1])*3*16+3*16,
            "reconstruct_face_roi"=>{
                // Source/output are point samples. The three correction inputs
                // need two taps on each side at the Body pass's chosen spacing.
                let pad=4*word(&op.uniform,48)?;
                let w=u64::from((core[0]+pad).min(output[0]));
                let h=u64::from((core[1]+pad).min(output[1]));
                pixels*8+w*h*12+3*16
            },
            "reconstruct_byte"=>pixels*20+3*16,
            "combine_byte"|"combine_face_and_body"=>pixels*20,
            "composite_face_roi"=>pixels*12,
            _=>anyhow::bail!("HLF stream memory entry unknown: {}",op.entry),
        };
        textures=textures.max(bytes);
    }
    if metadata==0 {return Ok((0,0,0));}
    Ok((textures,textures*2+max_axes+u64::from(edge)*256+65536,(textures*2+max_axes*2).max(row_host)+metadata+65536))
}
fn whole(size: [u32; 2]) -> SourceWindow { SourceWindow {origin:[0,0], extent:extent(size)} }

pub(super) fn expand(core: SourceWindow, size: [u32; 2], halo: [u32; 2]) -> Result<SourceWindow> {
    core.validate_bounds(extent(size))?;
    let origin = std::array::from_fn(|i| core.origin[i].saturating_sub(halo[i]));
    let end = [(core.origin[0]+core.extent.width+halo[0]).min(size[0]), (core.origin[1]+core.extent.height+halo[1]).min(size[1])];
    Ok(SourceWindow {origin, extent:extent([end[0]-origin[0], end[1]-origin[1]])})
}
pub(super) fn resize_window(op: &Compute, core: SourceWindow) -> Result<SourceWindow> {
    let output=[word(&op.uniform,0)?,word(&op.uniform,4)?];
    let source=[word(&op.uniform,8)?,word(&op.uniform,12)?];
    ensure!(source.iter().chain(&output).all(|v|*v>0),"empty HLF resize domain");
    core.validate_bounds(extent(output))?;
    if source==output.map(|v|v*2) {
        return Ok(SourceWindow {origin:core.origin.map(|v|v*2),extent:extent([core.extent.width*2,core.extent.height*2])});
    }
    ensure!(op.data.len()==(output[0]+output[1]) as usize*16,"HLF exact resize axes length mismatch");
    let lengths=[core.extent.width,core.extent.height];let mut origin=[0;2];let mut end=[0;2];
    for axis in 0..2 {
        let offset=if axis==0 {0} else {output[0]};
        let first=word(&op.data,(offset+core.origin[axis]) as usize*16)? as i32;
        let last=word(&op.data,(offset+core.origin[axis]+lengths[axis]-1) as usize*16)? as i32;
        let limit=source[axis] as i32-1;
        origin[axis]=first.clamp(0,limit) as u32;
        end[axis]=(if axis==0 {last.clamp(0,limit)+1} else {last+1}).clamp(0,limit) as u32+1;
    }
    Ok(SourceWindow {origin,extent:extent([end[0]-origin[0],end[1]-origin[1]])})
}
/// Texel window of the HLF mask texture touched by bilinear taps of `fields_bytes`.
/// `plane`: `0` single-plane mask, `1` face plane / `2` body plane of a vertically stacked atlas.
pub(super) fn hlf_mask_window(fields_bytes: &[u8], hlf_extent: RenderExtent, plane: u32) -> Result<SourceWindow> {
    let mw = hlf_extent.width;
    let mh = if plane == 0 { hlf_extent.height } else { hlf_extent.height / 2 };
    let plane_y = if plane == 2 { mh } else { 0 };
    ensure!(mw > 0 && mh > 0 && fields_bytes.len() % 16 == 0, "invalid HLF fields/mask domain");
    let mut min_x = mw - 1;
    let mut min_y = mh - 1;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut any = false;
    let lim_x = mw as i32 - 1;
    let lim_y = mh as i32 - 1;
    for px in fields_bytes.chunks_exact(16) {
        let u = f32::from_le_bytes(px[0..4].try_into().unwrap());
        let v = f32::from_le_bytes(px[4..8].try_into().unwrap());
        let bx = (u * mw as f32 - 0.5).floor() as i32;
        let by = (v * mh as f32 - 0.5).floor() as i32;
        let x0 = bx.clamp(0, lim_x) as u32;
        let x1 = (bx + 1).clamp(0, lim_x) as u32;
        let y0 = by.clamp(0, lim_y) as u32;
        let y1 = (by + 1).clamp(0, lim_y) as u32;
        min_x = min_x.min(x0);
        max_x = max_x.max(x1);
        min_y = min_y.min(y0);
        max_y = max_y.max(y1);
        any = true;
    }
    if !any || max_x < min_x || max_y < min_y {
        return Ok(SourceWindow { origin: [0, plane_y], extent: extent([1, 1]) });
    }
    Ok(SourceWindow {
        origin: [min_x, min_y + plane_y],
        extent: extent([max_x - min_x + 1, max_y - min_y + 1]),
    })
}
impl PortraitStreamPlan {
    pub(super) fn operation_extent(&self, op: &Compute) -> Result<RenderExtent> {
        let mut output=None;
        for (_,r) in &op.textures {let size=match r {
            TextureRef::Write(id)=>{let k=self.native.images[*id].key;Some(extent([k.width,k.height]))},
            TextureRef::Output=>Some(self.epoch.source.extent),_=>None,
        };if let Some(size)=size {ensure!(output.is_none_or(|v|v==size),"stream operation output domains differ");output=Some(size);}}
        output.context("stream operation has no output domain")
    }
    pub(super) fn hlf_window(&self, op: &Compute, binding: u32, id: usize, core: SourceWindow) -> Result<SourceWindow> {
        let key=self.native.images[id].key;let size=[key.width,key.height];
        let window=match (op.entry,binding) {
            ("resize_byte",0)=>resize_window(op,core)?,
            ("triangular",0)=>{let r=word(&op.uniform,20)?;expand(core,size,if word(&op.uniform,48)?==0 {[r,0]} else {[0,r]})?},
            ("surface_joint_rgb_1d",0)=>{let r=word(&op.uniform,24)?;expand(core,size,if word(&op.uniform,48)?==0 {[r,0]} else {[0,r]})?},
            ("surface",0)=>expand(core,size,[word(&op.uniform,24)?;2])?,
            ("extract_face_roi",0)=>{
                let rx=word(&op.uniform,20)?;let ry=word(&op.uniform,24)?;
                SourceWindow {origin:[rx+core.origin[0],ry+core.origin[1]],extent:core.extent}
            },
            ("composite_face_roi",0)=>core,
            ("composite_face_roi",2)=>{
                let [rx0,ry0,rx1,ry1]=[word(&op.uniform,16)?,word(&op.uniform,20)?,word(&op.uniform,24)?,word(&op.uniform,28)?];
                let ix0=core.origin[0].max(rx0);let iy0=core.origin[1].max(ry0);
                let ix1=(core.origin[0]+core.extent.width).min(rx1);let iy1=(core.origin[1]+core.extent.height).min(ry1);
                if ix1>ix0 && iy1>iy0 {
                    SourceWindow {origin:[ix0-rx0,iy0-ry0],extent:extent([ix1-ix0,iy1-iy0])}
                } else {
                    SourceWindow {origin:[0,0],extent:extent([1,1])}
                }
            },
            ("mean_finish",4)|("reconstruct_byte",4)|("reconstruct_face_roi",4)=>whole(size),
            ("reconstruct_face_roi",1..=3)=>expand(core,size,[2*word(&op.uniform,48)?;2])?,
            ("reconstruct_byte"|"reconstruct_face_roi"|"combine_byte"|"combine_face_and_body",_)=>core,
            _=>anyhow::bail!("unknown HLF input domain {}/{binding}",op.entry),
        };
        window.validate_bounds(extent(size))?;Ok(window)
    }
    /// CPU only adds byte-valued integers into full-domain row records. There is
    /// no tile-local mean, gain, spline or floating image operation here.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hlf_mean_rows(&self, op: &Compute, ordinal: usize, state: &mut State, inputs: &StreamInputs<'_>, directory: &Path, ledger: Arc<dyn CheckpointLedger>, guard: &mut impl FnMut(&StreamEpoch,StreamEvent<'_>)->Result<()>) -> Result<()> {
        let image=|binding|op.textures.iter().find_map(|(b,r)|if *b==binding {if let TextureRef::Image(id)=r {Some(*id)} else {None}} else {None}).context("HLF mean input missing");
        let before=image(0)?;let masks=image(1)?;let after=image(2)?;
        let output=op.textures.iter().find_map(|(_,r)|if let TextureRef::Write(id)=r {Some(*id)} else {None}).context("HLF mean row output missing")?;
        let region=word(&op.uniform,16)? as usize;ensure!(region<2,"HLF invalid mean region");
        let [w,h]=[word(&op.uniform,0)?,word(&op.uniform,4)?];
        for id in [before,masks,after] {let k=self.native.images[id].key;ensure!([k.width,k.height]==[w,h],"HLF means require matching domain inputs");}
        let mut spool=Spool::create(&directory.join(format!("s3-{ordinal:03}-{output:03}-hlf-rows")),PlaneDescriptor {image:output,extent:extent([3,h]),kind:PlaneKind::IntegerRgba32},self.edge,ledger)?;
        for y in (0..h).step_by(self.edge as usize) {
            let height=self.edge.min(h-y);let mut rows=vec![[[0u32;4];3];height as usize];
            for row in &mut rows {row[2]=[w,0,h,0];}
            for x in (0..w).step_by(self.edge as usize) {
                inputs.verify(&self.epoch)?;let core=SourceWindow {origin:[x,y],extent:extent([self.edge.min(w-x),height])};
                guard(&self.epoch,StreamEvent::at(ordinal,op.entry,StreamPoint::BeforeGather,Some(core)))?;
                let mut read=|id:usize|state.images[id].as_mut().context("HLF mean source spool missing")?.bytes(core);
                let low=read(before)?;let skin=read(masks)?;let filtered=read(after)?;
                accumulate_rows(&mut rows,core,&low,&skin,&filtered,region)?;
                guard(&self.epoch,StreamEvent::at(ordinal,op.entry,StreamPoint::GpuProgress,Some(core)))?;
                state.stats.tiles+=1;
            }
            // Spool coverage uses its own 3 x original-height domain even for edge1/2.
            for x in (0..3).step_by(self.edge as usize) {
                let width=self.edge.min(3-x);let mut bytes=Vec::with_capacity(width as usize*height as usize*16);
                for row in &rows {for cell in &row[x as usize..(x+width) as usize] {for value in cell {bytes.extend_from_slice(&value.to_le_bytes());}}}
                let core=SourceWindow {origin:[x,y],extent:extent([width,height])};
                guard(&self.epoch,StreamEvent {ordinal,entry:op.entry,point:StreamPoint::AfterGpu,window:Some(core),image:Some(output),bytes:Some(&bytes)})?;
                spool.write_next(core,&bytes)?;
            }
        }
        inputs.verify(&self.epoch)?;spool.seal()?;
        guard(&self.epoch,StreamEvent::at(ordinal,op.entry,StreamPoint::AfterSeal,None))?;
        state.images[output]=Some(spool);Ok(())
    }
}
fn accumulate_rows(rows: &mut [[[u32;4];3]], core: SourceWindow, before: &[u8], masks: &[u8], after: &[u8], region: usize) -> Result<()> {
    let pixels=core.extent.pixels() as usize;
    ensure!(rows.len()==core.extent.height as usize && region<2 && [before,masks,after].iter().all(|v|v.len()==pixels*4),"HLF mean row window mismatch");
    for i in 0..pixels {
        let row=&mut rows[i/core.extent.width as usize];let p=i*4;
        if masks[p+region]>=200 {for c in 0..3 {row[0][c]+=u32::from(before[p+c]);row[1][c]+=u32::from(after[p+c]);}row[0][3]+=1;row[1][3]+=1;}
        if masks[p]>0 {let x=core.origin[0]+i as u32%core.extent.width;let y=core.origin[1]+i as u32/core.extent.width;row[2]=[row[2][0].min(x),row[2][1].max(x+1),y,y+1];}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn integer_partial_rows_equal_global_sums_and_global_face_bounds() {
        let mut rows=[[[0u32;4];3];2];for row in &mut rows {row[2]=[5,0,2,0];}
        let before:Vec<u8>=(0..10).flat_map(|i|[i*11,i*7,i*3,0]).collect();
        let after:Vec<u8>=before.iter().enumerate().map(|(i,v)|if i%4==3 {0} else {v.saturating_add(1)}).collect();
        let masks:Vec<u8>=(0..10).flat_map(|i|[if i==0 {0} else {200},if i%2==0 {199} else {255},0,0]).collect();
        let mut expected=rows;
        accumulate_rows(&mut expected,whole([5,2]),&before,&masks,&after,0).unwrap();
        for x in [0u32,2,4] {
            let width=2.min(5-x);let slice=|bytes:&[u8]|(0..2usize).flat_map(|y|bytes[(y*5+x as usize)*4..(y*5+x as usize+width as usize)*4].iter().copied()).collect::<Vec<_>>();
            accumulate_rows(&mut rows,SourceWindow {origin:[x,0],extent:extent([width,2])},&slice(&before),&slice(&masks),&slice(&after),0).unwrap();
        }
        assert_eq!(rows,expected);assert_eq!(rows[0][0],[110,70,30,4]);assert_eq!(rows[0][2],[1,5,0,1]);assert_eq!(rows[1][2],[0,5,1,2]);
    }
}
