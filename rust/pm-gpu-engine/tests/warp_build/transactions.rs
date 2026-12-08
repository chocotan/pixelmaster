use super::support;
use pm_gpu_engine::{GpuContext,passes::warp_build::{WarpSlot,WarpContent,GeometryAnchors,WarpBuild},texture_pool::TexturePool,uniforms::warp::WarpBuildParams};

#[test]
#[ignore="requires selected GPU"]
fn dense_slot_preserves_old_on_budget_failure_and_restores_after_trim() {
    let ctx=GpuContext::new().unwrap();let mut pool=TexturePool::new(64);let mut slot=WarpSlot::default();let id=0x1234_0000_0001;
    slot.reset(id,&mut pool).unwrap();
    pool.reserve_sidecars(16).unwrap();
    slot.set_dense(&ctx,&mut pool,id,2,2,&[1.,-2.,f32::NAN,3.,4.,f32::INFINITY,5.,6.]).unwrap();
    assert_eq!(pool.allocated_bytes(),48);let rev=slot.revision();let old=slot.texture().unwrap().clone();let before=support::read(&ctx,&old,8);
    assert!(slot.set_dense(&ctx,&mut pool,id,2,2,&[0.;8]).is_err());
    assert_eq!(slot.revision(),rev);assert_eq!(slot.texture().unwrap(),&old);assert_eq!(pool.allocated_bytes(),48);assert_eq!(support::read(&ctx,&old,8),before);
    assert!(slot.set_dense(&ctx,&mut pool,1,1,1,&[0.;2]).is_err());assert!(slot.set_dense(&ctx,&mut pool,id,1,1,&[0.]).is_err());assert_eq!(slot.revision(),rev);
    slot.trim(&mut pool);assert_eq!(pool.allocated_bytes(),16);assert!(slot.texture().is_none());assert!(matches!(slot.content(),Some(WarpContent::Dense(_))));
    assert!(slot.ensure_dense(&ctx,&mut pool,id+1).is_err());slot.ensure_dense(&ctx,&mut pool,id).unwrap();assert_eq!(slot.revision(),rev);assert_eq!(support::read(&ctx,slot.texture().unwrap(),8),before);
    pool.reserve_sidecars(0).unwrap();slot.set_dense(&ctx,&mut pool,id,2,2,&[0.;8]).unwrap();assert_eq!(pool.allocated_bytes(),32);assert!(slot.revision()>rev);
    assert!(support::floats(&support::read(&ctx,slot.texture().unwrap(),8)).iter().all(|&v|v==0.));
    slot.reset(id+1,&mut pool).unwrap();assert!(slot.texture().is_none());assert!(slot.content().is_none());assert_eq!(pool.allocated_bytes(),0);assert!(slot.ensure_dense(&ctx,&mut pool,id).is_err());
}

#[test]
#[ignore="requires selected GPU"]
fn anchor_build_commit_preserves_revisions_and_rejects_source_swap() {
    let ctx=GpuContext::new().unwrap();let mut pool=TexturePool::new(16384);let mut slot=WarpSlot::default();slot.reset(7,&mut pool).unwrap();slot.set_anchors(7,GeometryAnchors::new(&[[[0.;4];64]]),&mut pool).unwrap();let rev=slot.revision();
    assert!(slot.accepts_build(7,rev));assert!(!slot.accepts_build(7,rev-1));assert!(!slot.accepts_build(8,rev));
    let build=WarpBuild::new(&ctx.device);let params=WarpBuildParams::new([100,80],[11,7]);let plan=WarpBuild::resource_plan(&params,64).unwrap();let candidate=pool.acquire(&ctx.device,plan.output).unwrap();pool.reserve_sidecars(plan.required_buffer_bytes).unwrap();let mut e=ctx.device.create_command_encoder(&Default::default());let Some(WarpContent::Anchors(a))=slot.content() else {panic!()};build.encode(&ctx.device,&mut e,&candidate.texture,&params,a).unwrap();ctx.queue.submit(Some(e.finish()));ctx.device.poll(wgpu::Maintain::Wait);pool.reserve_sidecars(0).unwrap();assert!(slot.accepts_build(7,rev));slot.commit_build(candidate,&mut pool);assert_eq!(slot.revision(),rev);
    slot.trim(&mut pool);assert!(matches!(slot.content(),Some(WarpContent::Anchors(_))));assert_eq!(pool.allocated_bytes(),0);
    slot.reset(8,&mut pool).unwrap();assert!(!slot.accepts_build(7,rev));
}
