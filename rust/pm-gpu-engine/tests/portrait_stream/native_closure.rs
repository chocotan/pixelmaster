use super::{exact, support::*};
use crate::{texture_pool::{TexturePool,DEFAULT_TEXTURE_BUDGET},GpuContext};
use std::fs;
#[test]
#[ignore = "GPU: readonly original Native AOT stage comparison evidence"]
fn canonical_native_closure_checkpoints() {
    checkpoints(true);
}
#[test]
#[ignore = "GPU: post-fix canonical stages must reproduce the actual two-grid matrix"]
fn canonical_native_product_checkpoints() {
    checkpoints(false);
}
fn checkpoints(preserved_original: bool) {
    let ctx=GpuContext::new().unwrap();
    let names=std::env::var("PM_PORTRAIT_STREAM_CASES").expect("explicit diagnostic case list");
    for name in names.split(',') {
        let c=case(name);
        let mut pool=TexturePool::new(DEFAULT_TEXTURE_BUDGET);
        let bytes=exact::whole(&ctx,&mut pool,&c);
        assert_eq!(pool.allocated_bytes(),0);
        let dir=qa().join("gpu").join(name);fs::create_dir_all(&dir).unwrap();
        let plan=c.plan(31);
        let mut index=String::from("id\tname\tformat\tfile\n");
        for (id,image) in plan.composition().images.iter().enumerate() {
            if let Some(raw)=bytes.get(&id) {
                let file=format!("{id}-{}.bin",image.name.replace(' ',"-"));
                fs::write(dir.join(&file),raw).unwrap();
                index+=&format!("{id}\t{}\t{:?}\t{file}\n",image.name,image.key.format);
            }
        }
        let final_id=plan.composition().images.len();
        let final_bytes=bytes.get(&final_id).unwrap();
        let expected=if preserved_original {
            super::support::root().join("ml/qa/wgpu-phase3/portrait-stream").join(format!("{name}-grid31.f32"))
        } else {qa().join(format!("{name}-grid31.f32"))};
        assert_eq!(*final_bytes,fs::read(expected).unwrap(),"stage capture must reproduce its complete production candidate");
        fs::write(dir.join("final.f32"),final_bytes).unwrap();
        fs::write(dir.join("stages.tsv"),index).unwrap();
        eprintln!("NATIVE-CLOSURE {name}: {} stages; preserved_original={preserved_original}",plan.composition().dispatch_count());
    }
}
