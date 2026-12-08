use super::support::*;
use crate::{
    portrait_stream::*,
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    GpuContext,
};
use std::{
    fs,
    io::{Seek, SeekFrom, Write},
};
#[test]
#[ignore = "real GPU trust-boundary rejection of nonfinite actual fields/source"]
fn nonfinite_real_windows_fail_without_publication() {
    let ctx = GpuContext::new().unwrap();
    let base = qa().join(format!("nonfinite-{}", std::process::id()));
    fs::create_dir_all(&base).unwrap();
    for fields in [false, true] {
        let mut c = case("photo-all-100");
        let dir = base.join(if fields { "fields" } else { "source" });
        fs::create_dir(&dir).unwrap();
        let path = dir.join("actual.f32");
        fs::copy(
            if fields {
                &c.fields.path
            } else {
                &c.source.path
            },
            &path,
        )
        .unwrap();
        let mut file = fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.seek(SeekFrom::Start(0)).unwrap();
        file.write_all(&f32::NAN.to_ne_bytes()).unwrap();
        file.sync_all().unwrap();
        if fields {
            c.fields = Reader::open(&path, c.epoch.fields, 16);
        } else {
            c.source = Reader::open(&path, c.epoch.source, 16);
        }
        let private = dir.join("private");
        fs::create_dir(&private).unwrap();
        let plan = c.plan(64);
        let (counts, ledger) = ledger();
        let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
        let mut publications = 0;
        let result = plan.run(
            &ctx,
            &mut pool,
            &mut c.inputs(),
            &private,
            ledger,
            |_, event| {
                if event.point == StreamPoint::BeforePublish {
                    publications += 1;
                }
                Ok(())
            },
        );
        assert!(result.is_err());
        assert_eq!(publications, 0);
        assert_eq!(fs::read_dir(private).unwrap().count(), 0);
        assert_eq!(
            *counts.live.lock().unwrap(),
            crate::export::portrait_checkpoint::CheckpointMemory::default()
        );
        assert_eq!(pool.allocated_bytes(), 0);
    }
}
