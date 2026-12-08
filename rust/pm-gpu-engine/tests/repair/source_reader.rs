use crate::{cases, repair::*};
use pm_render_contract::{build_inpaint_bundle, InpaintBundlePatch};
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn borrowed_reader_matches_slice_for_every_repair_fixture() {
    for c in cases::cases() {
        let prepared = PreparedRepair::new(cases::EPOCH, [c.width, c.height], c.task).unwrap();
        let slice = LinearSource::new(cases::EPOCH, c.width, c.height, &c.source).unwrap();
        let reader = |x: u32, y: u32| {
            assert!(
                x < c.width && y < c.height,
                "reader received an unclamped coordinate"
            );
            c.source[(y * c.width + x) as usize]
        };
        let borrowed = LinearSource::from_reader(cases::EPOCH, c.width, c.height, &reader).unwrap();
        let old = gather(
            &prepared,
            &slice,
            None,
            c.display.as_deref(),
            MAX_TRACKED_BYTES,
        )
        .unwrap();
        let new = gather(
            &prepared,
            &borrowed,
            None,
            c.display.as_deref(),
            MAX_TRACKED_BYTES,
        )
        .unwrap();
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&old),
            bytemuck::cast_slice::<_, u8>(&new)
        );
    }
}

#[test]
fn borrowed_reader_preserves_accepted_atlas_and_transparent_later_patch() {
    let pixels = [[0.25, 0.5, 0.75, 0.125]; 48];
    let opaque = [255, 0, 0, 128].repeat(16);
    let transparent = [0, 0, 0, 0].repeat(4);
    let built = build_inpaint_bundle(
        8,
        6,
        cases::EPOCH.source_revision,
        &[
            InpaintBundlePatch {
                source_rect: [1, 1, 4, 4],
                rgba: &opaque,
            },
            InpaintBundlePatch {
                source_rect: [2, 2, 2, 2],
                rgba: &transparent,
            },
        ],
    )
    .unwrap();
    let descriptor = built
        .mapping_descriptor(cases::EPOCH.source_id, cases::EPOCH.inpaint_revision)
        .unwrap();
    let accepted = AcceptedRepairs::new(cases::EPOCH, descriptor, &built.bytes).unwrap();
    let prepared =
        PreparedRepair::new(cases::EPOCH, [8, 6], RepairTask::Preview([0, 0, 8, 6])).unwrap();
    let slice = LinearSource::new(cases::EPOCH, 8, 6, &pixels).unwrap();
    let reader = |x: u32, y: u32| pixels[(y * 8 + x) as usize];
    let borrowed = LinearSource::from_reader(cases::EPOCH, 8, 6, &reader).unwrap();
    let old = gather(&prepared, &slice, Some(&accepted), None, MAX_TRACKED_BYTES).unwrap();
    let new = gather(
        &prepared,
        &borrowed,
        Some(&accepted),
        None,
        MAX_TRACKED_BYTES,
    )
    .unwrap();
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(&old),
        bytemuck::cast_slice::<_, u8>(&new)
    );
    assert_eq!(new[2 * 8 + 2].base, [0.25, 0.5, 0.75, 0.0]);
    assert_eq!(new[1 * 8 + 1].base[3], 128.0 / 255.0);
}

#[test]
fn hundred_megapixel_source_reads_only_the_requested_six_pixels() {
    let calls = AtomicUsize::new(0);
    let reader = |x: u32, y: u32| {
        assert!(x < 10_000 && y < 10_000);
        calls.fetch_add(1, Ordering::Relaxed);
        [x as f32 * 0.0001, y as f32 * 0.0001, 0.5, 1.0]
    };
    let source = LinearSource::from_reader(cases::EPOCH, 10_000, 10_000, &reader).unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    let prepared = PreparedRepair::new(
        cases::EPOCH,
        source.extent(),
        RepairTask::Preview([9998, 9997, 2, 3]),
    )
    .unwrap();
    let pixels = gather(&prepared, &source, None, None, MAX_TRACKED_BYTES).unwrap();
    assert_eq!(pixels.len(), 6);
    assert_eq!(calls.load(Ordering::Relaxed), 6);
    assert!(LinearSource::from_reader(cases::EPOCH, 0, 10_000, &reader).is_err());
    assert!(LinearSource::from_reader(
        RepairEpoch {
            source_id: 0,
            ..cases::EPOCH
        },
        1,
        1,
        &reader
    )
    .is_err());
    assert_eq!(calls.load(Ordering::Relaxed), 6);
}

#[test]
fn borrowed_reader_nonfinite_samples_fail_the_same_boundary() {
    let reader = |_: u32, _: u32| [f32::NAN, 0.5, 0.75, 1.0];
    let source = LinearSource::from_reader(cases::EPOCH, 1, 1, &reader).unwrap();
    let prepared =
        PreparedRepair::new(cases::EPOCH, [1, 1], RepairTask::Preview([0, 0, 1, 1])).unwrap();
    let error = gather(&prepared, &source, None, None, MAX_TRACKED_BYTES).unwrap_err();
    assert!(error.to_string().contains("nonfinite original source"));
}
