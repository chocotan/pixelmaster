#![allow(dead_code)]
#[path = "../src/panels/mask_canvas.rs"]
mod canvas;
#[path = "../src/masks.rs"]
mod masks;
#[path = "../src/panels/custom_masks.rs"]
mod panel;
#[path = "../src/remove.rs"]
mod remove;
#[path = "../src/theme.rs"]
mod theme;

#[test]
fn slots_copy_delete_and_limits() {
    use masks::*;
    let mut state = MaskUiState::default();
    assert_eq!(state.create().unwrap(), MaskAction::ClearSlot { slot: 0 });
    state
        .add(CustomMaskComponent {
            operation: CustomMaskOperation::Add,
            geometry: MaskTool::Brush.geometry([0.5; 2], 0.03, 0.5, 1.0),
        })
        .unwrap();
    assert_eq!(
        state.duplicate().unwrap(),
        MaskAction::CopyFromTo { from: 0, to: 1 }
    );
    assert_eq!(state.document.slots[0], state.document.slots[1]);
    assert_eq!(state.selected_record(), Some(103));
    for _ in 2..8 {
        state.create().unwrap();
    }
    assert!(state.create().is_err());
    assert_eq!(state.delete().unwrap(), MaskAction::ClearSlot { slot: 7 });
    state.validate().unwrap();
}
#[test]
fn cropped_rotated_flipped_coordinate_roundtrip() {
    use pm_engine::crop::*;
    let size = [6000, 4000];
    let viewport = remove::ImageViewport {
        x: 123.0,
        y: 45.0,
        width: 900.0,
        height: 600.0,
    };
    for quarter_turns in 0..4 {
        for flip_h in [false, true] {
            for flip_v in [false, true] {
                let crop = CropSettings {
                    rect: CropRect {
                        x: 0.2,
                        y: 0.2,
                        width: 0.6,
                        height: 0.6,
                    },
                    quarter_turns,
                    flip_h,
                    flip_v,
                    straighten: 8.0,
                    ..Default::default()
                };
                let p = canvas::window_to_source(viewport, size, crop, 423.0, 345.0).unwrap();
                let local = canvas::source_to_local(viewport, size, crop, p).unwrap();
                assert!((local[0] - 300.0).abs() < 0.001 && (local[1] - 300.0).abs() < 0.001);
            }
        }
    }
    assert!(canvas::window_to_source(viewport, size, Default::default(), 0.0, 0.0).is_none());
    let p = canvas::window_to_source(viewport, size, Default::default(), viewport.x, viewport.y)
        .unwrap();
    assert_eq!(p, [0.5 / 6000.0, 0.5 / 4000.0]);
}
#[test]
fn persisted_defaults_and_invalid_geometry() {
    use masks::*;
    let mut state = MaskUiState::default();
    state.create().unwrap();
    state
        .add(CustomMaskComponent {
            operation: CustomMaskOperation::Intersect,
            geometry: MaskTool::Luminance.geometry([0.5; 2], 0.03, 0.5, 1.0),
        })
        .unwrap();
    let json = serde_json::json!({"customDocument":state});
    assert_eq!(MaskUiState::from_local_masks(&json).unwrap(), state);
    let mut old = json.clone();
    old["customDocument"]
        .as_object_mut()
        .unwrap()
        .remove("active");
    assert!(MaskUiState::from_local_masks(&old).unwrap().active[0]);
    MaskField::Lower.set(&mut state, 2.0).unwrap();
    assert!(state.validate().is_err());
    assert!(MaskUiState::from_local_masks(&serde_json::json!({}))
        .unwrap()
        .selected_slot
        .is_none());
}
#[test]
fn copy_inverted_preserves_original_components_and_targets_new_slot() {
    let mut state=crate::masks::MaskUiState::default();
    state.create().unwrap();
    state.add(crate::masks::CustomMaskComponent {
        operation:crate::masks::CustomMaskOperation::Add,
        geometry:crate::masks::MaskTool::Radial.geometry([0.5;2],0.2,0.5,1.0),
    }).unwrap();
    let original=state.document.slots[0].clone();
    assert_eq!(state.duplicate_inverted().unwrap(),crate::masks::MaskAction::CopyFromTo {from:0,to:1});
    assert_eq!(state.document.slots[0],original);
    assert_eq!(state.document.slots[1].components,original.components);
    assert!(state.document.slots[1].invert);
    assert_eq!(state.selected_slot,Some(1));
    state.delete().unwrap();assert!(!state.active[1]);assert_eq!(state.document.slots[0],original);
}
