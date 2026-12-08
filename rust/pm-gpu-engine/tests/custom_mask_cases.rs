use half::f16;
use pm_render_contract::{
    AiTransform, CustomMaskColorSpace, CustomMaskComponent as Component, CustomMaskDocument,
    CustomMaskGeometry as Geometry, CustomMaskOperation as Op, CustomMaskRequest, SourceEncoding,
};

pub struct Case {
    pub name: String,
    pub request: CustomMaskRequest,
    pub encoding: SourceEncoding,
    pub source: Vec<u8>,
    pub semantics: Option<(u32, u32, Vec<u8>)>,
}
fn component(op: Op, geometry: Geometry) -> Component {
    Component {
        operation: op,
        geometry,
    }
}
fn brush(op: Op, density: f32, feather: f32) -> Component {
    component(
        op,
        Geometry::Brush {
            points: vec![[0.15, 0.3], [0.45, 0.5], [0.8, 0.3], [0.4, 0.8]],
            radius: 0.23,
            feather,
            density,
        },
    )
}
fn linear() -> Component {
    component(
        Op::Add,
        Geometry::Linear {
            start: [0.1, 0.2],
            end: [0.9, 0.7],
            feather: 0.65,
            density: 0.9,
        },
    )
}
fn radial() -> Component {
    component(
        Op::Add,
        Geometry::Radial {
            center: [0.45, 0.55],
            radii: [0.42, 0.37],
            feather: 0.6,
            density: 1.0,
        },
    )
}
fn case(name: &str, components: Vec<Component>) -> Case {
    let mut document = CustomMaskDocument::default();
    document.slots[0].components = components;
    let request = CustomMaskRequest {
        source_id: 7,
        source_revision: 3,
        mask_revision: 11,
        source_width: 67,
        source_height: 39,
        diagnostic_slot: Some(0),
        document,
        diagnostic_transform: None,
    };
    let mut c = Case {
        name: name.into(),
        request,
        encoding: SourceEncoding::LinearSrgb,
        source: vec![],
        semantics: None,
    };
    set_source(&mut c);
    c
}
pub fn set_source(c: &mut Case) {
    let (w, h) = (c.request.source_width, c.request.source_height);
    c.source = (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| {
                let rgb = [
                    ((x * 17 + y * 11) % 101) as f32 / 25.0,
                    ((x * 31 + y * 3) % 79) as f32 / 31.0,
                    ((x * 7 + y * 29) % 113) as f32 / 19.0,
                    1.0,
                ];
                rgb.into_iter().flat_map(|v| f16::from_f32(v).to_le_bytes())
            })
        })
        .collect();
}
pub fn cases() -> Vec<Case> {
    let mut cases = vec![
        case("empty", vec![]),
        case("brush-soft", vec![brush(Op::Add, 0.8, 0.7)]),
        case("brush-hard", vec![brush(Op::Add, 1.0, 0.0)]),
        case("linear", vec![linear()]),
        case("radial", vec![radial()]),
    ];
    for op in [Op::Add, Op::Subtract, Op::Intersect] {
        let mut c = case(
            &format!("multi-stroke-{op:?}"),
            vec![radial(), brush(op, 0.5, 0.0), brush(op, 0.7, 0.5)],
        );
        c.request.document.slots[0].components.push(linear());
        cases.push(c);
    }
    cases.push(case(
        "invert-previous",
        vec![
            radial(),
            component(Op::Add, Geometry::InvertPrevious),
            brush(Op::Subtract, 0.5, 0.3),
        ],
    ));
    let mut c = case("hidden-inverted", vec![linear()]);
    c.request.document.slots[0].visible = false;
    c.request.document.slots[0].invert = true;
    cases.push(c);
    let mut c = case("empty-inverted", vec![]);
    c.request.document.slots[0].invert = true;
    c.request.document.slots[0].amount = 0.5;
    cases.push(c);
    let mut c = case("all-slots", vec![linear()]);
    for i in 1..8 {
        let slot = &mut c.request.document.slots[i];
        slot.components = vec![radial(), brush(Op::Subtract, 0.7, 0.4)];
        slot.amount = i as f32 / 7.0;
        slot.invert = i % 2 == 0;
    }
    c.request.diagnostic_slot = Some(6);
    cases.push(c);
    for (name, geometry) in [
        (
            "luma-hdr",
            Geometry::LuminanceRange {
                lower: 0.4,
                upper: 2.7,
                feather: 0.8,
                density: 0.9,
            },
        ),
        (
            "luma-hard",
            Geometry::LuminanceRange {
                lower: 0.4,
                upper: 2.7,
                feather: 0.0,
                density: 1.0,
            },
        ),
        (
            "color-hdr",
            Geometry::ColorRange {
                color_space: CustomMaskColorSpace::LinearSrgb,
                rgb: [3.1, 1.4, 4.0],
                tolerance: 0.5,
                feather: 2.1,
                density: 0.9,
            },
        ),
        (
            "color-hard",
            Geometry::ColorRange {
                color_space: CustomMaskColorSpace::LinearSrgb,
                rgb: [3.1, 1.4, 4.0],
                tolerance: 1.5,
                feather: 0.0,
                density: 1.0,
            },
        ),
    ] {
        cases.push(case(name, vec![component(Op::Add, geometry)]));
    }
    for gamma in [false, true] {
        let mut c = case(
            if gamma {
                "original-gather-gamma"
            } else {
                "original-gather-linear"
            },
            vec![
                component(
                    Op::Add,
                    Geometry::LuminanceRange {
                        lower: 0.5,
                        upper: 1.8,
                        feather: 1.0,
                        density: 1.0,
                    },
                ),
                component(
                    Op::Intersect,
                    Geometry::ColorRange {
                        color_space: CustomMaskColorSpace::LinearSrgb,
                        rgb: [1.0, 0.5, 2.0],
                        tolerance: 0.8,
                        feather: 2.0,
                        density: 1.0,
                    },
                ),
            ],
        );
        c.request.source_width = 1031;
        c.request.source_height = 73;
        c.encoding = if gamma {
            SourceEncoding::GammaSrgb
        } else {
            SourceEncoding::LinearSrgb
        };
        set_source(&mut c);
        cases.push(c);
    }
    for mask in 0..6 {
        for base in [0, 8, 16] {
            let mut c = case(&format!("semantic-mask-{mask}-channels-{base}"), vec![]);
            for i in 0..8 {
                c.request.document.slots[i].components = vec![component(
                    Op::Add,
                    Geometry::Semantic {
                        mask,
                        semantic: (base + i).min(16) as u8,
                    },
                )];
            }
            c.semantics = Some((
                5,
                3,
                (0..5 * 3 * 68)
                    .map(|i| ((i * 31 + i / 68 * 19) % 256) as u8)
                    .collect(),
            ));
            cases.push(c);
        }
    }
    let mut c = case(
        "semantic-composition",
        vec![
            component(
                Op::Add,
                Geometry::Semantic {
                    mask: 0,
                    semantic: 11,
                },
            ),
            component(Op::Add, Geometry::InvertPrevious),
            brush(Op::Subtract, 0.8, 0.2),
            component(
                Op::Intersect,
                Geometry::Semantic {
                    mask: 3,
                    semantic: 7,
                },
            ),
            linear(),
        ],
    );
    c.semantics = Some((
        2,
        7,
        (0..2 * 7 * 68)
            .map(|i| ((i * 17 + i / 68 * 29) % 256) as u8)
            .collect(),
    ));
    c.request.document.slots[0].invert = true;
    c.request.document.slots[0].amount = 0.73;
    cases.push(c);
    let mut c = case(
        "crop-rotated-outside",
        vec![linear(), brush(Op::Subtract, 0.6, 0.3)],
    );
    c.request.diagnostic_transform = Some(AiTransform {
        identity: 9,
        output_width: 41,
        output_height: 23,
        source_from_output: [1.35, -0.63, -3.7, 0.45, 0.92, -2.3],
    });
    cases.push(c);
    let mut c = case(
        "maximum-points",
        vec![component(
            Op::Add,
            Geometry::Brush {
                points: (0..256)
                    .map(|i| {
                        [
                            ((i * 13) % 251) as f32 / 251.0,
                            ((i * 17) % 253) as f32 / 253.0,
                        ]
                    })
                    .collect(),
                radius: 0.05,
                feather: 0.5,
                density: 0.5,
            },
        )],
    );
    c.request.diagnostic_slot = None;
    cases.push(c);
    let mut c = case("maximum-components", vec![radial(); 256]);
    c.request.diagnostic_slot = None;
    cases.push(c);
    cases
}
