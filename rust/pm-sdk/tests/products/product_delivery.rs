//! Exercise pm-desktop's export worker contract using generated, asymmetric photographs.
//! The decoders and colour checks here do not call the SDK's encoders or EXIF filters.
use crate::qa;

use anyhow::{ensure, Context, Result};
use exif::{Exif, In, Tag, Value};
use image::{imageops, ImageDecoder, ImageEncoder, Rgb, RgbImage, Rgba, RgbaImage};
use pm_engine::ExportColorSpace as Space;
use pm_sdk::{
    ExportDeliveryOptions as Delivery, ExportOptions, PendingExport, PipelineCacheSlotKind, Recipe,
    SdkConfig, Session, WatermarkPosition as Position,
};
use serde_json::json;
use std::{fs, io::Cursor, path::Path};

const SIZE: (u32, u32) = (768, 512);
const CORNERS: [[u8; 3]; 4] = [[210, 45, 50], [24, 180, 55], [32, 70, 204], [200, 176, 37]];

// Saturated quadrants identify flips and channel swaps. The middle strip provides
// repeatable texture for JPEG quality and size checks, even on a small CI runner.
fn source(path: &Path, orientation: u16) -> Result<()> {
    let chart = RgbImage::from_fn(SIZE.0, SIZE.1, |x, y| {
        if (150..362).contains(&y) {
            let v = ((x * 137 + y * 251 + x * y * 79) % 161) as u8;
            Rgb([v + 40, v + 34, v + 62])
        } else {
            Rgb(CORNERS[usize::from(x >= 384) + 2 * usize::from(y >= 256)])
        }
    });
    let ascii = |s: &str| Value::Ascii(vec![s.as_bytes().to_vec()]);
    let fields = [
        (Tag::Model, ascii("QA-Camera")),
        (Tag::Orientation, Value::Short(vec![orientation])),
        (Tag::LensModel, ascii("QA-Lens")),
        (Tag::PhotographicSensitivity, Value::Short(vec![320])),
        (Tag::ExposureTime, Value::Rational(vec![(1, 125).into()])),
        (Tag::GPSLatitudeRef, ascii("N")),
        (
            Tag::GPSLatitude,
            Value::Rational(vec![(12, 1).into(), (34, 1).into(), (56, 1).into()]),
        ),
        (Tag::GPSLongitudeRef, ascii("W")),
        (
            Tag::GPSLongitude,
            Value::Rational(vec![(89, 1).into(), (23, 1).into(), (45, 1).into()]),
        ),
        (Tag::GPSAltitude, Value::Rational(vec![(101, 2).into()])),
    ]
    .map(|(tag, value)| exif::Field {
        tag,
        ifd_num: In::PRIMARY,
        value,
    });
    let mut thumbnail = Vec::new();
    image::codecs::jpeg::JpegEncoder::new(&mut thumbnail).encode_image(&RgbImage::from_pixel(
        16,
        16,
        Rgb([255, 0, 255]),
    ))?;
    let mut writer = exif::experimental::Writer::new();
    for field in &fields {
        writer.push_field(field);
    }
    writer.set_jpeg(&thumbnail, In::THUMBNAIL);
    let mut tiff = Cursor::new(Vec::new());
    writer.write(&mut tiff, true)?;
    let mut encoder =
        image::codecs::jpeg::JpegEncoder::new_with_quality(fs::File::create(path)?, 99);
    encoder.set_exif_metadata(tiff.into_inner())?;
    encoder.encode_image(&chart)?;
    Ok(())
}

fn options(out: &Path, name: &str, format: &str) -> ExportOptions {
    ExportOptions {
        path: out.join(format!("{name}.{format}")),
        format: format.into(),
        ..Default::default()
    }
}

// Decode the actual bytes, including any embedded profile and EXIF, before
// comparing SDK-reported dimensions and length with what the recipient sees.
struct Photo {
    image: RgbImage,
    bytes: u64,
    exif: Option<Exif>,
    icc: Vec<u8>,
    jxl_space: Option<Space>,
}

fn read_exif(bytes: &[u8]) -> Result<Option<Exif>> {
    match exif::Reader::new().read_from_container(&mut Cursor::new(bytes)) {
        Ok(data) => Ok(Some(data)),
        Err(exif::Error::NotFound(_)) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

// Read the codestream itself. Adobe RGB uses custom primaries and has no CICP code.
fn jxl_color(encoding: &jxl_oxide::color::ColourEncoding) -> Option<Space> {
    use jxl_oxide::color::{ColourEncoding, ColourSpace, Primaries, TransferFunction, WhitePoint};
    let ColourEncoding::Enum(c) = encoding else {
        return None;
    };
    if c.colour_space != ColourSpace::Rgb || c.white_point != WhitePoint::D65 {
        return None;
    }
    match (c.primaries, c.tf) {
        (Primaries::Srgb, TransferFunction::Srgb) => Some(Space::Srgb),
        (Primaries::P3, TransferFunction::Srgb) => Some(Space::DisplayP3),
        (Primaries::Custom { red, green, blue }, TransferFunction::Gamma { g, inverted }) => {
            let gamma = if inverted {
                1e7 / f64::from(g)
            } else {
                f64::from(g) / 1e7
            };
            let xy = [red, green, blue].map(|p| [p.x, p.y]);
            (xy == [[640000, 330000], [210000, 710000], [150000, 60000]]
                && (gamma - 563.0 / 256.0).abs() < 0.001)
                .then_some(Space::AdobeRgb)
        }
        _ => None,
    }
}

fn export(
    s: &mut Session,
    recipe: &Recipe,
    opts: ExportOptions,
    delivery: Delivery,
) -> Result<Photo> {
    let path = opts.path.clone();
    let format = opts.format.clone();
    let result = s.export_with_delivery(recipe, opts, delivery)?;
    let bytes = fs::read(&path)?;
    ensure!(
        Path::new(&result.out_path) == path
            && result.bytes_written == bytes.len() as u64
            && !bytes.is_empty()
            && result.hdr_color_metadata.is_none(),
        "SDK file result mismatch: {result:?}"
    );
    let (image, exif, icc, jxl_space) = if format == "jxl" {
        let jxl = jxl_oxide::JxlImage::builder()
            .read(Cursor::new(&bytes))
            .map_err(anyhow::Error::from_boxed)?;
        let render = jxl.render_frame(0).map_err(anyhow::Error::from_boxed)?;
        let mut stream = render.stream_no_alpha();
        let mut rgb = RgbImage::new(jxl.width(), jxl.height());
        ensure!(
            stream.channels() == 3 && stream.write_to_buffer(&mut rgb) == rgb.len(),
            "short JXL frame"
        );
        let exif =
            match jxl
                .aux_boxes()
                .first_exif()
                .map_err(anyhow::Error::from_boxed)?
            {
                jxl_oxide::AuxBoxData::Data(payload) => Some(exif::Reader::new().read_raw(
                    payload.payload()[payload.tiff_header_offset() as usize..].to_vec(),
                )?),
                jxl_oxide::AuxBoxData::NotFound => None,
                _ => anyhow::bail!("incomplete JXL metadata"),
            };
        (
            rgb,
            exif,
            jxl.original_icc().unwrap_or_default().to_vec(),
            jxl_color(&jxl.image_header().metadata.colour_encoding),
        )
    } else {
        let decoder = image::ImageReader::new(Cursor::new(&bytes)).with_guessed_format()?;
        ensure!(
            decoder.format() == image::ImageFormat::from_extension(&format),
            "content type differs from {format}"
        );
        let mut decoder = decoder.into_decoder()?;
        let icc = decoder.icc_profile()?.unwrap_or_default();
        let decoded = image::DynamicImage::from_decoder(decoder)?;
        ensure!(
            matches!(
                decoded.color(),
                image::ColorType::Rgb8 | image::ColorType::Rgba8
            ),
            "not an 8-bit RGB image"
        );
        ensure!(
            decoded
                .as_rgba8()
                .is_none_or(|i| i.pixels().all(|p| p[3] == 255)),
            "non-opaque export"
        );
        (decoded.into_rgb8(), read_exif(&bytes)?, icc, None)
    };
    ensure!(
        image.dimensions() == (result.width, result.height),
        "SDK dimensions differ from decoder"
    );
    Ok(Photo {
        image,
        bytes: result.bytes_written,
        exif,
        icc,
        jxl_space,
    })
}

fn check(
    out: &Path,
    id: &str,
    label: &str,
    test: impl FnOnce() -> Result<(bool, serde_json::Value)>,
) -> Result<()> {
    match test() {
        Ok((ok, metrics)) => qa::record(out, id, label, ok, metrics),
        Err(err) => qa::record(out, id, label, false, json!({"error":format!("{err:#}")})),
    }
}

fn mae(image: &RgbImage, reference: &RgbImage) -> Result<f64> {
    ensure!(
        image.dimensions() == reference.dimensions(),
        "size mismatch {:?} vs {:?}",
        image.dimensions(),
        reference.dimensions()
    );
    let sum: u64 = image
        .iter()
        .zip(reference.iter())
        .map(|(&a, &b)| u64::from(a.abs_diff(b)))
        .sum();
    Ok(sum as f64 / image.len() as f64)
}

fn corners(image: &RgbImage) -> [[u8; 3]; 4] {
    let (w, h) = image.dimensions();
    [(1, 1), (7, 1), (1, 7), (7, 7)].map(|(x, y)| image[(x * w / 8, y * h / 8)].0)
}

fn error(a: [[u8; 3]; 4], b: [[u8; 3]; 4]) -> u8 {
    a.into_iter()
        .flatten()
        .zip(b.into_iter().flatten())
        .map(|(a, b)| a.abs_diff(b))
        .max()
        .unwrap()
}

fn exif_value(exif: Option<&Exif>, tag: Tag) -> Option<String> {
    exif.and_then(|m| m.get_field(tag, In::PRIMARY))
        .map(|f| f.display_value().to_string())
}

fn metadata(photo: &Photo, original: &Exif, keep: bool, gps: bool) -> (bool, serde_json::Value) {
    let data = photo.exif.as_ref();
    let camera = [
        Tag::Model,
        Tag::LensModel,
        Tag::PhotographicSensitivity,
        Tag::ExposureTime,
    ];
    let location = [
        Tag::GPSLatitudeRef,
        Tag::GPSLatitude,
        Tag::GPSLongitudeRef,
        Tag::GPSLongitude,
        Tag::GPSAltitude,
    ];
    let matches = |tag, enabled| {
        let expected = exif_value(Some(original), tag);
        expected.is_some() && exif_value(data, tag) == if enabled { expected } else { None }
    };
    let has_gps = data.is_some_and(|m| m.fields().any(|f| f.tag.context() == exif::Context::Gps));
    let has_exif = data.is_some_and(|m| m.fields().any(|f| f.tag.context() == exif::Context::Exif));
    let thumbnail = data.is_some_and(|m| m.fields().any(|f| f.ifd_num == In::THUMBNAIL));
    let upright = data
        .and_then(|m| m.get_field(Tag::Orientation, In::PRIMARY))
        .is_none_or(|f| f.value.get_uint(0) == Some(1));
    (
        camera.iter().all(|&t| matches(t, keep))
            && location.iter().all(|&t| matches(t, gps))
            && has_gps == gps
            && has_exif == keep
            && !thumbnail
            && upright,
        json!({"keep_camera":keep,"keep_gps":gps,"camera":camera.map(|t|exif_value(data,t)),
           "gps":location.map(|t|exif_value(data,t)),"has_exif":has_exif,"ifd1":thumbnail,"upright":upright}),
    )
}

// Independent reference: decode each RGB triplet to linear light and compare
// the D65 XYZ coordinates using the published primaries of each colour space.
fn xyz(rgb: [u8; 3], space: Space) -> [f64; 3] {
    let matrix = match space {
        Space::Srgb => [
            [0.4124, 0.3576, 0.1805],
            [0.2126, 0.7152, 0.0722],
            [0.0193, 0.1192, 0.9505],
        ],
        Space::DisplayP3 => [
            [0.4866, 0.2657, 0.1982],
            [0.2290, 0.6917, 0.0793],
            [0.0000, 0.0451, 1.0439],
        ],
        Space::AdobeRgb => [
            [0.5767, 0.1856, 0.1882],
            [0.2974, 0.6273, 0.0753],
            [0.0270, 0.0707, 0.9911],
        ],
    };
    let linear = rgb.map(|c| {
        let v = f64::from(c) / 255.;
        if space == Space::AdobeRgb {
            v.powf(563. / 256.)
        } else if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    });
    matrix.map(|row| row.into_iter().zip(linear).map(|(m, v)| m * v).sum())
}

fn color(photo: &Photo, reference: &RgbImage, space: Space) -> (bool, serde_json::Value) {
    let icc = &photo.icc;
    let profile = icc.get(36..40) == Some(b"acsp")
        && icc.get(16..20) == Some(b"RGB ")
        && icc
            .windows(space.label().len())
            .any(|w| w == space.label().as_bytes());
    let tagged = profile || photo.jxl_space == Some(space);
    let exif_color = photo
        .exif
        .as_ref()
        .and_then(|m| m.get_field(Tag::ColorSpace, In::PRIMARY))
        .and_then(|f| f.value.get_uint(0));
    let consistent = exif_color != Some(1) || space == Space::Srgb;
    let values = corners(&photo.image);
    let max_xyz = values
        .into_iter()
        .zip(corners(reference))
        .flat_map(|(a, b)| {
            xyz(a, space)
                .into_iter()
                .zip(xyz(b, Space::Srgb))
                .map(|(a, b)| (a - b).abs())
        })
        .fold(0., f64::max);
    (
        tagged && consistent && max_xyz <= 0.018,
        json!({"space":space,"icc_bytes":icc.len(),"jxl_space":photo.jxl_space,"exif_color":exif_color,
        "profile_matches":tagged,"max_xyz_error":max_xyz,"rgb":values}),
    )
}

fn formats(
    out: &Path,
    s: &mut Session,
    recipe: &Recipe,
    source: &Path,
    base: &RgbImage,
) -> Result<()> {
    let original = read_exif(&fs::read(source)?)?.context("missing source EXIF")?;
    ensure!(
        original.fields().any(|f| f.ifd_num == In::THUMBNAIL),
        "source thumbnail missing"
    );
    for fmt in ["png", "jpg", "tiff", "jxl"] {
        for (variant, space, keep, gps) in [
            ("srgb", Space::Srgb, true, true),
            ("srgb.no_gps", Space::Srgb, true, false),
            ("srgb.no_exif", Space::Srgb, false, false),
            ("p3", Space::DisplayP3, true, false),
            ("adobe", Space::AdobeRgb, false, false),
            ("adobe.exif", Space::AdobeRgb, true, true),
        ] {
            let id = format!("{fmt}.{variant}");
            let privacy = if !keep {
                "移除全部拍摄信息"
            } else if gps {
                "保留拍摄信息与 GPS"
            } else {
                "仅移除 GPS"
            };
            let mut opts = options(out, &id, fmt);
            opts.include_metadata = keep;
            opts.strip_gps = !gps && keep;
            let file = export(
                s,
                recipe,
                opts,
                Delivery {
                    color_space: space,
                    ..Default::default()
                },
            );
            let photo = match file {
                Ok(photo) => photo,
                Err(err) => {
                    qa::record(
                        out,
                        &format!("{id}.decode"),
                        "成片解码",
                        false,
                        json!({"error":format!("{err:#}")}),
                    )?;
                    continue;
                }
            };
            let delta = if space == Space::Srgb {
                Some(mae(&photo.image, base)?)
            } else {
                None
            };
            qa::record(
                out,
                &format!("{id}.decode"),
                &format!("{fmt} {} {privacy}后回读", space.label()),
                photo.image.dimensions() == SIZE
                    && delta.is_none_or(|d| d <= if fmt == "jpg" { 3. } else { 0. }),
                json!({"size":photo.image.dimensions(),"bytes":photo.bytes,"mae_srgb":delta}),
            )?;
            let (ok, metrics) = color(&photo, base, space);
            qa::record(
                out,
                &format!("{id}.color"),
                &format!("{fmt} {} {privacy}后的色彩和标记", space.label()),
                ok,
                metrics,
            )?;
            let (ok, metrics) = metadata(&photo, &original, keep, gps);
            qa::record(
                out,
                &format!("{id}.metadata"),
                &format!("{fmt} {} {privacy}，剥离旧缩略图", space.label()),
                ok,
                metrics,
            )?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires wgpu"]
fn delivery() -> Result<()> {
    qa::run("delivery", |out| {
        let path = out.join("source.jpg");
        source(&path, 1)?;
        let mut session = Session::new(SdkConfig {
            pipeline_cache_slot: Some(PipelineCacheSlotKind::Worker),
            cache_dir: Some(out.join("cache")),
            ..Default::default()
        })?;
        session.open_for_export(&path)?;
        let mut recipe = Recipe::default();
        recipe.params.exposure = 0.35;
        let base = export(
            &mut session,
            &recipe,
            options(out, "edited", "png"),
            Delivery::default(),
        )?
        .image;
        let preview = image::DynamicImage::ImageRgba8(qa::preview(&mut session, &recipe, SIZE.0)?)
            .into_rgb8();
        let delta = mae(&base, &preview)?;
        let input = image::open(&path)?.into_rgb8();
        let changed = mae(&base, &input)?;
        let brightened =
            corners(&base)
                .into_iter()
                .zip(corners(&input))
                .all(|(edited, original)| {
                    edited.iter().max().unwrap() > original.iter().max().unwrap()
                });
        qa::record(
            out,
            "edited",
            "曝光调整后预览与导出一致",
            delta <= 1. && changed > 5. && brightened && error(corners(&base), CORNERS) < 40,
            json!({"preview_mae":delta,"input_mae":changed,"input":corners(&input),"rgb":corners(&base)}),
        )?;
        formats(out, &mut session, &recipe, &path, &base)?;
        jpeg(out, &mut session, &recipe, &base)?;
        overlays(out, &mut session, &recipe)?;
        publication(out, &mut session, &recipe, &path, &base)?;
        exr(out, &mut session, &recipe)?;
        scaled(out, &mut session, &recipe, &base)?;
        // Only these three output formats are also desktop import formats.
        for (format, file, tolerance) in [
            ("jpg", "capped.jpg", 12.),
            ("png", "png.srgb.png", 1.),
            ("tiff", "tiff.srgb.tiff", 1.),
        ] {
            check(
                out,
                &format!("{format}.reopen"),
                &format!("{format} 在 SDK 再次打开后画面一致"),
                || {
                    session.open_for_export(out.join(file))?;
                    let reopened = qa::preview(&mut session, &Recipe::default(), SIZE.0)?;
                    let image = image::DynamicImage::ImageRgba8(reopened).into_rgb8();
                    let delta = mae(&image, &base)?;
                    if format == "jpg" {
                        image.save(out.join("reopened.png"))?;
                    }
                    Ok((
                        delta < tolerance && error(corners(&image), corners(&base)) < 10,
                        json!({"file":file,"mae":delta,"corners":corners(&image)}),
                    ))
                },
            )?;
        }
        Ok(())
    })
}

fn jpeg(out: &Path, s: &mut Session, recipe: &Recipe, base: &RgbImage) -> Result<()> {
    check(
        out,
        "jpg.quality",
        "JPEG 品质 50 和 100 的文件大小与像素误差",
        || {
            let mut sample = |quality| -> Result<_> {
                let mut opts = options(out, &format!("quality_{quality}"), "jpg");
                opts.quality = quality;
                let file = export(s, recipe, opts, Delivery::default())?;
                Ok((file.bytes, mae(&file.image, base)?))
            };
            let low = sample(50)?;
            let high = sample(100)?;
            Ok((
                low.0 < high.0 && low.1 > high.1 && high.1 < 2.,
                json!({"quality_50":{"bytes":low.0,"mae":low.1},"quality_100":{"bytes":high.0,"mae":high.1}}),
            ))
        },
    )?;
    check(
        out,
        "jpg.impossible",
        "即使最低品质也超限时拒绝发布，保留原成片",
        || {
            let opts = options(out, "impossible", "jpg");
            fs::copy(out.join("jpg.srgb.jpg"), &opts.path)?;
            let before = fs::read(&opts.path)?;
            let result = s.export_with_delivery(
                recipe,
                opts.clone(),
                Delivery {
                    max_file_size_kb: Some(1),
                    ..Default::default()
                },
            );
            Ok((
                result
                    .as_ref()
                    .is_err_and(|e| e.to_string().contains("1 KB"))
                    && fs::read(&opts.path)? == before,
                json!({"budget":1024,"error":result.err().map(|e|e.to_string())}),
            ))
        },
    )?;
    check(
        out,
        "jpg.cap",
        "JPEG 限制 64 KB 后仍可回读并保留拍摄信息",
        || {
            let opts = options(out, "capped", "jpg");
            let file = export(
                s,
                recipe,
                opts,
                Delivery {
                    max_file_size_kb: Some(64),
                    ..Default::default()
                },
            )?;
            let original = fs::metadata(out.join("jpg.srgb.jpg"))?.len();
            let delta = mae(&file.image, base)?;
            let source = read_exif(&fs::read(out.join("source.jpg"))?)?.context("missing EXIF")?;
            let (retained, exif) = metadata(&file, &source, true, true);
            Ok((
                original > 65536 && file.bytes <= 65536 && delta < 12. && retained,
                json!({"budget":65536,"before":original,"after":file.bytes,"mae":delta,"exif":exif}),
            ))
        },
    )
}

fn scaled(out: &Path, s: &mut Session, recipe: &Recipe, base: &RgbImage) -> Result<()> {
    let resize = |s: &mut Session,
                  recipe: &Recipe,
                  input: &Path,
                  name: &str,
                  long,
                  size,
                  reference: &RgbImage| {
        check(
            out,
            name,
            &format!("长边 {long} px 缩放、方向、四角颜色及逐像素预览一致性"),
            || {
                let file = export(
                    s,
                    recipe,
                    options(out, name, "png"),
                    Delivery {
                        max_long_edge: Some(long),
                        ..Default::default()
                    },
                )?;
                let color_error = error(corners(&file.image), corners(reference));
                // Corner colors survive a mistaken second resize. All of these
                // charts have matching rounded delivery and preview dimensions.
                // Render independently so the export cannot seed the comparison.
                let mut preview_session = qa::session(input)?;
                let preview = image::DynamicImage::ImageRgba8(qa::preview(
                    &mut preview_session,
                    recipe,
                    long,
                )?)
                .into_rgb8();
                let mismatch = file
                    .image
                    .pixels()
                    .zip(preview.pixels())
                    .filter(|(a, b)| a != b)
                    .count();
                Ok((
                    file.image.dimensions() == size
                        && color_error <= 2
                        && preview.dimensions() == size
                        && mismatch == 0,
                    json!({"long_edge":long,"expected":size,"size":file.image.dimensions(),
                        "corner_error":color_error,"preview":preview.dimensions(),"mismatch":mismatch}),
                ))
            },
        )
    };
    let landscape = out.join("source.jpg");
    resize(
        s,
        recipe,
        &landscape,
        "resize.custom",
        401,
        (401, 267),
        base,
    )?;
    resize(s, recipe, &landscape, "resize.no_upscale", 2048, SIZE, base)?;
    // Orientation 1 is the reference photograph. For each of the other seven
    // values compare all output pixels against an independent coordinate transform.
    for orientation in 2..=8 {
        let path = out.join(format!("source_{orientation}.jpg"));
        source(&path, orientation)?;
        let oriented = match orientation {
            2 => imageops::flip_horizontal(base),
            3 => imageops::rotate180(base),
            4 => imageops::flip_vertical(base),
            5 => imageops::rotate90(&imageops::flip_vertical(base)),
            6 => imageops::rotate90(base),
            7 => imageops::rotate90(&imageops::flip_horizontal(base)),
            8 => imageops::rotate270(base),
            _ => unreachable!(),
        };
        s.open_for_export(&path)?;
        let id = format!("orientation.exif{orientation}");
        check(
            out,
            &id,
            &format!("EXIF 方向 {orientation} 正确变换像素并归正方向标签"),
            || {
                let file = export(s, recipe, options(out, &id, "png"), Delivery::default())?;
                let tag = file
                    .exif
                    .as_ref()
                    .and_then(|m| m.get_field(Tag::Orientation, In::PRIMARY))
                    .and_then(|f| f.value.get_uint(0));
                let delta = mae(&file.image, &oriented)?;
                Ok((
                    tag == Some(1) && delta <= 1.,
                    json!({"input_orientation":orientation,"output_orientation":tag,"mae":delta,"size":file.image.dimensions()}),
                ))
            },
        )?;
        if orientation == 6 {
            resize(
                s,
                recipe,
                &path,
                "resize.portrait",
                401,
                (267, 401),
                &oriented,
            )?;
        }
    }
    let panorama = out.join("panorama.png");
    imageops::resize(base, 4096, 512, imageops::FilterType::Nearest).save(&panorama)?;
    s.open_for_export(&panorama)?;
    for (long, short) in [(2048, 256), (3840, 480)] {
        resize(
            s,
            &Recipe::default(),
            &panorama,
            &format!("resize.{long}"),
            long,
            (long, short),
            base,
        )?;
    }
    Ok(())
}

fn overlays(out: &Path, s: &mut Session, recipe: &Recipe) -> Result<()> {
    // All overlays use the resized image: check that placement is computed in final pixels.
    let settings = Delivery {
        max_long_edge: Some(384),
        ..Default::default()
    };
    let mut render = |name: &str, delivery| -> Result<RgbImage> {
        Ok(export(s, recipe, options(out, name, "png"), delivery)?.image)
    };
    let base = render("overlay_reference", settings.clone())?;
    ensure!(
        base.dimensions() == (384, 256),
        "overlay fixture was not resized"
    );
    for (percent, pad, color) in [(2, 5, [255; 3]), (4, 10, [20, 20, 22]), (6, 15, [255; 3])] {
        let id = format!("border.{percent}");
        check(
            out,
            &id,
            &format!("{percent}% 等宽画框、填色及内图保护"),
            || {
                let img = render(
                    &id,
                    Delivery {
                        border_width_pct: percent as f32,
                        border_color_rgb: color,
                        ..settings.clone()
                    },
                )?;
                let size = (384 + 2 * pad, 256 + 2 * pad);
                let mut outside = 0;
                let mut inside = 0;
                for (x, y, p) in img.enumerate_pixels() {
                    if (pad..384 + pad).contains(&x) && (pad..256 + pad).contains(&y) {
                        inside += usize::from(*p != base[(x - pad, y - pad)]);
                    } else {
                        outside += usize::from(p.0 != color);
                    }
                }
                Ok((
                    img.dimensions() == size && outside == 0 && inside == 0,
                    json!({"expected":size,"size":img.dimensions(),"padding":pad,"color":color,"wrong_border":outside,"changed_inside":inside}),
                ))
            },
        )?;
    }

    let logo = RgbaImage::from_fn(24, 16, |x, _| {
        Rgba([255, 0, 240, [0, 128, 255][(x / 8) as usize]])
    });
    logo.save(out.join("logo.png"))?;
    logo.save(out.join("logo.webp"))?;
    for (id, pos, ox, oy) in [
        ("top_left", Position::TopLeft, 10, 10),
        ("top_center", Position::TopCenter, 180, 10),
        ("top_right", Position::TopRight, 350, 10),
        ("middle_left", Position::MiddleLeft, 10, 120),
        ("center", Position::Center, 180, 120),
        ("middle_right", Position::MiddleRight, 350, 120),
        ("bottom_left", Position::BottomLeft, 10, 230),
        ("bottom_center", Position::BottomCenter, 180, 230),
        ("bottom_right", Position::BottomRight, 350, 230),
    ] {
        let id = format!("watermark.{id}");
        check(
            out,
            &id,
            "图片水印位置、透明通道、不透明度与框外保护",
            || {
                let (name, opacity) = if pos == Position::Center {
                    ("logo.webp", 15)
                } else {
                    ("logo.png", 72)
                };
                let img = render(
                    &id,
                    Delivery {
                        watermark_image_path: Some(out.join(name)),
                        watermark_position: pos,
                        watermark_opacity: opacity as f32 / 100.,
                        ..settings.clone()
                    },
                )?;
                ensure!(
                    img.dimensions() == base.dimensions(),
                    "watermark resized image"
                );
                let mut wrong = 0;
                let mut leaked = 0;
                let mut changed = 0;
                for (x, y, p) in img.enumerate_pixels() {
                    let b = base[(x, y)];
                    if (ox..ox + 24).contains(&x) && (oy..oy + 16).contains(&y) && x - ox >= 8 {
                        let mark = logo[(x - ox, y - oy)];
                        let alpha = u32::from(mark[3]) * opacity;
                        changed += usize::from(*p != b);
                        for i in 0..3 {
                            let expected = (u32::from(b[i]) * (25500 - alpha)
                                + u32::from(mark[i]) * alpha
                                + 12750)
                                / 25500;
                            wrong += usize::from(expected.abs_diff(u32::from(p[i])) > 1);
                        }
                    } else {
                        leaked += usize::from(*p != b);
                    }
                }
                Ok((
                    wrong == 0 && leaked == 0 && changed == 256,
                    json!({"logo":name,"position":pos,"origin":[ox,oy],"opacity":opacity,"bad_channels":wrong,
                    "changed":changed,"changed_outside_or_transparent":leaked}),
                ))
            },
        )?;
    }
    check(
        out,
        "watermark.text",
        "文字水印按签名变化且仅出现在右下角",
        || {
            let mut text = |name: &str| {
                render(
                    name,
                    Delivery {
                        watermark_text: Some(name.into()),
                        watermark_opacity: 1.,
                        ..settings.clone()
                    },
                )
            };
            let a = text("PixelMaster")?;
            let b = text("StudioPhoto")?;
            ensure!(
                a.dimensions() == base.dimensions() && b.dimensions() == base.dimensions(),
                "text resized image"
            );
            let mut changed = [0; 2];
            let mut leaked = 0;
            let mut different = 0;
            for (x, y, p) in base.enumerate_pixels() {
                for (i, img) in [&a, &b].iter().enumerate() {
                    if *p != img[(x, y)] {
                        changed[i] += 1;
                        leaked += usize::from(x < 230 || x > 375 || y < 220 || y > 247);
                    }
                }
                different += usize::from(a[(x, y)] != b[(x, y)]);
            }
            let diff = RgbImage::from_fn(384, 256, |x, y| {
                Rgb(std::array::from_fn(|i| {
                    base[(x, y)][i].abs_diff(a[(x, y)][i]).saturating_mul(8)
                }))
            });
            diff.save(out.join("watermark_text_diff8.png"))?;
            Ok((
                changed.iter().all(|n| *n > 60) && leaked == 0 && different > 60,
                json!({"changed":changed,"changed_outside":leaked,"different_glyph_pixels":different}),
            ))
        },
    )
}

fn publication(
    out: &Path,
    s: &mut Session,
    recipe: &Recipe,
    source: &Path,
    base: &RgbImage,
) -> Result<()> {
    // Match queue.rs: stage to an extensionless path, then publish under the
    // original operation stamp with every project original protected.
    let directory = out.join("交付");
    fs::create_dir(&directory)?;
    let target = directory.join("样张_精修.png");
    let previous = directory.join("样张_精修_1.png");
    let next = directory.join("样张_精修_2.png");
    let other = directory.join("另一张原片.png");
    let saved = fs::read(source)?;
    let sentinel = b"previous delivery";
    fs::write(&target, sentinel)?;
    fs::write(&previous, sentinel)?;
    fs::copy(source, &other)?;
    let stage = directory.join(".pm-pending");
    let cancel = s.cancellation_token();
    let mut publish = |to: &Path, overwrite: bool, cancelled: bool| -> Result<_> {
        let stamp = cancel.capture();
        let mut opts = options(out, "staging", "png");
        opts.path = stage.clone();
        let result = s.export_with_delivery(recipe, opts, Delivery::default())?;
        let temp = tempfile::TempPath::try_from_path(stage.clone())?;
        ensure!(
            result.bytes_written == fs::metadata(&temp)?.len(),
            "incomplete staging file"
        );
        let commit =
            PendingExport::prepare_publication(to, temp, [source, other.as_path()], overwrite)?;
        if cancelled {
            cancel.cancel();
            cancel.reset();
        }
        cancel.with_current_operation_commit(&stamp, commit)
    };
    check(
        out,
        "publish.suffix",
        "重名自动递增且保留旧成片",
        || {
            let path = publish(&target, false, false)?;
            Ok((
                path == next
                    && image::open(&path)?.into_rgb8() == *base
                    && fs::read(&target)? == sentinel
                    && fs::read(&previous)? == sentinel
                    && !stage.exists(),
                json!({"published":path.file_name().unwrap_or_default().to_string_lossy(),"staged":stage.exists()}),
            ))
        },
    )?;
    check(
        out,
        "publish.cancel",
        "交付前取消后保留已有成片并清理暂存",
        || {
            let result = publish(&target, true, true);
            Ok((
                result
                    .as_ref()
                    .is_err_and(|e| e.is::<pm_sdk::SdkCancellation>())
                    && fs::read(&target)? == sentinel
                    && !stage.exists(),
                json!({"result":format!("{result:?}"),"staged":stage.exists()}),
            ))
        },
    )?;
    check(
        out,
        "publish.overwrite",
        "允许覆盖时仅替换指定成片",
        || {
            let path = publish(&target, true, false)?;
            Ok((
                path == target
                    && image::open(&path)?.into_rgb8() == *base
                    && fs::read(&previous)? == sentinel
                    && !stage.exists(),
                json!({"published":path.file_name().unwrap_or_default().to_string_lossy(),"staged":stage.exists()}),
            ))
        },
    )?;
    check(
        out,
        "publish.project_original",
        "覆盖选项保护其他项目原片",
        || {
            let path = publish(&other, true, false)?;
            Ok((
                path == directory.join("另一张原片_1.png")
                    && image::open(&path)?.into_rgb8() == *base
                    && fs::read(&other)? == saved
                    && !stage.exists(),
                json!({"published":path.file_name().unwrap_or_default().to_string_lossy(),"staged":stage.exists()}),
            ))
        },
    )?;
    let alias = directory.join("原图别名.jpg");
    fs::hard_link(source, &alias)?;
    for (name, path) in [("source", source), ("hardlink", alias.as_path())] {
        let opts = ExportOptions {
            path: path.to_path_buf(),
            ..Default::default()
        };
        let result = s.export_with_delivery(recipe, opts, Delivery::default());
        qa::record(
            out,
            &format!("publish.{name}"),
            "禁止直接覆盖原图或其硬链接",
            result.is_err() && fs::read(source)? == saved && fs::read(path)? == saved,
            json!({"rejected":result.is_err(),"path":path.file_name().unwrap_or_default().to_string_lossy()}),
        )?;
    }
    let before = fs::read(&target)?;
    let opts = ExportOptions {
        path: target.clone(),
        format: "png".into(),
        ..Default::default()
    };
    let failed = s.export_with_delivery(
        recipe,
        opts,
        Delivery {
            watermark_image_path: Some(out.join("missing.png")),
            ..Default::default()
        },
    );
    let leftovers = fs::read_dir(&directory)?
        .filter_map(Result::ok)
        .filter(|f| f.file_name().to_string_lossy().starts_with('.'))
        .count();
    qa::record(
        out,
        "publish.failed",
        "水印文件失效时保留上次成片并清理暂存",
        failed.is_err() && fs::read(target)? == before && leftovers == 0,
        json!({"error":failed.err().map(|e|e.to_string()),"leftovers":leftovers}),
    )
}

fn exr(out: &Path, s: &mut Session, recipe: &Recipe) -> Result<()> {
    use exr::meta::attribute::{AttributeValue, SampleType, Text};
    let opts = options(out, "hdr_disabled", "exr");
    let result = s.export_with_delivery(recipe, opts.clone(), Delivery::default());
    qa::record(
        out,
        "exr.guard",
        "未启用 HDR 时拒绝 EXR 且无残留文件",
        result
            .as_ref()
            .is_err_and(|e| format!("{e:#}").contains("HDR"))
            && !opts.path.exists(),
        json!({"error":result.err().map(|e|format!("{e:#}"))}),
    )?;
    check(
        out,
        "exr.readback",
        "OpenEXR 浮点成片回读及线性色彩信息",
        || {
            let mut hdr = recipe.clone();
            hdr.params.hdr_enabled = true;
            let opts = options(out, "linear", "exr");
            let result = s.export_with_delivery(&hdr, opts.clone(), Delivery::default())?;
            let color = result.hdr_color_metadata.context("missing EXR metadata")?;
            let meta = exr::prelude::MetaData::read_from_file(&opts.path, true)?;
            let header = meta.headers.first().context("missing EXR header")?;
            let size = (header.layer_size.0 as u32, header.layer_size.1 as u32);
            ensure!(
                size == SIZE && meta.headers.len() == 1,
                "unexpected EXR layer size or count"
            );
            let pixels = exr::prelude::read_first_rgba_layer_from_file(
                &opts.path,
                |size, _| vec![[f32::NAN; 4]; size.area()],
                |buf, pos, rgba: (f32, f32, f32, f32)| {
                    buf[pos.y() * SIZE.0 as usize + pos.x()] = [rgba.0, rgba.1, rgba.2, rgba.3]
                },
            )?;
            let rgba = pixels.layer_data.channel_data.pixels;
            let valid = rgba
                .iter()
                .all(|px| px[3] == 1. && px[..3].iter().all(|c| c.is_finite() && *c >= 0.));
            let min = rgba.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
            let max = rgba.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
            let f32_channels = header
                .channels
                .list
                .iter()
                .filter(|c| c.sample_type == SampleType::F32)
                .count();
            let transfer = header
                .own_attributes
                .other
                .get(&Text::from("pixelmasterTransfer"));
            Ok((
                (result.width, result.height) == SIZE
                    && fs::metadata(&opts.path)?.len() == result.bytes_written
                    && f32_channels == 4
                    && valid
                    && max - min > 0.1
                    && color.transfer == "linear"
                    && transfer == Some(&AttributeValue::Text(Text::from("linear")))
                    && header.own_attributes.white_luminance == Some(color.reference_white_nits)
                    && header
                        .shared_attributes
                        .chromaticities
                        .as_ref()
                        .is_some_and(|c| c.white == exr::math::Vec2(0.3127, 0.329)),
                json!({"size":size,"f32_channels":f32_channels,"valid_pixels":valid,"red_range":[min,max],"color":color,"bytes":result.bytes_written}),
            ))
        },
    )
}
