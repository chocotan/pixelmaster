//! Camera autofocus area and subject point extraction from MakerNotes and EXIF.
//!
//! Adapted from CalibRaw's `focus_point` and `raw_containers` decoders to read
//! MakerNote AF coordinates across Canon (CR2/CR3), Nikon, Sony, Fujifilm (RAF),
//! Panasonic (RW2), Olympus/OM SYSTEM (ORF), Leica, Adobe DNG (`MakN`), and
//! standard EXIF `SubjectArea`/`SubjectLocation`, mapped into upright image space.

use exif::{Context as ExifContext, Exif, Field, In, Rational, Reader, Tag, Value};
use image::metadata::Orientation;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;

const MAX_EXIF_SCAN_BYTES: u64 = 64 * 1024 * 1024;
const TIFF_HEAD_BYTES: u64 = 1 << 20;
const JPEG_HEAD_BYTES: u64 = 128 * 1024;
const RAF_JPEG_OFFSET: u64 = 84;
const RW2_JPG_FROM_RAW: u16 = 0x002e;
const ASPECT_TOLERANCE: f32 = 0.02;
const MIN_AREA_EDGE: f32 = 0.04;
const DNG_PRIVATE_DATA: Tag = Tag(ExifContext::Tiff, 0xc634);
const CR3_METADATA_UUID: [u8; 16] = [
    0x85, 0xc0, 0xb6, 0x87, 0x82, 0x0f, 0x11, 0xe0, 0x81, 0x11, 0xf4, 0xce, 0x46, 0x2b, 0x6a, 0x48,
];

/// Normalized camera autofocus region in upright image coordinates (`0.0..=1.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FocusArea {
    pub center: [f32; 2],
    pub size: [f32; 2],
}

/// Extract the camera-reported autofocus box in normalized upright coordinates (`[0, 1]`).
///
/// `dimensions` is the decoded image size **before** inverse EXIF transform (or if already
/// oriented when `raw` EXIF matches, `Orientation` rotates/flips the normalized point to align
/// with the upright image dimensions). When the file reports manual focus or lacks AF tags,
/// returns `None`.
pub fn extract_focus_area(path: &Path, dimensions: [u32; 2]) -> Option<FocusArea> {
    if dimensions[0] == 0 || dimensions[1] == 0 {
        return None;
    }
    let mut file = File::open(path).ok()?;
    if let Some(exif) = read_tiff_head(&mut file) {
        return focus_from_exif(&exif, dimensions);
    }
    if let Some(contents) = read_raw_container_contents(&mut file) {
        return focus_from_fields(contents.fields.iter(), contents.focus, dimensions);
    }
    let len = file.metadata().ok()?.len();
    if len > MAX_EXIF_SCAN_BYTES {
        return None;
    }
    file.rewind().ok()?;
    let mut reader = Reader::new();
    reader.continue_on_error(true);
    let exif = reader
        .read_from_container(&mut std::io::BufReader::new(file))
        .or_else(|error| error.distill_partial_result(|_| {}))
        .ok()?;
    focus_from_exif(&exif, dimensions)
}

#[derive(Clone, Copy, Debug)]
struct FocusPoint {
    center: [f32; 2],
    size: [f32; 2],
    frame: Frame,
    orientation: Orientation,
}

#[derive(Clone, Copy, Debug)]
enum Frame {
    Stated([f32; 2]),
    Photo(Option<[f32; 2]>),
}

struct ContainerContents {
    fields: Vec<Field>,
    focus: Option<FocusPoint>,
}

impl FocusPoint {
    fn in_pixels(center: [f32; 2], size: [f32; 2], frame: [f32; 2]) -> Option<Self> {
        let [width, height] = frame;
        (width > 0.0 && height > 0.0).then(|| Self {
            center: [center[0] / width, center[1] / height],
            size: [size[0] / width, size[1] / height],
            frame: Frame::Stated(frame),
            orientation: Orientation::NoTransforms,
        })
    }

    fn of_maker_note(exif: &Exif) -> Option<Self> {
        let field = |tag| exif.get_field(tag, In::PRIMARY);
        let make = field(Tag::Make).and_then(ascii).unwrap_or_default();
        let (note, data, note_start, origin) = match field(Tag::MakerNote).map(|f| &f.value) {
            Some(Value::Undefined(note, offset)) => (&note[..], exif.buf(), *offset as usize, 0),
            _ => {
                let (note, offset) = adobe_maker_note(&field(DNG_PRIVATE_DATA)?.value)?;
                (note, note, 0, offset)
            }
        };
        let is = |sig: &[u8]| note.starts_with(sig);
        let in_note = |start| Directory::at(note, start);
        let in_exif = |start| {
            Some(Directory {
                origin,
                ..Directory::at(data, note_start + start)?
            })
        };
        let point = if is(b"Nikon\0\x02") {
            nikon_point(&Directory::of_tiff(note.get(10..)?)?)
        } else if is(b"FUJIFILM") {
            let start = u32::from_le_bytes(note.get(8..12)?.try_into().ok()?);
            fujifilm_point(&in_note(start as usize)?, exif_frame(field)?)
        } else if is(b"OLYMPUS\0") {
            olympus_point(&in_note(12)?)
        } else if is(b"OM SYSTEM\0") {
            olympus_point(&in_note(16)?)
        } else if is(b"OLYMP\0") {
            olympus_point(&in_exif(8)?)
        } else if is(b"Panasonic\0") {
            panasonic_point(&in_exif(12)?)
        } else if is(b"LEICA CAMERA AG\0") {
            panasonic_point(&in_exif(18)?)
        } else if is(b"LEICA\0") {
            let directory = match note.get(6..8)? {
                [0x01 | 0x04..=0x07 | 0x10 | 0x1a, 0] => in_note(8),
                [0x08..=0x0a, 0] => in_exif(8),
                _ => None,
            };
            leica_point(&directory?)
        } else if is(b"SONY DSC ") || is(b"SONY CAM ") {
            sony_point(&in_exif(12)?)
        } else if make.starts_with("SONY") {
            sony_point(&in_exif(0)?)
        } else if make.starts_with("Canon") {
            let model = field(Tag::Model).and_then(ascii).unwrap_or_default();
            canon_point(&in_exif(0)?, &model)
        } else {
            None
        }?;
        let frame = match point.frame {
            Frame::Photo(None) => Frame::Photo(exif_frame(field)),
            frame => frame,
        };
        if let Frame::Stated([width, height]) | Frame::Photo(Some([width, height])) = frame {
            if height > width {
                return None;
            }
        }
        Some(Self { frame, ..point })
    }

    fn of_cr3_note(tiff: &[u8], model: &str) -> Option<Self> {
        canon_point(&Directory::of_tiff(tiff)?, model)
    }

    fn of_photo<'a>(
        noted: Option<Self>,
        primary: impl Fn(Tag) -> Option<&'a Field> + Copy,
    ) -> Option<Self> {
        let orientation = primary(Tag::Orientation)
            .and_then(|field| field.value.get_uint(0))
            .and_then(|value| Orientation::from_exif(u8::try_from(value).ok()?))
            .unwrap_or(Orientation::NoTransforms);
        let point = noted.or_else(|| subject_point(primary))?;
        Some(Self {
            orientation,
            ..point
        })
    }

    fn upright(&self, upright_dimensions: [u32; 2]) -> Option<FocusArea> {
        let [width, height] = upright_dimensions.map(|e| e as f32);
        let inside = |share: f32| share > 0.0 && share < 1.0;
        if !self.center.into_iter().all(inside) {
            return None;
        }
        let photo = [width, height];
        let covered = match self.frame {
            Frame::Stated(frame) => covered_part(frame, photo)?,
            Frame::Photo(Some(size)) if !same_shape(size, photo) => return None,
            Frame::Photo(_) => [1.0; 2],
        };
        let least = width.max(height) * MIN_AREA_EDGE;
        let [x, y] = std::array::from_fn(|axis| 0.5 + (self.center[axis] - 0.5) * covered[axis]);
        let edge = |size: f32, photo: f32| size.max(least / photo).min(1.0);
        let w = edge(self.size[0] * covered[0], width);
        let h = edge(self.size[1] * covered[1], height);
        let (center, size) = match self.orientation {
            Orientation::NoTransforms => ([x, y], [w, h]),
            Orientation::FlipHorizontal => ([1.0 - x, y], [w, h]),
            Orientation::Rotate180 => ([1.0 - x, 1.0 - y], [w, h]),
            Orientation::FlipVertical => ([x, 1.0 - y], [w, h]),
            Orientation::Rotate90FlipH => ([y, x], [h, w]),
            Orientation::Rotate90 => ([1.0 - y, x], [h, w]),
            Orientation::Rotate270FlipH => ([1.0 - y, 1.0 - x], [h, w]),
            Orientation::Rotate270 => ([y, 1.0 - x], [h, w]),
        };
        Some(FocusArea { center, size })
    }
}

fn focus_from_exif(exif: &Exif, upright_dimensions: [u32; 2]) -> Option<FocusArea> {
    focus_from_fields(
        exif.fields(),
        FocusPoint::of_maker_note(exif),
        upright_dimensions,
    )
}

fn focus_from_fields<'a>(
    fields: impl Iterator<Item = &'a Field>,
    noted_focus: Option<FocusPoint>,
    upright_dimensions: [u32; 2],
) -> Option<FocusArea> {
    let fields: Vec<&Field> = fields.collect();
    let primary = |tag: Tag| {
        fields
            .iter()
            .rev()
            .copied()
            .find(|field| field.tag == tag && field.ifd_num == In::PRIMARY)
    };
    let point = FocusPoint::of_photo(noted_focus, primary)?;
    point.upright(upright_dimensions)
}

fn covered_part(frame: [f32; 2], photo: [f32; 2]) -> Option<[f32; 2]> {
    if same_shape(frame, photo) {
        return Some([1.0; 2]);
    }
    let part = [frame[0] / photo[0], frame[1] / photo[1]];
    let whole = part.map(|p| (p - 1.0).abs() <= ASPECT_TOLERANCE);
    (whole.contains(&true) && part.iter().zip(whole).all(|(p, w)| w || *p < 1.0))
        .then(|| part.map(|p| p.min(1.0)))
}

fn same_shape(a: [f32; 2], b: [f32; 2]) -> bool {
    let (ar, br) = (a[0] / a[1].max(1.0), b[0] / b[1].max(1.0));
    (ar / br - 1.0).abs() <= ASPECT_TOLERANCE
        || (ar / (1.0 / br) - 1.0).abs() <= ASPECT_TOLERANCE
}

fn adobe_maker_note(private: &Value) -> Option<(&[u8], usize)> {
    let (Value::Byte(private) | Value::Undefined(private, _)) = private else {
        return None;
    };
    let long = |bytes: &[u8]| Some(u32::from_be_bytes(*bytes.first_chunk()?) as usize);
    let mut records = private.strip_prefix(b"Adobe\0")?;
    loop {
        let (name, rest) = records.split_first_chunk::<4>()?;
        let (record, following) = rest.get(4..)?.split_at_checked(long(rest)?)?;
        if name == b"MakN" {
            return Some((record.get(6..)?, long(record.get(2..)?)?));
        }
        records = following.get(record.len() % 2..)?;
    }
}

fn exif_frame<'a>(field: impl Fn(Tag) -> Option<&'a Field>) -> Option<[f32; 2]> {
    let edge = |tag| field(tag)?.value.get_uint(0).filter(|e| *e > 0);
    Some([
        edge(Tag::PixelXDimension)? as f32,
        edge(Tag::PixelYDimension)? as f32,
    ])
}

fn subject_point<'a>(primary: impl Fn(Tag) -> Option<&'a Field> + Copy) -> Option<FocusPoint> {
    let values = |tag| -> Option<Vec<f32>> {
        let values = primary(tag)?.value.iter_uint()?;
        Some(values.map(|v| v as f32).collect())
    };
    let position = values(Tag::SubjectArea).or_else(|| values(Tag::SubjectLocation))?;
    let (center, size) = match position[..] {
        [x, y] => ([x, y], [0.0; 2]),
        [x, y, diameter] => ([x, y], [diameter; 2]),
        [x, y, width, height] => ([x, y], [width, height]),
        _ => return None,
    };
    in_photo_pixels(center, size, exif_frame(primary)?)
}

fn canon_point(note: &Directory, model: &str) -> Option<FocusPoint> {
    let newer = [0x0026, 0x003c]
        .into_iter()
        .find_map(|tag| note.shorts(tag).filter(|record| record.len() > 8));
    let count_at = if newer.is_some() { 2 } else { 0 };
    let record = newer.or_else(|| note.shorts(0x0012))?;
    if count_at == 2 && record[1] == 0 {
        return None;
    }
    let count = usize::from(*record.get(count_at)?);
    let [width, height] = [*record.get(count_at + 4)?, *record.get(count_at + 5)?].map(f32::from);
    let signed = |index: usize| record.get(index).map(|&v| f32::from(v as i16));
    let (sizes, columns) = if count_at == 2 { (8, 2) } else { (6, 0) };
    let positions = if count_at == 2 {
        sizes + columns * count
    } else {
        8
    };
    let in_focus = positions + 2 * count;
    let mut bounds: Option<[f32; 4]> = None;
    for area in 0..count {
        let flags = *record.get(in_focus + area / 16)?;
        if flags & (1 << (area % 16)) == 0 {
            continue;
        }
        let (w, h) = if count_at == 2 {
            (signed(sizes + area)?, signed(sizes + count + area)?)
        } else {
            (signed(sizes)?, signed(sizes + 1)?)
        };
        let (x, y) = (signed(positions + area)?, signed(positions + count + area)?);
        let [left, top, right, bottom] = bounds.unwrap_or([
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ]);
        bounds = Some([
            left.min(x - w / 2.0),
            top.min(y - h / 2.0),
            right.max(x + w / 2.0),
            bottom.max(y + h / 2.0),
        ]);
    }
    let [left, top, right, bottom] = bounds?;
    let down = if model.contains("EOS") { -1.0 } else { 1.0 };
    let center = [
        width / 2.0 + (left + right) / 2.0,
        height / 2.0 + (top + bottom) / 2.0 * down,
    ];
    FocusPoint::in_pixels(center, [right - left, bottom - top], [width, height])
}

fn nikon_point(note: &Directory) -> Option<FocusPoint> {
    if note.bytes(0x0007).is_some_and(|mode| mode.starts_with(b"M")) {
        return None;
    }
    let record = note.bytes(0x00b7)?;
    let on_sensor = *record.get(4)? == 1;
    let coordinates_available = *record.get(7)? == 1;
    let (start, stated) = match record.get(..4)? {
        b"0100" => (0x10, on_sensor),
        b"0101" => (0x46, on_sensor),
        b"0300" | b"0301" => (0x2a, coordinates_available),
        b"0400" | b"0401" | b"0402" => (0x3e, coordinates_available),
        _ => return None,
    };
    if !stated {
        return None;
    }
    let values = note.as_shorts(record.get(start..start + 12)?);
    let [width, height, x, y, w, h] = <[u16; 6]>::try_from(values).ok()?.map(f32::from);
    FocusPoint::in_pixels([x, y], [w, h], [width, height])
}

fn sony_point(note: &Directory) -> Option<FocusPoint> {
    let location = <[u16; 4]>::try_from(note.shorts(0x2027)?).ok()?;
    let [width, height, x, y] = location.map(f32::from);
    let manual = note
        .bytes(0x201b)
        .is_some_and(|mode| mode.first() == Some(&0));
    if manual && [x, y] == [width / 2.0, height / 2.0] {
        return None;
    }
    let size = match note.shorts(0x2037).as_deref() {
        Some(&[w, h, set]) if set != 0 => [f32::from(w), f32::from(h)],
        _ => [0.0; 2],
    };
    FocusPoint::in_pixels([x, y], size, [width, height])
}

fn fujifilm_point(note: &Directory, frame: [f32; 2]) -> Option<FocusPoint> {
    if note.shorts(0x1021)?.first() == Some(&1) {
        return None;
    }
    let point = <[u16; 2]>::try_from(note.shorts(0x1023)?).ok()?;
    in_photo_pixels(point.map(f32::from), [0.0; 2], frame)
}

fn panasonic_point(note: &Directory) -> Option<FocusPoint> {
    if note.shorts(0x0007)?.first() == Some(&2) {
        return None;
    }
    let size = note.rationals(0x00de).unwrap_or_default();
    let edge = |tag| Some(note.long(note.bytes(tag)?)? as f32).filter(|e| *e > 0.0);
    Some(FocusPoint {
        size: match size[..] {
            [w, h] if w <= 1.0 && h <= 1.0 => [w, h],
            _ => [0.0; 2],
        },
        frame: Frame::Photo(edge(0x004b).zip(edge(0x004c)).map(<[f32; 2]>::from)),
        ..fraction_point(&note.rationals(0x004d)?)?
    })
}

fn leica_point(note: &Directory) -> Option<FocusPoint> {
    fraction_point(&note.rationals(0x044d)?)
}

fn olympus_point(note: &Directory) -> Option<FocusPoint> {
    let settings = note.directory(0x2020)?;
    if settings.shorts(0x0302)?.first() == Some(&0) {
        return None;
    }
    let size = match settings.shorts(0x030a).as_deref() {
        Some(&[frame_w, frame_h, _, _, w, h, ..]) if frame_w > 0 && frame_h > 0 => {
            [f32::from(w) / f32::from(frame_w), f32::from(h) / f32::from(frame_h)]
        }
        _ => [0.0; 2],
    };
    Some(FocusPoint {
        size,
        ..fraction_point(settings.rationals(0x0305)?.get(1..3)?)?
    })
}

fn in_photo_pixels(center: [f32; 2], size: [f32; 2], photo: [f32; 2]) -> Option<FocusPoint> {
    Some(FocusPoint {
        frame: Frame::Photo(Some(photo)),
        ..FocusPoint::in_pixels(center, size, photo)?
    })
}

fn fraction_point(position: &[f32]) -> Option<FocusPoint> {
    Some(FocusPoint {
        center: position.try_into().ok()?,
        size: [0.0; 2],
        frame: Frame::Photo(None),
        orientation: Orientation::NoTransforms,
    })
}

fn ascii(field: &Field) -> Option<String> {
    match &field.value {
        Value::Ascii(items) => items
            .first()
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .map(|s| s.trim_end_matches('\0').trim().to_string()),
        _ => None,
    }
}

struct Directory<'a> {
    data: &'a [u8],
    origin: usize,
    first_entry: usize,
    entry_count: usize,
    little_endian: bool,
}

impl<'a> Directory<'a> {
    fn at(data: &'a [u8], start: usize) -> Option<Self> {
        let [first, second] = data.get(start..)?.first_chunk::<2>().copied()?;
        Some(Self {
            data,
            origin: 0,
            first_entry: start + 2,
            entry_count: usize::from(first.max(second)),
            little_endian: first >= second,
        })
    }

    fn of_tiff(data: &'a [u8]) -> Option<Self> {
        let offset = data.get(4..8)?.try_into().ok()?;
        let start = match data.get(..2)? {
            b"II" => u32::from_le_bytes(offset),
            b"MM" => u32::from_be_bytes(offset),
            _ => return None,
        };
        Self::at(data, start as usize)
    }

    fn place(&self, tag: u16) -> Option<Range<usize>> {
        let (position, entry) = (0..self.entry_count)
            .map(|index| self.first_entry + index * 12)
            .map_while(|position| Some((position, self.data.get(position..position + 12)?)))
            .find(|(_, entry)| self.short(entry) == Some(tag))?;
        let value_size = match self.short(&entry[2..])? {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 | 13 => 4,
            5 | 10 | 12 => 8,
            _ => return None,
        };
        let length = (self.long(&entry[4..])? as usize).checked_mul(value_size)?;
        let start = if length <= 4 {
            position + 8
        } else {
            self.offset(&entry[8..])?
        };
        Some(start..start.checked_add(length)?)
    }

    fn bytes(&self, tag: u16) -> Option<&'a [u8]> {
        self.data.get(self.place(tag)?)
    }

    fn shorts(&self, tag: u16) -> Option<Vec<u16>> {
        Some(self.as_shorts(self.bytes(tag)?))
    }

    fn as_shorts(&self, bytes: &[u8]) -> Vec<u16> {
        bytes
            .chunks_exact(2)
            .filter_map(|pair| self.short(pair))
            .collect()
    }

    fn rationals(&self, tag: u16) -> Option<Vec<f32>> {
        let values = self.bytes(tag)?.chunks_exact(8).filter_map(|pair| {
            let part = |bytes| Some(self.long(bytes)? as i32 as f32);
            Some(part(pair)? / part(&pair[4..])?)
        });
        Some(values.collect())
    }

    fn directory(&self, tag: u16) -> Option<Directory<'a>> {
        let place = self.place(tag)?;
        let start = if place.len() == 4 {
            self.offset(self.data.get(place)?)?
        } else {
            place.start
        };
        Some(Self {
            origin: self.origin,
            ..Self::at(self.data, start)?
        })
    }

    fn offset(&self, bytes: &[u8]) -> Option<usize> {
        (self.long(bytes)? as usize).checked_sub(self.origin)
    }

    fn short(&self, bytes: &[u8]) -> Option<u16> {
        let bytes = *bytes.first_chunk()?;
        Some(if self.little_endian {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        })
    }

    fn long(&self, bytes: &[u8]) -> Option<u32> {
        let bytes = *bytes.first_chunk()?;
        Some(if self.little_endian {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        })
    }
}

fn read_tiff_head(file: &mut File) -> Option<Exif> {
    let mut head = Vec::new();
    file.take(4).read_to_end(&mut head).ok()?;
    if !matches!(head[..], [b'I', b'I', 42, 0] | [b'M', b'M', 0, 42]) {
        return None;
    }
    file.take(TIFF_HEAD_BYTES).read_to_end(&mut head).ok()?;
    Reader::new().read_raw(head).ok()
}

fn read_raw_container_contents(file: &mut File) -> Option<ContainerContents> {
    file.rewind().ok()?;
    let signature = read_at(file, 0, 12).ok()?;
    let is = |magic: &[u8]| signature.starts_with(magic);
    if is(b"FUJIFILM") {
        let exif = raf_exif(file).ok()?;
        Some(ContainerContents {
            focus: FocusPoint::of_maker_note(&exif),
            fields: exif.fields().cloned().collect(),
        })
    } else if is(b"IIU\0") {
        let exif = rw2_exif(file).ok()?;
        Some(ContainerContents {
            focus: FocusPoint::of_maker_note(&exif),
            fields: exif.fields().cloned().collect(),
        })
    } else if is(b"IIRO") || is(b"IIRS") || is(b"MMOR") {
        let exif = orf_exif(file).ok()?;
        Some(ContainerContents {
            focus: FocusPoint::of_maker_note(&exif),
            fields: exif.fields().cloned().collect(),
        })
    } else if signature.ends_with(b"ftypcrx ") {
        cr3_contents(file)
    } else {
        None
    }
}

fn raf_exif(file: &mut File) -> anyhow::Result<Exif> {
    let mut offset = [0; 4];
    file.seek(SeekFrom::Start(RAF_JPEG_OFFSET))?;
    file.read_exact(&mut offset)?;
    jpeg_exif(file, u32::from_be_bytes(offset))
}

fn rw2_exif(file: &mut File) -> anyhow::Result<Exif> {
    let head = read_at(file, 0, TIFF_HEAD_BYTES)?;
    let long = |bytes: &[u8]| bytes.try_into().ok().map(u32::from_le_bytes);
    let offset = (|| {
        let dir = head.get(long(head.get(4..8)?)? as usize..)?;
        let count = u16::from_le_bytes(dir.get(..2)?.try_into().ok()?);
        let entry = dir[2..]
            .chunks_exact(12)
            .take(usize::from(count))
            .find(|e| e[..2] == RW2_JPG_FROM_RAW.to_le_bytes())?;
        long(&entry[8..])
    })()
    .ok_or_else(|| anyhow::anyhow!("RW2 embeds no JPEG"))?;
    jpeg_exif(file, offset)
}

fn orf_exif(file: &mut File) -> anyhow::Result<Exif> {
    let orf_as_tiff = |f: &mut File, len: u64| -> anyhow::Result<Vec<u8>> {
        let mut bytes = read_at(f, 0, len)?;
        let magic = if bytes.starts_with(b"II") {
            42u16.to_le_bytes()
        } else {
            42u16.to_be_bytes()
        };
        bytes
            .get_mut(2..4)
            .ok_or_else(|| anyhow::anyhow!("ORF truncated"))?
            .copy_from_slice(&magic);
        Ok(bytes)
    };
    let head = orf_as_tiff(file, TIFF_HEAD_BYTES)?;
    match Reader::new().read_raw(head) {
        Ok(exif) => Ok(exif),
        Err(_) => parse_tiff(orf_as_tiff(file, MAX_EXIF_SCAN_BYTES)?),
    }
}

fn cr3_contents(file: &mut File) -> Option<ContainerContents> {
    let head = read_at(file, 0, TIFF_HEAD_BYTES).ok()?;
    let metadata = boxes(&head)
        .find(|(kind, _)| kind == b"moov")
        .and_then(|(_, moov)| {
            boxes(moov)
                .filter(|(kind, _)| kind == b"uuid")
                .find_map(|(_, body)| body.strip_prefix(&CR3_METADATA_UUID))
        })?;
    let mut fields = Vec::new();
    for (kind, body) in boxes(metadata) {
        let context = match &kind {
            b"CMT1" => ExifContext::Tiff,
            b"CMT2" => ExifContext::Exif,
            b"CMT4" => ExifContext::Gps,
            _ => continue,
        };
        let Ok(exif) = parse_tiff(body.to_vec()) else {
            continue;
        };
        fields.extend(
            exif.fields()
                .filter(|f| f.ifd_num == In::PRIMARY && f.tag.context() == ExifContext::Tiff)
                .map(|f| {
                    let mut value = f.value.clone();
                    if let (ExifContext::Gps, 0x0002 | 0x0004 | 0x0007, Value::Rational(parts)) =
                        (context, f.tag.number(), &mut value)
                    {
                        if parts.len() == 2 {
                            parts.push(Rational { num: 0, denom: 1 });
                        }
                    }
                    Field {
                        tag: Tag(context, f.tag.number()),
                        ifd_num: In::PRIMARY,
                        value,
                    }
                }),
        );
    }
    let model = fields
        .iter()
        .find(|f| f.tag == Tag::Model)
        .and_then(ascii)
        .unwrap_or_default();
    let focus = boxes(metadata)
        .find(|(kind, _)| kind == b"CMT3")
        .and_then(|(_, note)| FocusPoint::of_cr3_note(note, &model));
    Some(ContainerContents { fields, focus })
}

fn boxes(mut container: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let size = u32::from_be_bytes(container.get(..4)?.try_into().ok()?) as usize;
        let kind = container.get(4..8)?.try_into().ok()?;
        let content = container.get(8..size)?;
        container = &container[size..];
        Some((kind, content))
    })
}

fn jpeg_exif(file: &mut File, offset: u32) -> anyhow::Result<Exif> {
    let head = read_at(file, u64::from(offset), JPEG_HEAD_BYTES)?;
    let payload = exif::get_exif_attr_from_jpeg(&mut head.as_slice())?;
    parse_tiff(payload)
}

fn parse_tiff(tiff: Vec<u8>) -> anyhow::Result<Exif> {
    let mut reader = Reader::new();
    reader.continue_on_error(true);
    reader
        .read_raw(tiff)
        .or_else(|e| e.distill_partial_result(|_| {}))
        .map_err(|e| anyhow::anyhow!("{e}"))
}

fn read_at(file: &mut File, offset: u64, length: u64) -> anyhow::Result<Vec<u8>> {
    file.seek(SeekFrom::Start(offset))?;
    let mut bytes = Vec::new();
    file.take(length).read_to_end(&mut bytes)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orientation_rotates_focus_point_upright() {
        let pt = FocusPoint {
            center: [0.25, 0.20],
            size: [0.10, 0.05],
            frame: Frame::Photo(None),
            orientation: Orientation::Rotate90,
        };
        let area = pt.upright([4000, 6000]).unwrap();
        assert!((area.center[0] - 0.80).abs() < 1e-4);
        assert!((area.center[1] - 0.25).abs() < 1e-4);
        assert!((area.size[0] - 0.05).abs() < 1e-4);
        assert!((area.size[1] - 0.10).abs() < 1e-4);
    }

    #[test]
    fn sony_point_decodes_focus_location_and_frame_size() {
        // Little-endian IFD with 2 entries at offset 0: FocusLocation (0x2027) and FocusFrameSize (0x2037)
        let mut buf = vec![0u8; 64];
        buf[0..2].copy_from_slice(&2u16.to_le_bytes());
        // Entry 0: tag 0x2027, type SHORT(3), count 4, offset 32
        buf[2..4].copy_from_slice(&0x2027u16.to_le_bytes());
        buf[4..6].copy_from_slice(&3u16.to_le_bytes());
        buf[6..10].copy_from_slice(&4u32.to_le_bytes());
        buf[10..14].copy_from_slice(&32u32.to_le_bytes());
        // Entry 1: tag 0x2037, type SHORT(3), count 3, offset 40
        buf[14..16].copy_from_slice(&0x2037u16.to_le_bytes());
        buf[16..18].copy_from_slice(&3u16.to_le_bytes());
        buf[18..22].copy_from_slice(&3u32.to_le_bytes());
        buf[22..26].copy_from_slice(&40u32.to_le_bytes());
        // Data: width=6000, height=4000, x=1500, y=1000
        for (i, v) in [6000u16, 4000, 1500, 1000].iter().enumerate() {
            buf[32 + i * 2..34 + i * 2].copy_from_slice(&v.to_le_bytes());
        }
        // Frame size: w=300, h=200, enabled=1
        for (i, v) in [300u16, 200, 1].iter().enumerate() {
            buf[40 + i * 2..42 + i * 2].copy_from_slice(&v.to_le_bytes());
        }
        let dir = Directory::at(&buf, 0).unwrap();
        let fp = sony_point(&dir).unwrap();
        let area = fp.upright([6000, 4000]).unwrap();
        assert!((area.center[0] - 0.25).abs() < 1e-4);
        assert!((area.center[1] - 0.25).abs() < 1e-4);
        assert!((area.size[0] - 0.05).abs() < 1e-4);
        assert!((area.size[1] - 0.06).abs() < 1e-4);
    }
}
