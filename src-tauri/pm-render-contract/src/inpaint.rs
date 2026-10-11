use crate::{
    ElementType, MappingDescriptor, MappingRole, ProtocolError, ProtocolResult, MAX_INPAINT_ATLAS,
    MAX_SOURCE_DIMENSION, MAX_SOURCE_PIXELS,
};

pub const INPAINT_BUNDLE_MAGIC: [u8; 8] = *b"PMIPU6\0\0";
pub const INPAINT_BUNDLE_VERSION: u32 = 2;
pub const MAX_INPAINT_PATCHES: usize = 16;
pub const MAX_INPAINT_PATCH_EDGE: u32 = 1_024;
pub const INPAINT_PATCH_WORDS: usize = 8;
const INPAINT_BUNDLE_PREFIX_BYTES: usize = 40;
pub const INPAINT_BUNDLE_HEADER_BYTES: usize =
    INPAINT_BUNDLE_PREFIX_BYTES + MAX_INPAINT_PATCHES * INPAINT_PATCH_WORDS * 4;
const MINIMUM_ATLAS_WIDTH: u32 = 256;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InpaintPatchDescriptor {
    pub source_rect: [u32; 4],
    pub atlas_rect: [u32; 4],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InpaintBundleHeader {
    pub manual_flags:u16,
    pub source_width: u32,
    pub source_height: u32,
    pub source_revision: u64,
    pub patches: Vec<InpaintPatchDescriptor>,
}

#[derive(Clone, Copy, Debug)]
pub struct InpaintBundlePatch<'a> {
    pub source_rect: [u32; 4],
    pub rgba: &'a [u8],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BuiltInpaintBundle {
    pub width: u32,
    pub height: u32,
    pub bytes: Vec<u8>,
    pub header: InpaintBundleHeader,
}

impl BuiltInpaintBundle {
    pub fn mapping_descriptor(
        &self,
        source_id: u64,
        revision: u64,
    ) -> ProtocolResult<MappingDescriptor> {
        MappingDescriptor::tight(
            MappingRole::Sidecar,
            ElementType::U8,
            self.width,
            self.height,
            4,
            source_id,
            revision,
        )
    }
}

pub fn build_inpaint_bundle(
    source_width: u32,
    source_height: u32,
    source_revision: u64,
    patches: &[InpaintBundlePatch<'_>],
) -> ProtocolResult<BuiltInpaintBundle> {
    validate_source_extent(source_width, source_height)?;
    if source_revision == 0 {
        return invalid("inpaint bundle source revision must be nonzero");
    }
    if patches.len() > MAX_INPAINT_PATCHES {
        return invalid("inpaint bundle exceeds the patch-count limit");
    }

    let mut placements = Vec::with_capacity(patches.len());
    let (mut cursor_x, mut cursor_y, mut row_height) = (0u32, 0u32, 0u32);
    let (mut used_width, mut used_height) = (MINIMUM_ATLAS_WIDTH, 0u32);
    for patch in patches {
        let [source_x, source_y, width, height] = patch.source_rect;
        validate_patch_rect(
            source_width,
            source_height,
            source_x,
            source_y,
            width,
            height,
        )?;
        let expected = usize::try_from(u64::from(width) * u64::from(height) * 4)
            .map_err(|_| ProtocolError::InvalidMapping("inpaint patch length overflow".into()))?;
        if patch.rgba.len() != expected {
            return invalid("inpaint patch RGBA8 length is not exact");
        }
        if cursor_x + width > MAX_INPAINT_ATLAS {
            cursor_x = 0;
            cursor_y = cursor_y.checked_add(row_height).ok_or_else(|| {
                ProtocolError::InvalidMapping("inpaint atlas height overflow".into())
            })?;
            row_height = 0;
        }
        if cursor_y + height > MAX_INPAINT_ATLAS {
            return invalid("inpaint patches exceed the atlas height");
        }
        placements.push([cursor_x, cursor_y, width, height]);
        cursor_x += width;
        row_height = row_height.max(height);
        used_width = used_width.max(cursor_x);
        used_height = used_height.max(cursor_y + height);
    }

    let width = used_width.next_power_of_two().min(MAX_INPAINT_ATLAS);
    let row_bytes = usize::try_from(width * 4)
        .map_err(|_| ProtocolError::InvalidMapping("inpaint atlas row overflow".into()))?;
    let header_rows = u32::try_from(INPAINT_BUNDLE_HEADER_BYTES.div_ceil(row_bytes))
        .map_err(|_| ProtocolError::InvalidMapping("inpaint header rows overflow".into()))?;
    let required_height = header_rows
        .checked_add(used_height)
        .ok_or_else(|| ProtocolError::InvalidMapping("inpaint atlas height overflow".into()))?
        .max(1);
    if required_height > MAX_INPAINT_ATLAS {
        return invalid("inpaint header and patches exceed the atlas height");
    }
    let height = required_height.next_power_of_two().min(MAX_INPAINT_ATLAS);
    let byte_len = usize::try_from(u64::from(width) * u64::from(height) * 4)
        .map_err(|_| ProtocolError::InvalidMapping("inpaint bundle length overflow".into()))?;
    let mut bytes = vec![0u8; byte_len];
    bytes[..8].copy_from_slice(&INPAINT_BUNDLE_MAGIC);
    write_word(&mut bytes, 8, INPAINT_BUNDLE_VERSION);
    write_word(
        &mut bytes,
        12,
        u32::try_from(INPAINT_BUNDLE_HEADER_BYTES).unwrap(),
    );
    write_word(&mut bytes, 16, source_width);
    write_word(&mut bytes, 20, source_height);
    write_word(&mut bytes, 24, u32::try_from(patches.len()).unwrap());
    write_word(&mut bytes, 28, 0);
    write_u64(&mut bytes, 32, source_revision);

    let mut descriptors = Vec::with_capacity(patches.len());
    for (index, (patch, placement)) in patches.iter().zip(placements).enumerate() {
        let atlas_rect = [
            placement[0],
            placement[1] + header_rows,
            placement[2],
            placement[3],
        ];
        let descriptor = InpaintPatchDescriptor {
            source_rect: patch.source_rect,
            atlas_rect,
        };
        let descriptor_offset = INPAINT_BUNDLE_PREFIX_BYTES + index * INPAINT_PATCH_WORDS * 4;
        for (word, value) in descriptor
            .source_rect
            .into_iter()
            .chain(descriptor.atlas_rect)
            .enumerate()
        {
            write_word(&mut bytes, descriptor_offset + word * 4, value);
        }
        for row in 0..usize::try_from(patch.source_rect[3]).unwrap() {
            let patch_width = usize::try_from(patch.source_rect[2]).unwrap();
            let source_start = row * patch_width * 4;
            let target_start = (usize::try_from(atlas_rect[1]).unwrap() + row) * row_bytes
                + usize::try_from(atlas_rect[0]).unwrap() * 4;
            bytes[target_start..target_start + patch_width * 4]
                .copy_from_slice(&patch.rgba[source_start..source_start + patch_width * 4]);
        }
        descriptors.push(descriptor);
    }

    let descriptor = MappingDescriptor::tight(
        MappingRole::Sidecar,
        ElementType::U8,
        width,
        height,
        4,
        1,
        1,
    )?;
    let header = validate_inpaint_bundle(descriptor, &bytes)?;
    Ok(BuiltInpaintBundle {
        width,
        height,
        bytes,
        header,
    })
}

/// Each bit marks a cumulative manual repair; unmarked patches retain the AI
/// retouch amount. Layout and the existing 16-patch capacity stay unchanged.
pub fn build_inpaint_bundle_with_flags(source_width:u32,source_height:u32,source_revision:u64,
    patches:&[InpaintBundlePatch<'_>],manual_flags:u16)->ProtocolResult<BuiltInpaintBundle>{
    let mut built=build_inpaint_bundle(source_width,source_height,source_revision,patches)?;
    write_word(&mut built.bytes,28,u32::from(manual_flags));
    let descriptor=MappingDescriptor::tight(MappingRole::Sidecar,ElementType::U8,built.width,built.height,4,1,1)?;
    built.header=validate_inpaint_bundle(descriptor,&built.bytes)?;
    Ok(built)
}

pub fn validate_inpaint_bundle(
    descriptor: MappingDescriptor,
    bytes: &[u8],
) -> ProtocolResult<InpaintBundleHeader> {
    descriptor.validate()?;
    if descriptor.role != MappingRole::Sidecar
        || descriptor.element_type != ElementType::U8
        || descriptor.channels != 4
        || descriptor.row_stride_bytes != u64::from(descriptor.width) * 4
        || descriptor.width > MAX_INPAINT_ATLAS
        || descriptor.height > MAX_INPAINT_ATLAS
        || descriptor.width < MINIMUM_ATLAS_WIDTH
    {
        return invalid("inpaint bundle descriptor is not tight bounded RGBA8");
    }
    if bytes.len() != descriptor.byte_len_usize()? || bytes.len() < INPAINT_BUNDLE_HEADER_BYTES {
        return invalid("inpaint bundle byte length cannot contain its exact header");
    }
    if bytes[..8] != INPAINT_BUNDLE_MAGIC {
        return invalid("inpaint bundle magic is invalid");
    }
    if read_word(bytes, 8)? != INPAINT_BUNDLE_VERSION {
        return invalid("inpaint bundle version is unsupported");
    }
    if usize::try_from(read_word(bytes, 12)?).ok() != Some(INPAINT_BUNDLE_HEADER_BYTES) {
        return invalid("inpaint bundle header length is invalid");
    }
    let source_width = read_word(bytes, 16)?;
    let source_height = read_word(bytes, 20)?;
    validate_source_extent(source_width, source_height)?;
    let patch_count = usize::try_from(read_word(bytes, 24)?)
        .map_err(|_| ProtocolError::InvalidMapping("inpaint patch count overflow".into()))?;
    let source_revision = read_u64(bytes, 32)?;
    let manual_flags=read_word(bytes,28)?;
    if patch_count > MAX_INPAINT_PATCHES || manual_flags>0xffff || manual_flags.checked_shr(patch_count as u32).unwrap_or(0)!=0 || source_revision == 0 {
        return invalid("inpaint patch count, revision, or reserved header word is invalid");
    }
    let row_bytes = usize::try_from(descriptor.row_stride_bytes)
        .map_err(|_| ProtocolError::InvalidMapping("inpaint row stride overflow".into()))?;
    let header_rows = u32::try_from(INPAINT_BUNDLE_HEADER_BYTES.div_ceil(row_bytes))
        .map_err(|_| ProtocolError::InvalidMapping("inpaint header rows overflow".into()))?;
    let mut patches = Vec::with_capacity(patch_count);
    for index in 0..MAX_INPAINT_PATCHES {
        let descriptor_offset = INPAINT_BUNDLE_PREFIX_BYTES + index * INPAINT_PATCH_WORDS * 4;
        let mut words = [0u32; INPAINT_PATCH_WORDS];
        for (word, value) in words.iter_mut().enumerate() {
            *value = read_word(bytes, descriptor_offset + word * 4)?;
        }
        if index >= patch_count {
            if words != [0; INPAINT_PATCH_WORDS] {
                return invalid("unused inpaint patch descriptors must be zero");
            }
            continue;
        }
        let source_rect = [words[0], words[1], words[2], words[3]];
        let atlas_rect = [words[4], words[5], words[6], words[7]];
        validate_patch_rect(
            source_width,
            source_height,
            source_rect[0],
            source_rect[1],
            source_rect[2],
            source_rect[3],
        )?;
        if atlas_rect[2] != source_rect[2]
            || atlas_rect[3] != source_rect[3]
            || atlas_rect[1] < header_rows
            || atlas_rect[0] > descriptor.width
            || atlas_rect[1] > descriptor.height
            || atlas_rect[2] > descriptor.width - atlas_rect[0]
            || atlas_rect[3] > descriptor.height - atlas_rect[1]
        {
            return invalid("inpaint atlas rectangle is invalid or overlaps the header");
        }
        if patches.iter().any(|existing: &InpaintPatchDescriptor| {
            rectangles_overlap(existing.atlas_rect, atlas_rect)
        }) {
            return invalid("inpaint atlas rectangles overlap");
        }
        patches.push(InpaintPatchDescriptor {
            source_rect,
            atlas_rect,
        });
    }
    Ok(InpaintBundleHeader {
        manual_flags:manual_flags as u16,
        source_width,
        source_height,
        source_revision,
        patches,
    })
}

fn validate_source_extent(width: u32, height: u32) -> ProtocolResult<()> {
    if width == 0
        || height == 0
        || width > MAX_SOURCE_DIMENSION
        || height > MAX_SOURCE_DIMENSION
        || u64::from(width) * u64::from(height) > MAX_SOURCE_PIXELS
    {
        return invalid("inpaint bundle source extent is outside the source envelope");
    }
    Ok(())
}

fn validate_patch_rect(
    source_width: u32,
    source_height: u32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> ProtocolResult<()> {
    if width == 0
        || height == 0
        || width > MAX_INPAINT_PATCH_EDGE
        || height > MAX_INPAINT_PATCH_EDGE
        || x > source_width
        || y > source_height
        || width > source_width - x
        || height > source_height - y
    {
        return invalid("inpaint source rectangle is invalid");
    }
    Ok(())
}

fn rectangles_overlap(left: [u32; 4], right: [u32; 4]) -> bool {
    left[0] < right[0] + right[2]
        && right[0] < left[0] + left[2]
        && left[1] < right[1] + right[3]
        && right[1] < left[1] + left[3]
}

fn read_word(bytes: &[u8], offset: usize) -> ProtocolResult<u32> {
    let word = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| ProtocolError::InvalidMapping("inpaint header is truncated".into()))?;
    Ok(u32::from_le_bytes(word.try_into().unwrap()))
}

fn read_u64(bytes: &[u8], offset: usize) -> ProtocolResult<u64> {
    let value = bytes
        .get(offset..offset + 8)
        .ok_or_else(|| ProtocolError::InvalidMapping("inpaint header is truncated".into()))?;
    Ok(u64::from_le_bytes(value.try_into().unwrap()))
}

fn write_word(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn write_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn invalid<T>(detail: &str) -> ProtocolResult<T> {
    Err(ProtocolError::InvalidMapping(detail.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_round_trip_preserves_order_and_exact_rectangles() {
        let first = vec![10u8; 4 * 3 * 4];
        let second = vec![20u8; 2 * 2 * 4];
        let built = build_inpaint_bundle(
            100,
            80,
            12,
            &[
                InpaintBundlePatch {
                    source_rect: [4, 5, 4, 3],
                    rgba: &first,
                },
                InpaintBundlePatch {
                    source_rect: [6, 6, 2, 2],
                    rgba: &second,
                },
            ],
        )
        .unwrap();
        let descriptor = built.mapping_descriptor(9, 3).unwrap();
        assert_eq!(
            validate_inpaint_bundle(descriptor, &built.bytes).unwrap(),
            built.header
        );
        assert_eq!(built.header.source_revision, 12);
        assert_eq!(built.header.patches[0].source_rect, [4, 5, 4, 3]);
        assert_eq!(built.header.patches[1].source_rect, [6, 6, 2, 2]);
    }

    #[test]
    fn empty_bundle_is_canonical_and_invalid_metadata_fails_closed() {
        let mut built = build_inpaint_bundle(64, 32, 6, &[]).unwrap();
        assert!(built.header.patches.is_empty());
        let descriptor = built.mapping_descriptor(7, 1).unwrap();
        built.bytes[28] = 1;
        assert!(validate_inpaint_bundle(descriptor, &built.bytes).is_err());
        assert!(build_inpaint_bundle(64, 32, 0, &[]).is_err());
    }

    #[test]
    fn maximum_source_coordinate_and_revision_are_exact() {
        let rgba = [1, 2, 3, 255];
        let built = build_inpaint_bundle(
            MAX_SOURCE_DIMENSION,
            1,
            u64::MAX,
            &[InpaintBundlePatch {
                source_rect: [MAX_SOURCE_DIMENSION - 1, 0, 1, 1],
                rgba: &rgba,
            }],
        )
        .unwrap();
        let descriptor = built.mapping_descriptor(7, 2).unwrap();
        let header = validate_inpaint_bundle(descriptor, &built.bytes).unwrap();
        assert_eq!(header.source_revision, u64::MAX);
        assert_eq!(
            header.patches[0].source_rect,
            [MAX_SOURCE_DIMENSION - 1, 0, 1, 1]
        );
    }

    #[test]
    fn manual_flags_follow_patch_order_and_bounded_bundle_contracts() {
        let rgba = [1, 2, 3, 255];
        let patch = InpaintBundlePatch {
            source_rect: [2, 3, 1, 1],
            rgba: &rgba,
        };
        let built = build_inpaint_bundle_with_flags(64, 48, 9, &[patch, patch], 0b10).unwrap();
        let descriptor = built.mapping_descriptor(7, 4).unwrap();
        let header = validate_inpaint_bundle(descriptor, &built.bytes).unwrap();
        assert_eq!(header.manual_flags, 0b10);
        assert!(build_inpaint_bundle_with_flags(64, 48, 9, &[patch, patch], 0b100).is_err(),
            "a manual flag cannot name a nonexistent patch");
        assert!(build_inpaint_bundle(64, 48, 9, &[InpaintBundlePatch {
            source_rect: [64, 47, 1, 1],
            rgba: &rgba,
        }]).is_err(), "source patch bounds are checked before publication");

        let too_many = vec![patch; MAX_INPAINT_PATCHES + 1];
        assert!(build_inpaint_bundle(64, 48, 9, &too_many).is_err(),
            "the repair cache enforces its fixed patch capacity");
    }
}
