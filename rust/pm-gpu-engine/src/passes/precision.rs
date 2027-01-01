//! Explicit fp16 rounding at storage boundaries, independent of driver conversion.

/// Specialize named storage outputs only. A single shader can expose other
/// storage textures (coordinates, reduction tables, coverage) at fixed precision.
pub(crate) fn storage_format(
    source: &str,
    outputs: &[&str],
    format: wgpu::TextureFormat,
) -> String {
    let format = match format {
        wgpu::TextureFormat::Rgba16Float => "rgba16float",
        wgpu::TextureFormat::Rgba32Float => "rgba32float",
        wgpu::TextureFormat::R32Float => "r32float",
        _ => panic!("unsupported WGSL output format {format:?}"),
    };
    let mut out = String::with_capacity(source.len());
    let mut cursor = 0;
    let mut pending = outputs.to_vec();
    for (index, _) in source.match_indices("texture_storage_2d") {
        let before = source[..index].trim_end();
        let Some(name) = before
            .strip_suffix(':')
            .and_then(|v| v.split_whitespace().last())
        else {
            continue;
        };
        let Some(slot) = pending.iter().position(|&id| id == name) else {
            continue;
        };
        pending.swap_remove(slot);
        let declaration = &source[index..];
        let start = index + declaration.find('<').expect("WGSL storage format missing") + 1;
        let end = start
            + source[start..]
                .find(',')
                .expect("WGSL storage access missing");
        out.push_str(&source[cursor..start]);
        out.push_str(format);
        cursor = end;
    }
    assert!(
        pending.is_empty(),
        "WGSL storage outputs missing: {pending:?}"
    );
    out.push_str(&source[cursor..]);
    out
}

/// Select the nearest even binary16 value before the driver converts a storage write.
pub fn nearest_even_fp16(source: &str, output: &str) -> String {
    const ROUND_F16: &str = include_str!("../shaders/round_f16.wgsl");
    // Preserve unrelated stores and arguments, including nested calls.
    let mut rounded = String::with_capacity(source.len() + ROUND_F16.len() + 160);
    let mut cursor = 0;
    for (start, _) in source.match_indices("textureStore") {
        let Some(args) = source[start + "textureStore".len()..]
            .trim_start()
            .strip_prefix('(')
        else {
            continue;
        };
        let Some((name, tail)) = args.split_once(',') else {
            continue;
        };
        if name.trim() == output {
            rounded.push_str(&source[cursor..start]);
            rounded.push_str("store_fp16_rne(");
            cursor = source.len() - tail.len();
        }
    }
    assert!(cursor > 0, "fp16 output store must be present");
    rounded.push_str(&source[cursor..]);
    rounded.push('\n');
    rounded.push_str(ROUND_F16);
    rounded.push_str("fn store_fp16_rne(position: vec2i, value: vec4f) {\n    textureStore(");
    rounded.push_str(output);
    rounded.push_str(", position, round_rgba_f16(value));\n}\n");
    rounded
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn composed_linear_stages_validate() {
        for (source, output) in [
            (include_str!("../shaders/s1_geometry.wgsl"), "output"),
            (
                include_str!("../shaders/s5_tone_local.wgsl"),
                "output_image",
            ),
            (include_str!("../shaders/s2_denoise_dehaze.wgsl"), "output"),
            (include_str!("../shaders/s4_skin_tone.wgsl"), "output"),
        ] {
            let source = nearest_even_fp16(source, output);
            let module = naga::front::wgsl::parse_str(&source).unwrap();
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap();
        }
    }

    #[test]
    fn rounds_only_the_selected_output_and_preserves_auxiliary_stores() {
        let result = nearest_even_fp16(
            "textureStore(output, xy, a); textureStore(fields, xy, b); textureStore(output, xy, c);",
            "output",
        );
        assert!(result.contains("store_fp16_rne( xy, a)"));
        assert!(result.contains("store_fp16_rne( xy, c)"));
        assert!(result.contains("textureStore(fields, xy, b)"));
        assert_eq!(result.matches("textureStore(output,").count(), 1);
    }
}
