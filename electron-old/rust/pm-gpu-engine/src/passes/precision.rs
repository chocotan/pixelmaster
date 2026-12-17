//! Explicit fp16 rounding at storage boundaries, independent of driver conversion.

/// Vulkan storage image writes may truncate f32 to f16. Packing first selects
/// nearest-even and makes the subsequent image conversion exact, with no VRAM cost.
pub fn nearest_even_fp16(source: &str, output: &str) -> String {
    let store = format!("textureStore({output},");
    assert!(source.contains(&store), "fp16 output store must be present");
    let rounded = source.replace(&store, "store_fp16_rne(");
    format!(
        "{rounded}\nfn store_fp16_rne(position: vec2<i32>, value: vec4<f32>) {{\n\
         let rounded = vec4<f32>(unpack2x16float(pack2x16float(value.xy)),\n\
         unpack2x16float(pack2x16float(value.zw)));\n\
         textureStore({output}, position, rounded);\n}}\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn composed_linear_stages_validate() {
        for (source, output) in [
            (include_str!("../shaders/s1_geometry.wgsl"), "output"),
            (include_str!("../shaders/s5_tone_local.wgsl"), "output_image"),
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
