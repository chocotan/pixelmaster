//! Byte-only variants retain the native packed integer math without HDR/F16 IO.
pub fn byte_shader_sources() -> [String; 2] {
    byte_shader_sources_from_components(
        include_str!("../../../shaders/s3_moisture_pyramid.wgsl"),
        include_str!("../../../shaders/s3_moisture_up.wgsl"),
    )
}
pub fn byte_shader_sources_from_components(pyramid: &str, up: &str) -> [String; 2] {
    use crate::passes::shader_source::slot;

    const ORIGINAL: &str = "var original:texture_2d<u32>;";
    let build = slot(pyramid, "input-texture")
        .expect("S3 pyramid input")
        .bind(ORIGINAL);
    let build = slot(&build, "input-byte")
        .expect("S3 pyramid pixel")
        .bind("let c=vec3i(textureLoad(original,original_xy(q),0).rgb);");
    let finish = slot(up, "input-texture")
        .expect("S3 finish input")
        .bind(ORIGINAL);
    let finish = slot(&finish, "output-texture")
        .expect("S3 finish output")
        .bind("var linear_out:texture_storage_2d<rgba8uint,write>;");
    let finish = slot(&finish, "original-byte")
        .expect("S3 finish input pixel")
        .bind("let original_byte=vec3i(source.rgb);");
    // Alpha is the ordered S3 write marker. Preserve earlier edits when
    // this pass rounds back to the input bytes.
    let finish = slot(&finish, "output-value").expect("S3 finish output pixel").bind(
        "textureStore(linear_out,image_xy(xy),vec4u(vec3u(mixed),select(source.a,255u,any(mixed!=original_byte))));",
    );
    [build, finish]
}
