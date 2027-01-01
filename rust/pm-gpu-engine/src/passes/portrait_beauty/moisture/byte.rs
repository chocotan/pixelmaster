//! Byte-only variants retain the native packed integer math without HDR/F16 IO.
pub fn byte_shader_sources() -> [String; 2] {
    byte_shader_sources_from_components(
        include_str!("../../../shaders/s3_moisture_pyramid.wgsl"),
        include_str!("../../../shaders/s3_moisture_up.wgsl"),
    )
}
pub fn byte_shader_sources_from_components(pyramid: &str, up: &str) -> [String; 2] {
    let build=pyramid
        .replace("var original:texture_2d<f32>","var original:texture_2d<u32>")
        .replace("let c=vec3i(round(clamp(encode(textureLoad(original,vec2i(q),0).rgb),vec3f(0.),vec3f(1.))*255.));","let c=vec3i(textureLoad(original,vec2i(q),0).rgb);");
    let finish=up
        .replace("var original:texture_2d<f32>","var original:texture_2d<u32>")
        .replace("texture_storage_2d<rgba16float,write>","texture_storage_2d<rgba8uint,write>")
        .replace("let original_byte=vec3i(round(clamp(encode(source.rgb),vec3f(0.),vec3f(1.))*255.));","let original_byte=vec3i(source.rgb);")
        // Alpha is the ordered S3 write marker. Preserve earlier edits when
        // this pass rounds back to the input bytes.
        .replace("textureStore(linear_out,xy,vec4f(decode(vec3f(mixed)*(1./255.))+max(source.rgb-1.,vec3f(0.)),source.a));","textureStore(linear_out,xy,vec4u(vec3u(mixed),select(source.a,255u,any(mixed!=original_byte))));");
    [build, finish]
}
