// Tile layout is (global origin, extent). The caller owns canvas clipping
// and the input halo, so local coordinates must never be clamped here.
fn tile_global(id: vec3u, tile: vec4u) -> vec3u {
    return vec3u(id.xy + tile.xy, id.z);
}

fn tile_local(pixel: vec2i, tile: vec4u) -> vec2i {
    return pixel - vec2i(tile.xy);
}

fn tile_index(pixel: vec2u, tile: vec4u) -> u32 {
    let q = pixel - tile.xy;
    return q.y * tile.z + q.x;
}

// Each output pixel owns four consecutive bilinear taps in the gathered row.
fn tile_bilinear_tap(pixel: vec2i, tile: vec4u, tap: u32) -> vec2i {
    let q = tile_local(pixel, tile);
    return vec2i(q.x * 4 + i32(tap), q.y);
}
