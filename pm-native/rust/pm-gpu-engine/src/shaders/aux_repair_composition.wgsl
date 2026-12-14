// tone_color.cpp::u6_sampled, graph/composition.h::sample_inpaint_patch.
// Raw encoded bytes are interpolated BEFORE sRGB decoding, unlike tool sampling.
struct Params { source_atlas:vec4<u32>, flags:vec4<u32>, controls:vec4<f32> }
struct Rect { source_rect:vec4<u32>, atlas_rect:vec4<u32> }
@group(0) @binding(0) var scene:texture_2d<f32>;
@group(0) @binding(1) var geometry:texture_2d<f32>;
@group(0) @binding(2) var<storage,read> atlas:array<u32>;
@group(0) @binding(3) var<storage,read> rects:array<Rect>;
@group(0) @binding(4) var output:texture_storage_2d<rgba32float,write>;
@group(0) @binding(5) var coverage:texture_storage_2d<r32float,write>;
@group(0) @binding(6) var<uniform> p:Params;
fn texel(pos:vec2<u32>)->vec4<f32> {
    let packed=atlas[pos.y*p.source_atlas.z+pos.x];
    return vec4<f32>(f32(packed&255u),f32((packed>>8u)&255u),f32((packed>>16u)&255u),f32(packed>>24u))/255.0;
}
@compute @workgroup_size(8,8)
fn compose(@builtin(global_invocation_id) id:vec3<u32>) {
    if any(id.xy>=textureDimensions(output)) {return;}
    let pixel=vec2<i32>(id.xy);let base=textureLoad(scene,pixel,0);
    let center=textureLoad(geometry,pixel,0).xy*vec2<f32>(p.source_atlas.xy);
    let source_index=center-0.5;
    let lookup=vec2<u32>(clamp(floor(center),vec2<f32>(0.0),vec2<f32>(p.source_atlas.xy)-1.0));
    var chosen=-1;
    if all(center>=vec2<f32>(0.0)) && all(center<vec2<f32>(p.source_atlas.xy)) {
        for(var i=0u;i<p.source_atlas.w;i++) {
            let rect=rects[i].source_rect;
            if all(lookup>=rect.xy) && all(lookup<rect.xy+rect.zw) {chosen=i32(i);}
        }
    }
    var result=base;var amount=0.0;
    if chosen>=0 {
        let rect=rects[u32(chosen)];
        if all(center>=vec2<f32>(rect.source_rect.xy)) && all(center<vec2<f32>(rect.source_rect.xy+rect.source_rect.zw)) {
            let at=clamp(vec2<f32>(rect.atlas_rect.xy)+source_index-vec2<f32>(rect.source_rect.xy),
                vec2<f32>(rect.atlas_rect.xy),vec2<f32>(rect.atlas_rect.xy+rect.source_rect.zw-1u));
            let low=vec2<u32>(floor(at));let high=min(low+1u,rect.atlas_rect.xy+rect.source_rect.zw-1u);let f=at-floor(at);
            let encoded=mix(mix(texel(low),texel(vec2<u32>(high.x,low.y)),f.x),
                mix(texel(vec2<u32>(low.x,high.y)),texel(high),f.x),f.y);
            let linear=select(pow((encoded.rgb+0.055)/1.055,vec3<f32>(2.4)),encoded.rgb/12.92,encoded.rgb<=vec3<f32>(0.04045));
            let strength=select(p.controls.x,1.0,(p.flags.x&(1u<<u32(chosen)))!=0u);
            amount=encoded.a*strength;
            if amount>0.0 {result=vec4<f32>(mix(base.rgb,linear,amount),base.a);}
        }
    }
    textureStore(output,pixel,result);textureStore(coverage,pixel,vec4<f32>(amount,0.0,0.0,0.0));
}
