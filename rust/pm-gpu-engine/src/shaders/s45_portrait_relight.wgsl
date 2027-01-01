// s45_portrait_relight.wgsl — Stage 0 3D Portrait Relighting (Scene-Linear Rgba16Float/Rgba32Float)
// Execution point: CorePipeline::encode_s4_to_s6_stages after S4 (SkinTone), before S5 (TonePass/ALDRT).
// NVIDIA GLVK SPIR-V safety: zero runtime variable indexing of local/uniform arrays.

struct LightSlot {
    pos_type: vec4<f32>,
    color_intensity: vec4<f32>,
    dir_outer: vec4<f32>,
    cone_shadow: vec4<f32>,
};

struct RelightUniforms {
    global_ctrl: vec4<f32>,
    surface_ctrl: vec4<f32>,
    region: vec4<f32>,
    camera: vec4<f32>,
    lights: array<LightSlot, 4>,
};

@group(0) @binding(0) var src_linear: texture_2d<f32>;
@group(0) @binding(1) var dst_linear: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var depth_r32f: texture_2d<f32>;
@group(0) @binding(3) var lm194_normal_tex: texture_2d<f32>;
@group(0) @binding(4) var material_tex: texture_2d<f32>;
@group(0) @binding(5) var s1_fields: texture_2d<f32>;
@group(0) @binding(6) var<uniform> u: RelightUniforms;

fn clean1(v: f32) -> f32 {
    return select(0.0, v, v == v && abs(v) <= 65504.0);
}

fn clean3(v: vec3<f32>) -> vec3<f32> {
    return max(vec3<f32>(clean1(v.x), clean1(v.y), clean1(v.z)), vec3<f32>(0.0));
}

fn luma_rec709(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn sample_r32_bilinear(tex: texture_2d<f32>, uv: vec2<f32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(tex));
    let pos = clamp(uv * vec2<f32>(dims) - 0.5, vec2<f32>(0.0), vec2<f32>(dims - 1));
    let lo = vec2<i32>(floor(pos));
    let hi = min(lo + vec2<i32>(1), dims - 1);
    let t = fract(pos);
    let d00 = textureLoad(tex, lo, 0).r;
    let d10 = textureLoad(tex, vec2<i32>(hi.x, lo.y), 0).r;
    let d01 = textureLoad(tex, vec2<i32>(lo.x, hi.y), 0).r;
    let d11 = textureLoad(tex, hi, 0).r;
    return mix(mix(d00, d10, t.x), mix(d01, d11, t.x), t.y);
}

fn sample_rgba_bilinear(tex: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(tex));
    let pos = clamp(uv * vec2<f32>(dims) - 0.5, vec2<f32>(0.0), vec2<f32>(dims - 1));
    let lo = vec2<i32>(floor(pos));
    let hi = min(lo + vec2<i32>(1), dims - 1);
    let t = fract(pos);
    let c00 = textureLoad(tex, lo, 0);
    let c10 = textureLoad(tex, vec2<i32>(hi.x, lo.y), 0);
    let c01 = textureLoad(tex, vec2<i32>(lo.x, hi.y), 0);
    let c11 = textureLoad(tex, hi, 0);
    return mix(mix(c00, c10, t.x), mix(c01, c11, t.x), t.y);
}

fn unproject_view_pos(uv: vec2<f32>, d_norm: f32) -> vec3<f32> {
    let inv_far = 1.0 / max(u.camera.w, 1.0);
    let inv_near = 1.0 / max(u.camera.z, 0.1);
    let z_dist = 1.0 / mix(inv_far, inv_near, clamp(d_norm, 0.0, 1.0));
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return vec3<f32>(
        ndc.x * u.camera.x * u.camera.y * z_dist,
        ndc.y * u.camera.y * z_dist,
        -z_dist
    );
}

fn compute_edge_aware_normal(uv: vec2<f32>, p_center: vec3<f32>, step_uv: vec2<f32>) -> vec3<f32> {
    let uv_r = clamp(uv + vec2<f32>(step_uv.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_l = clamp(uv - vec2<f32>(step_uv.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_u = clamp(uv - vec2<f32>(0.0, step_uv.y), vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_d = clamp(uv + vec2<f32>(0.0, step_uv.y), vec2<f32>(0.0), vec2<f32>(1.0));

    let px_r = unproject_view_pos(uv_r, sample_r32_bilinear(depth_r32f, uv_r));
    let px_l = unproject_view_pos(uv_l, sample_r32_bilinear(depth_r32f, uv_l));
    let py_u = unproject_view_pos(uv_u, sample_r32_bilinear(depth_r32f, uv_u));
    let py_d = unproject_view_pos(uv_d, sample_r32_bilinear(depth_r32f, uv_d));

    let dx_r = px_r - p_center;
    let dx_l = p_center - px_l;
    let dy_u = py_u - p_center;
    let dy_d = p_center - py_d;

    let sigma_z = max(0.06 * (-p_center.z), 0.02);
    let inv_sz = 1.0 / sigma_z;
    let zr = (px_r.z - p_center.z) * inv_sz;
    let zl = (px_l.z - p_center.z) * inv_sz;
    let zu = (py_u.z - p_center.z) * inv_sz;
    let zd = (py_d.z - p_center.z) * inv_sz;

    let w_r = exp(-(zr * zr)) * select(0.0, 1.0, uv_r.x > uv.x + 1e-6);
    let w_l = exp(-(zl * zl)) * select(0.0, 1.0, uv_l.x < uv.x - 1e-6);
    let w_u = exp(-(zu * zu)) * select(0.0, 1.0, uv_u.y < uv.y - 1e-6);
    let w_d = exp(-(zd * zd)) * select(0.0, 1.0, uv_d.y > uv.y + 1e-6);

    let fallback_dx = vec3<f32>(step_uv.x * 2.0 * u.camera.x * u.camera.y * (-p_center.z), 0.0, 0.0);
    let fallback_dy = vec3<f32>(0.0, step_uv.y * 2.0 * u.camera.y * (-p_center.z), 0.0);
    // At a silhouette both depth neighbours may disagree with the centre.
    // Fade the tangent into the front plane instead of abruptly switching
    // normals at a confidence threshold, which creates a thin specular line.
    let dpdx_raw = mix(
        fallback_dx,
        (w_r * dx_r + w_l * dx_l) / max(w_r + w_l, 1e-4),
        smoothstep(0.0, 0.15, max(w_r, w_l))
    );
    let dpdy_raw = mix(
        fallback_dy,
        (w_u * dy_u + w_d * dy_d) / max(w_u + w_d, 1e-4),
        smoothstep(0.0, 0.15, max(w_u, w_d))
    );
    let max_slope_x = max(abs(dpdx_raw.x), 1e-4) * 3.0;
    let max_slope_y = max(abs(dpdy_raw.y), 1e-4) * 3.0;
    let dpdx = vec3<f32>(dpdx_raw.x, dpdx_raw.y, max_slope_x * tanh(dpdx_raw.z / max_slope_x));
    let dpdy = vec3<f32>(dpdy_raw.x, dpdy_raw.y, max_slope_y * tanh(dpdy_raw.z / max_slope_y));
    let n = cross(dpdx, dpdy);
    let len = length(n);
    if len <= 1e-6 {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    var n_unit = n / len;
    if n_unit.z < 0.0 {
        n_unit = -n_unit;
    }
    let s = clamp(u.surface_ctrl.z, 0.0, 2.0);
    return normalize(vec3<f32>(n_unit.xy * s, max(n_unit.z, 0.05)));
}

fn ign_noise(px: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715))));
}

fn raymarch_height_shadow(
    uv: vec2<f32>,
    p_view: vec3<f32>,
    n_view: vec3<f32>,
    l_dir: vec3<f32>,
    pixel_xy: vec2<f32>,
    softness: f32
) -> f32 {
    let ndl = dot(n_view, l_dir);
    if ndl <= -0.15 {
        return 1.0;
    }

    let slope_bias = max(0.006, 0.018 * (1.0 - clamp(ndl, 0.0, 1.0))) * (-p_view.z);
    let origin_p = p_view + n_view * slope_bias;
    let span = 0.16 * (-p_view.z);

    let jitter = ign_noise(pixel_xy);
    var shadow_max = 0.0;
    var occ_sum = 0.0;
    let steps = 16u;
    for (var i = 0u; i < steps; i++) {
        let t_lin = (f32(i) + jitter) / f32(steps);
        let t = t_lin * t_lin;
        let q_p = origin_p + l_dir * (span * t);
        if q_p.z >= -0.05 {
            break;
        }
        let inv_q_z = 1.0 / (-q_p.z);
        let q_uv = vec2<f32>(
            0.5 + q_p.x / (2.0 * u.camera.x * u.camera.y) * inv_q_z,
            0.5 - q_p.y / (2.0 * u.camera.y) * inv_q_z
        );
        if any(q_uv < vec2<f32>(0.0)) || any(q_uv > vec2<f32>(1.0)) {
            break;
        }
        let q_d = sample_r32_bilinear(depth_r32f, q_uv);
        let q_pos = unproject_view_pos(q_uv, q_d);
        let occluder_h = q_pos.z - q_p.z;
        let thickness = (0.14 + 0.16 * t) * (-p_view.z);
        if occluder_h > 0.0 && occluder_h < thickness {
            let penumbra = mix(0.025, 0.095, softness) * (0.3 + 0.7 * t) * (-p_view.z);
            let occ = smoothstep(0.0, max(penumbra, 1e-4), occluder_h)
                    * (1.0 - smoothstep(thickness * 0.65, thickness, occluder_h));
            shadow_max = max(shadow_max, occ);
            occ_sum += occ;
        }
    }
    let occ_mean = occ_sum / 16.0;
    let occ_cov = min(occ_mean * 4.0, 1.0);
    let shadow_acc = mix(occ_cov, shadow_max * 0.75, 0.45);
    let s_raw = clamp(1.0 - shadow_acc, 0.0, 1.0);
    return mix(1.0, s_raw, smoothstep(-0.1, 0.15, ndl));
}

fn preintegrated_skin_sss(ndl: f32, curvature: f32) -> vec3<f32> {
    let x = clamp(ndl * 0.5 + 0.5, 0.0, 1.0);
    let curve0 = vec3<f32>(clamp(ndl, 0.0, 1.0));
    let curve1 = vec3<f32>(
        pow(clamp((x - 0.08) / 0.92, 0.0, 1.0), 1.35),
        pow(clamp((x - 0.22) / 0.78, 0.0, 1.0), 1.65),
        pow(clamp((x - 0.28) / 0.72, 0.0, 1.0), 1.85)
    );
    let c_blend = clamp(curvature, 0.0, 1.0);
    return mix(curve0, curve1, c_blend);
}

fn hair_anisotropic_spec(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>) -> f32 {
    let hv = l + v;
    let hl = length(hv);
    let h = select(v, hv / max(hl, 1e-5), hl > 1e-4);
    let t_raw = vec3<f32>(0.0, 1.0, 0.0) - n * n.y;
    let tl = length(t_raw);
    let tangent = select(vec3<f32>(1.0, 0.0, 0.0), t_raw / max(tl, 1e-5), tl > 1e-4);
    let dot_th = dot(tangent, h);
    let sin_th = sqrt(max(0.0, 1.0 - dot_th * dot_th));
    return pow(sin_th, 24.0) * smoothstep(-0.2, 0.4, dot(n, l));
}

fn ao_tap(uv: vec2<f32>, d_center: f32, offset_uv: vec2<f32>) -> f32 {
    let q_uv = clamp(uv + offset_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let d_nb = sample_r32_bilinear(depth_r32f, q_uv);
    let diff = d_nb - d_center;
    if diff > 0.004 && abs(diff) < 0.08 {
        let nb_a = sample_rgba_bilinear(material_tex, q_uv).a;
        return clamp((diff - 0.004) / 0.036, 0.0, 1.0)
            * (1.0 - clamp(diff / 0.08, 0.0, 1.0))
            * smoothstep(0.18, 0.75, nb_a);
    }
    return 0.0;
}

fn ao_ring(uv: vec2<f32>, d_center: f32, step_uv: vec2<f32>) -> f32 {
    let diag = 0.70710677;
    var sum = 0.0;
    sum += ao_tap(uv, d_center, vec2<f32>(1.0, 0.0) * step_uv);
    sum += ao_tap(uv, d_center, vec2<f32>(diag, diag) * step_uv);
    sum += ao_tap(uv, d_center, vec2<f32>(0.0, 1.0) * step_uv);
    sum += ao_tap(uv, d_center, vec2<f32>(-diag, diag) * step_uv);
    sum += ao_tap(uv, d_center, vec2<f32>(-1.0, 0.0) * step_uv);
    sum += ao_tap(uv, d_center, vec2<f32>(-diag, -diag) * step_uv);
    sum += ao_tap(uv, d_center, vec2<f32>(0.0, -1.0) * step_uv);
    sum += ao_tap(uv, d_center, vec2<f32>(diag, -diag) * step_uv);
    return sum;
}

fn height_field_ao(uv: vec2<f32>, d_center: f32, texel: vec2<f32>, mat_a: f32) -> f32 {
    let occ = ao_ring(uv, d_center, texel * 3.0) + ao_ring(uv, d_center, texel * 9.0);
    let ao_val = clamp(1.0 - (occ / 16.0) * 1.45 * u.surface_ctrl.w, 0.25, 1.0);
    return mix(1.0, ao_val, smoothstep(0.18, 0.75, mat_a));
}

fn edge_luma_sample(xy: vec2<i32>, idims: vec2<i32>, delta: vec2<i32>, y_center: f32) -> vec2<f32> {
    let qxy = xy + delta;
    if any(qxy < vec2<i32>(0)) || any(qxy >= idims) {
        return vec2<f32>(0.0, 0.0);
    }
    let y_q = luma_rec709(clean3(textureLoad(src_linear, qxy, 0).rgb));
    let w_q = exp(-abs(log(max(y_q, 1e-3)) - log(max(y_center, 1e-3))) * 4.0);
    return vec2<f32>(y_q * w_q, w_q);
}

struct LightAccum {
    diff: vec3<f32>,
    spec: vec3<f32>,
};

fn eval_single_light(
    light: LightSlot,
    full_uv: vec2<f32>,
    p_view: vec3<f32>,
    v_dir: vec3<f32>,
    n_sharp: vec3<f32>,
    n_blur: vec3<f32>,
    n_face: vec3<f32>,
    curvature: f32,
    d_center: f32,
    mat: vec4<f32>,
    pixel_xy: vec2<f32>,
    acc: LightAccum,
) -> LightAccum {
    let l_type = u32(round(light.pos_type.w));
    if l_type == 0u || light.color_intensity.w <= 1e-4 {
        return acc;
    }

    let l_vec = light.pos_type.xyz - p_view;
    let l_dist = max(length(l_vec), 1e-4);
    let l_dir = l_vec / l_dist;
    let ref_dist = 1.45;
    let atten = mix(
        1.0,
        (ref_dist * ref_dist) / (l_dist * l_dist + 0.35 * ref_dist * ref_dist),
        clamp(light.cone_shadow.w, 0.0, 1.0)
    );

    var spot_weight = 1.0;
    if l_type == 2u {
        let spot_len = length(light.dir_outer.xyz);
        let spot_axis = select(vec3<f32>(0.0, 0.0, -1.0), light.dir_outer.xyz / max(spot_len, 1e-5), spot_len > 1e-4);
        let cos_theta = dot(-l_dir, spot_axis);
        spot_weight = smoothstep(
            light.dir_outer.w,
            max(light.cone_shadow.x, light.dir_outer.w + 1e-3),
            cos_theta
        );
    } else if l_type == 4u {
        let fresnel = pow(clamp(1.0 - max(dot(n_face, v_dir), 0.0), 0.0, 1.0), 2.8) * mix(1.0, 0.55, mat.r);
        spot_weight = fresnel * smoothstep(0.12, 0.55, d_center) * smoothstep(0.48, 0.92, mat.a);
    }

    let contrib = light.color_intensity.w * atten * spot_weight;
    if contrib <= 1e-4 {
        return acc;
    }

    let person_core = smoothstep(0.18, 0.75, mat.a);
    var shadow = 1.0;
    if light.cone_shadow.z > 0.02 && l_type != 4u {
        let s_raw = raymarch_height_shadow(
            full_uv,
            p_view,
            n_face,
            l_dir,
            pixel_xy,
            light.cone_shadow.y
        );
        shadow = mix(1.0, s_raw, clamp(light.cone_shadow.z, 0.0, 1.0) * person_core);
    }

    let ndl_sharp = dot(n_face, l_dir);
    let ndl_blur = dot(n_blur, l_dir);
    let sss_diffuse = preintegrated_skin_sss(mix(ndl_sharp, ndl_blur, 0.35), curvature);
    let lambert_wrap = vec3<f32>(clamp((ndl_sharp + 0.22) / 1.22, 0.0, 1.0));
    let skin_w = mat.r * clamp(u.surface_ctrl.x, 0.0, 1.0);
    var diff_term = mix(lambert_wrap, sss_diffuse, skin_w) * shadow;
    if l_type == 4u {
        diff_term = vec3<f32>(0.45 + 0.55 * (ndl_sharp * 0.5 + 0.5));
    }

    let hv = l_dir + v_dir;
    let hl = length(hv);
    let h_dir = select(v_dir, hv / max(hl, 1e-5), hl > 1e-4);
    let ndv = max(dot(n_sharp, v_dir), 1e-4);
    let ndl_pos = max(ndl_sharp, 0.0);
    let ndh = max(dot(n_sharp, h_dir), 0.0);
    let vdh = max(dot(v_dir, h_dir), 0.0);
    let soft_alpha = select(0.0, clamp(light.cone_shadow.y, 0.0, 1.0) * 0.35, l_type == 3u);
    let alpha = clamp(0.34 + soft_alpha, 0.08, 0.85);
    let a2 = alpha * alpha;
    let denom_d = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / max(3.14159265 * denom_d * denom_d, 1e-5);
    let k_smith = alpha * 0.5;
    let g_v = ndv * (1.0 - k_smith) + k_smith;
    let g_l = ndl_pos * (1.0 - k_smith) + k_smith;
    let vis_ggx = 0.25 / max(g_v * g_l, 1e-4);
    let fresnel_schlick = 0.028 + (1.0 - 0.028) * pow(1.0 - vdh, 5.0);
    let skin_spec = (d_ggx * vis_ggx * fresnel_schlick * ndl_pos) * mat.r * (1.0 - 0.7 * mat.b);
    let hair_spec = hair_anisotropic_spec(n_face, v_dir, l_dir) * 0.14 * mat.g;
    let spec_gate = select(smoothstep(-0.1, 0.3, ndl_sharp), 0.45 + 0.55 * (ndl_sharp * 0.5 + 0.5), l_type == 4u);
    let spec_term = (skin_spec + hair_spec) * shadow * spec_gate;

    let l_rgb = light.color_intensity.rgb * contrib;
    return LightAccum(
        acc.diff + l_rgb * diff_term,
        acc.spec + l_rgb * spec_term,
    );
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = textureDimensions(dst_linear);
    if any(id.xy >= dims) {
        return;
    }
    let xy = vec2<i32>(id.xy);
    let orig = textureLoad(src_linear, xy, 0);
    if u.global_ctrl.x <= 1e-4 {
        textureStore(dst_linear, xy, vec4<f32>(clean3(orig.rgb), orig.a));
        return;
    }

    let tile_uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(dims);
    let fields_dims = vec2<i32>(textureDimensions(s1_fields));
    let full_uv = select(
        clamp(textureLoad(s1_fields, clamp(xy, vec2<i32>(0), fields_dims - 1), 0).xy, vec2<f32>(0.0), vec2<f32>(1.0)),
        clamp(u.region.xy + tile_uv * u.region.zw, vec2<f32>(0.0), vec2<f32>(1.0)),
        fields_dims.x <= 1 && fields_dims.y <= 1
    );
    let texel = 1.0 / max(vec2<f32>(textureDimensions(depth_r32f)), vec2<f32>(1.0));

    let d_center = sample_r32_bilinear(depth_r32f, full_uv);
    let p_view = unproject_view_pos(full_uv, d_center);
    let v_dir = normalize(-p_view);

    let mat = sample_rgba_bilinear(material_tex, full_uv);
    let person_soft = smoothstep(0.24, 0.85, mat.a);
    let n_sharp_raw = compute_edge_aware_normal(full_uv, p_view, texel * 3.0);
    let n_blur_raw = compute_edge_aware_normal(full_uv, p_view, texel * 7.0);
    let lm_pack = sample_rgba_bilinear(lm194_normal_tex, full_uv);
    let n_lm_raw = lm_pack.xyz * 2.0 - 1.0;
    let n_lm_len = length(n_lm_raw);
    let n_lm = select(n_sharp_raw, n_lm_raw / max(n_lm_len, 1e-5), n_lm_len > 1e-4);
    let n_face_raw = mix(n_sharp_raw, n_lm, lm_pack.w * 0.32 * mat.r);
    let n_face_len = length(n_face_raw);
    let n_face_unit = select(n_sharp_raw, n_face_raw / max(n_face_len, 1e-5), n_face_len > 1e-4);

    let n_sharp = normalize(mix(vec3<f32>(0.0, 0.0, 1.0), n_sharp_raw, person_soft));
    let n_blur = normalize(mix(vec3<f32>(0.0, 0.0, 1.0), n_blur_raw, person_soft));
    let n_face = normalize(mix(vec3<f32>(0.0, 0.0, 1.0), n_face_unit, person_soft));
    let curvature = clamp(length(n_face - n_blur) * 3.2, 0.0, 1.0) * person_soft;
    let ao = height_field_ao(full_uv, d_center, texel, mat.a);

    let c_lin = clean3(orig.rgb);
    let y_center = luma_rec709(c_lin);
    let idims = vec2<i32>(dims);
    let canvas_from_region = vec2<f32>(dims) / max(u.region.zw, vec2<f32>(1e-4));
    var eff_canvas = max(canvas_from_region.x, canvas_from_region.y);
    if fields_dims.x > 1 && fields_dims.y > 1 {
        let uv00 = textureLoad(s1_fields, vec2<i32>(0, 0), 0).xy;
        let uv10 = textureLoad(s1_fields, vec2<i32>(fields_dims.x - 1, 0), 0).xy;
        let uv01 = textureLoad(s1_fields, vec2<i32>(0, fields_dims.y - 1), 0).xy;
        let px_x = f32(fields_dims.x - 1) / max(length(uv10 - uv00), 1e-5);
        let px_y = f32(fields_dims.y - 1) / max(length(uv01 - uv00), 1e-5);
        eff_canvas = max(eff_canvas, max(px_x, px_y));
    }
    let max_safe_stride = max(min(idims.x, idims.y) / 16, 2);
    let stride = clamp(i32(round(eff_canvas * 0.004)), 2, max_safe_stride);
    let t0 = edge_luma_sample(xy, idims, vec2<i32>(stride, 0), y_center);
    let t1 = edge_luma_sample(xy, idims, vec2<i32>(-stride, 0), y_center);
    let t2 = edge_luma_sample(xy, idims, vec2<i32>(0, stride), y_center);
    let t3 = edge_luma_sample(xy, idims, vec2<i32>(0, -stride), y_center);
    let y_acc = y_center + t0.x + t1.x + t2.x + t3.x;
    let w_acc = 1.0 + t0.y + t1.y + t2.y + t3.y;
    let s_orig_est = y_acc / w_acc;

    // A semantic hair mask can extend into unlit background. Bound additive
    // sheen by locally observed reflectance so dark strands keep their texture
    // and an uncertain silhouette cannot emit light independently of the photo.
    let hair_response = s_orig_est / (s_orig_est + 0.08);
    let material = vec4<f32>(mat.r, mat.g * hair_response, mat.b, mat.a);
    var acc = LightAccum(vec3<f32>(0.0), vec3<f32>(0.0));
    let pxf = vec2<f32>(id.xy);
    acc = eval_single_light(u.lights[0], full_uv, p_view, v_dir, n_sharp, n_blur, n_face, curvature, d_center, material, pxf, acc);
    acc = eval_single_light(u.lights[1], full_uv, p_view, v_dir, n_sharp, n_blur, n_face, curvature, d_center, material, pxf, acc);
    acc = eval_single_light(u.lights[2], full_uv, p_view, v_dir, n_sharp, n_blur, n_face, curvature, d_center, material, pxf, acc);
    acc = eval_single_light(u.lights[3], full_uv, p_view, v_dir, n_sharp, n_blur, n_face, curvature, d_center, material, pxf, acc);

    let is_person = mat.a;
    let person_bg_w = smoothstep(0.08, 0.82, is_person);
    let bg_light_w = mix(0.20 * (1.0 - 0.85 * u.global_ctrl.z), 1.0, person_bg_w);
    let bg_ambient = mix(u.global_ctrl.y, 1.0 - bg_light_w * 0.20, 0.75) * (1.0 - 0.65 * u.global_ctrl.z);
    let ambient_base = mix(bg_ambient, u.global_ctrl.y, person_bg_w);
    let target_shading = vec3<f32>(ambient_base * ao) + acc.diff * bg_light_w;
    let s_ref = clamp(mix(0.22, s_orig_est, 0.5), 0.10, 0.40);
    let ratio_delight_raw = clamp(target_shading * (s_ref / max(s_orig_est, 0.04)), vec3<f32>(0.25), vec3<f32>(2.2));
    let shadow_toe = smoothstep(0.01, 0.06, s_orig_est);
    let ratio_delight = mix(target_shading, ratio_delight_raw, shadow_toe);
    let ratio_mult = target_shading;
    let final_ratio = mix(ratio_mult, mix(ratio_mult, ratio_delight, 0.65), u.global_ctrl.w * person_bg_w);
    let protected_ratio = mix(final_ratio, max(final_ratio, vec3<f32>(0.78)), mat.b * 0.75);

    let lit_linear = c_lin * protected_ratio + (acc.spec * bg_light_w) * (0.65 + 0.35 * c_lin);
    let out_linear = mix(c_lin, lit_linear, u.global_ctrl.x);
    textureStore(dst_linear, xy, vec4<f32>(clean3(out_linear), orig.a));
}
