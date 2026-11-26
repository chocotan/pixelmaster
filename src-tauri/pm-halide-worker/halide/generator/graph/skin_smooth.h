#pragma once
#include <Halide.h>
#include <array>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace pixelmaster::graph::skin_smooth {
using Halide::Expr;
using RGBA = std::array<Expr, 4>;
using UV = std::array<Expr, 2>;
using Sampler = std::function<RGBA(Expr, Expr)>;
using BoxSamples = std::array<RGBA, 9>;       // j outer, i inner, -1..1
using HessianSamples = std::array<RGBA, 49>;  // r outer, c inner, -3..3
using Kernel = std::array<Expr, 49>;

inline void f32(const Expr &v) {
    if (!v.defined() || v.type() != Halide::Float(32))
        throw std::invalid_argument("skin_smooth requires scalar Float32 Expr");
}
template<size_t N> inline void f32(const std::array<Expr, N> &v) { for (const auto &e : v) f32(e); }
inline RGBA sample(const Sampler &s, Expr u, Expr v) {
    f32(u); f32(v);
    if (!s) throw std::invalid_argument("skin_smooth requires a sampler");
    RGBA p = s(u, v); f32(p); return p;
}
// Bind each shader stage once: accumulated neighborhoods must not expand as a DAG tree.
struct Lets {
    std::vector<std::pair<std::string, Expr>> defs;
    Expr put(Expr e) {
        f32(e);
        auto name = Halide::Internal::unique_name("skin_smooth");
        defs.emplace_back(name, e);
        return Halide::Internal::Variable::make(Halide::Float(32), name);
    }
    RGBA put(const RGBA &p) { return {put(p[0]), put(p[1]), put(p[2]), put(p[3])}; }
    Expr finish(Expr e) const {
        for (auto it = defs.rbegin(); it != defs.rend(); ++it)
            e = Halide::Internal::Let::make(it->first, it->second, e);
        return e;
    }
    RGBA finish(RGBA p) const { for (auto &e : p) e = finish(e); return p; }
};
inline Expr mix(Expr x, Expr y, Expr a) { f32(x); f32(y); f32(a); return x * (1.0f - a) + y * a; }

enum class SourceMode { Texture, FramebufferFetchAdreno, FramebufferFetchMali };
// Supplied framebuffer values model shader arithmetic only, never a live framebuffer fetch.
inline RGBA source_color(SourceMode mode, const RGBA &texture, const RGBA &framebuffer) {
    f32(texture); f32(framebuffer);
    switch (mode) {
    case SourceMode::Texture: return texture;
    case SourceMode::FramebufferFetchAdreno:
    case SourceMode::FramebufferFetchMali: return framebuffer;
    }
    throw std::invalid_argument("invalid SourceMode");
}

enum class MaskChannel {
    Default, R, G, B, A,
    SumRG, SumRB, SumRA, SumGB, SumGA, SumBA, SumRGB, SumRGA, SumRBA, SumGBA, SumRGBA,
    MinRG, MinRB, MinRA, MinGB, MinGA, MinBA,
    MaxRG, MaxRB, MaxRA, MaxGB, MaxGA, MaxBA,
    MinRGB, MinRGA, MinRBA, MinGBA, MaxRGB, MaxRGA, MaxRBA, MaxGBA, MinRGBA, MaxRGBA
};
inline Expr mask_weight(const RGBA &m, MaskChannel channel) {
    f32(m);
    const Expr &r=m[0], &g=m[1], &b=m[2], &a=m[3];
    Expr v;
    switch (channel) {
    case MaskChannel::Default: case MaskChannel::R: return r;
    case MaskChannel::G: return g;
    case MaskChannel::B: return b;
    case MaskChannel::A: return a;
    case MaskChannel::SumRG: v=r+g; break;
    case MaskChannel::SumRB: v=r+b; break;
    case MaskChannel::SumRA: v=r+a; break;
    case MaskChannel::SumGB: v=g+b; break;
    case MaskChannel::SumGA: v=g+a; break;
    case MaskChannel::SumBA: v=b+a; break;
    case MaskChannel::SumRGB: v=r+g+b; break;
    case MaskChannel::SumRGA: v=r+g+a; break;
    case MaskChannel::SumRBA: v=r+b+a; break;
    case MaskChannel::SumGBA: v=g+b+a; break;
    case MaskChannel::SumRGBA: v=r+g+b+a; break;
    case MaskChannel::MinRG: v=Halide::min(r,g); break;
    case MaskChannel::MinRB: v=Halide::min(r,b); break;
    case MaskChannel::MinRA: v=Halide::min(r,a); break;
    case MaskChannel::MinGB: v=Halide::min(g,b); break;
    case MaskChannel::MinGA: v=Halide::min(g,a); break;
    case MaskChannel::MinBA: v=Halide::min(b,a); break;
    case MaskChannel::MaxRG: v=Halide::max(r,g); break;
    case MaskChannel::MaxRB: v=Halide::max(r,b); break;
    case MaskChannel::MaxRA: v=Halide::max(r,a); break;
    case MaskChannel::MaxGB: v=Halide::max(g,b); break;
    case MaskChannel::MaxGA: v=Halide::max(g,a); break;
    case MaskChannel::MaxBA: v=Halide::max(b,a); break;
    case MaskChannel::MinRGB: case MaskChannel::MaxRGB: v=Halide::min(r,Halide::min(g,b)); break; // literal source MAX_RGB
    case MaskChannel::MinRGA: v=Halide::min(r,Halide::min(g,a)); break;
    case MaskChannel::MinRBA: v=Halide::min(r,Halide::min(b,a)); break;
    case MaskChannel::MinGBA: v=Halide::min(g,Halide::min(b,a)); break;
    case MaskChannel::MaxRGA: v=Halide::max(r,Halide::max(g,a)); break;
    case MaskChannel::MaxRBA: v=Halide::max(r,Halide::max(b,a)); break;
    case MaskChannel::MaxGBA: v=Halide::max(g,Halide::max(b,a)); break;
    case MaskChannel::MinRGBA: v=Halide::min(Halide::min(r,g),Halide::min(b,a)); break;
    case MaskChannel::MaxRGBA: v=Halide::max(Halide::max(r,g),Halide::max(b,a)); break;
    default: throw std::invalid_argument("invalid MaskChannel");
    }
    return clamp(v,0.0f,1.0f);
}

inline RGBA facial_smooth_box_blur(const BoxSamples &taps, const RGBA &center) {
    f32(center); Lets l; RGBA out=center;
    std::array<Expr,3> sum{Expr(0.0f),Expr(0.0f),Expr(0.0f)};
    for (const auto &p : taps) {
        f32(p);
        for (int c=0;c<3;++c) sum[c]=l.put(sum[c]+p[c]);
    }
    for (int c=0;c<3;++c) out[c]=sum[c]/9.0f;
    return l.finish(out);
}
inline RGBA facial_smooth_box_blur(const Sampler &texture, UV uv, Expr step1, Expr step2) {
    f32(uv); f32(step1); f32(step2);
    RGBA center=sample(texture,uv[0],uv[1]); BoxSamples taps;
    for (int j=-1;j<2;++j) for (int i=-1;i<2;++i)
        taps[(j+1)*3+i+1]=sample(texture,uv[0]+step1*float(i),uv[1]+step2*float(j));
    return facial_smooth_box_blur(taps,center);
}

struct FacialSamples { RGBA src, mask, skin, base, new_base; };
inline void f32(const FacialSamples &s) { f32(s.src); f32(s.mask); f32(s.skin); f32(s.base); f32(s.new_base); }
inline FacialSamples facial_samples(const Sampler &src, const Sampler &mask, const Sampler &skin,
                                   const Sampler &base, const Sampler &new_base, UV uv, UV roi) {
    f32(uv); f32(roi);
    return {sample(src,uv[0],uv[1]),sample(mask,roi[0],roi[1]),sample(skin,roi[0],roi[1]),
            sample(base,roi[0],roi[1]),sample(new_base,roi[0],roi[1])};
}
struct ProcessParams {
    Expr legal_alpha, dark_circle_alpha, diff_maxthreshold, diff_minthreshold;
    Expr diff_factor, diff_padding_val, mix_alpha, high_freq_maxthreshold, high_freq_minthreshold;
};
inline RGBA facial_smooth_process(const FacialSamples &s, const ProcessParams &p) {
    f32(s); f32(std::array<Expr,9>{p.legal_alpha,p.dark_circle_alpha,p.diff_maxthreshold,p.diff_minthreshold,
        p.diff_factor,p.diff_padding_val,p.mix_alpha,p.high_freq_maxthreshold,p.high_freq_minthreshold});
    Lets l; Expr alpha=l.put(Halide::max(Halide::max(p.dark_circle_alpha*s.mask[0],p.legal_alpha*s.mask[2]),0.0f));
    Expr active=alpha*s.skin[0]>0.0f;
    std::array<Expr,3> ref;
    for (int c=0;c<3;++c) { Expr high=l.put(s.src[c]-s.base[c]); ref[c]=l.put(s.new_base[c]+high); }
    Expr diff=l.put(clamp(p.diff_factor*(ref[0]-s.src[0])+p.diff_padding_val,p.diff_minthreshold,p.diff_maxthreshold));
    alpha=l.put(mix(alpha,alpha*diff,p.mix_alpha));
    Expr weight=l.put(alpha*s.skin[0]); RGBA out=s.src;
    for (int c=0;c<3;++c) {
        Expr res=l.put(mix(s.src[c],ref[c],weight));
        Expr high=l.put(clamp(res-s.src[c],p.high_freq_minthreshold,p.high_freq_maxthreshold));
        out[c]=Halide::select(active,s.src[c]+high,s.src[c]);
    }
    return l.finish(out);
}
inline RGBA facial_smooth_process_simple(const FacialSamples &s, Expr degree, Expr highfreq_factor, MaskChannel channel) {
    f32(s); f32(degree); f32(highfreq_factor); Lets l;
    Expr weight=l.put(mask_weight(s.mask,channel)); Expr active=weight>0.01f;
    Expr alpha=l.put(degree*weight*s.skin[0]); RGBA out=s.src;
    for (int c=0;c<3;++c) {
        Expr diff=l.put((s.src[c]-s.base[c])*highfreq_factor);
        Expr ref=l.put(clamp(s.new_base[c]+diff,0.0f,1.0f));
        out[c]=Halide::select(active,mix(s.src[c],ref,alpha),s.src[c]);
    }
    return l.finish(out);
}
struct ProcessV2Params {
    Expr legal_alpha, dark_circle_alpha, diff_maxthreshold, diff_minthreshold;
    Expr diff_factor, diff_factor2, color_thresh_factor, mix_alpha, high_freq_maxthreshold, high_freq_minthreshold;
};
inline RGBA facial_smooth_process_v2(const FacialSamples &s, const ProcessV2Params &p) {
    f32(s); f32(std::array<Expr,10>{p.legal_alpha,p.dark_circle_alpha,p.diff_maxthreshold,p.diff_minthreshold,
        p.diff_factor,p.diff_factor2,p.color_thresh_factor,p.mix_alpha,p.high_freq_maxthreshold,p.high_freq_minthreshold});
    Lets l; Expr alpha=l.put(Halide::max(Halide::max(p.dark_circle_alpha*s.mask[0],p.legal_alpha*s.mask[2]),0.0f));
    alpha=l.put(alpha*s.skin[0]); RGBA out=s.src;
    for (int c=0;c<3;++c) {
        Expr high=l.put(s.src[c]-s.base[c]);
        Expr diff=l.put((s.new_base[c]-s.base[c])*p.diff_factor+s.new_base[c]*p.diff_factor2);
        diff=l.put(clamp(diff,p.diff_minthreshold,p.diff_maxthreshold));
        Expr threshold=l.put(mix(s.new_base[c]*p.color_thresh_factor,s.new_base[c],p.mix_alpha));
        Expr maximum=l.put(Halide::max(threshold,s.src[c]-high));
        Expr ref=l.put(s.src[c]+diff-high);
        ref=l.put(clamp(ref,0.0f,maximum)); ref=l.put(ref+high);
        Expr res=l.put(mix(s.src[c],ref,alpha));
        high=l.put(clamp(res-s.src[c],p.high_freq_minthreshold,p.high_freq_maxthreshold));
        out[c]=Halide::select(alpha>0.0f,s.src[c]+high,s.src[c]);
    }
    return l.finish(out);
}

struct HessianParams { Expr hor_step, ver_step, eccentricity_ratio, hessian_param; Kernel gxx, gxy, gyy; };
inline void f32(const HessianParams &p) {
    f32(p.hor_step); f32(p.ver_step); f32(p.eccentricity_ratio); f32(p.hessian_param);
    f32(p.gxx); f32(p.gxy); f32(p.gyy);
}
inline RGBA hessian_blur(const HessianSamples &taps, const HessianParams &p) {
    f32(p); Lets l; Expr lo=1.0f, hi=0.0f;
    std::array<Expr,3> h{Expr(0.0f),Expr(0.0f),Expr(0.0f)};
    for (int r=-3;r<=3;++r) for (int c=-3;c<=3;++c) {
        int idx=(r+3)*7+c+3; f32(taps[idx]);
        Expr gray=l.put((taps[idx][0]+2.0f*taps[idx][1]+taps[idx][2])/4.0f);
        if (r>=-1 && r<=1 && c>=-1 && c<=1) { lo=l.put(Halide::min(lo,gray)); hi=l.put(Halide::max(hi,gray)); }
        h[0]=l.put(h[0]+gray*p.gxx[idx]); h[1]=l.put(h[1]+gray*p.gxy[idx]); h[2]=l.put(h[2]+gray*p.gyy[idx]);
    }
    for (auto &e:h) e=l.put(e*p.hessian_param*255.0f);
    // CUDA must round the scaled operands before adding the trace, rather than contract their products.
    Expr sum=l.put(Halide::select(Halide::target_has_feature(Halide::Target::CUDA),
        Halide::Internal::Call::make(Halide::Float(32),"llvm.nvvm.add.rn.f",{h[0],h[2]},Halide::Internal::Call::PureExtern),
        h[0]+h[2]));
    // Fixed pow(x,2) must not use approximate log/exp across the strict determinant threshold.
    Expr root=l.put(Halide::sqrt((sum*sum)/4.0f+h[1]*h[1]-h[0]*h[2]));
    Expr l1=l.put(sum/2.0f+root), l2=l.put(sum/2.0f-root);
    Expr swap=Halide::abs(l1)>Halide::abs(l2);
    Expr small=l.put(Halide::select(swap,l2,l1)), big=l.put(Halide::select(swap,l1,l2));
    Expr beta=l.put((small/big)*p.eccentricity_ratio);
    Expr strength=l.put(Halide::sqrt(small*small+big*big));
    Expr vessel=l.put(Halide::exp(-(beta*beta)*2.0f)*(1.0f-Halide::exp(-(strength*strength)/2.0f)));
    Expr red=l.put(h[2]+Halide::select(l1*l2>1.0f,vessel,0.0f));
    return l.finish(RGBA{clamp(red,0.0f,1.0f),clamp(hi-lo,0.0f,1.0f),Expr(0.0f),Expr(1.0f)});
}
inline RGBA hessian_blur(const Sampler &texture, UV uv, const HessianParams &p) {
    f32(uv); f32(p); HessianSamples taps;
    for (int r=-3;r<=3;++r) for (int c=-3;c<=3;++c) {
        // Preserve both vector additions, including their zero components.
        Expr u=uv[0]+float(c)*p.hor_step+float(r)*0.0f;
        Expr v=uv[1]+float(c)*0.0f+float(r)*p.ver_step;
        taps[(r+3)*7+c+3]=sample(texture,u,v);
    }
    return hessian_blur(taps,p);
}

inline RGBA retouch_hessian_process(const RGBA &src, const RGBA &face, const RGBA &hessian,
                                   const RGBA &base, const RGBA &skin, Expr retouch_factor, Expr spotless_factor, Expr degree) {
    f32(src); f32(face); f32(hessian); f32(base); f32(skin); f32(retouch_factor); f32(spotless_factor); f32(degree);
    Lets l; Expr mm=l.put(Halide::min(hessian[1],0.35f)/0.35f);
    Expr adjust=l.put(Halide::exp(-mm*mm*mm*mm));
    Expr vo=l.put(hessian[0]*spotless_factor);
    Expr weight=l.put(adjust*Halide::exp(-(1.0f-vo)*(1.0f-vo)/(0.5f+1.5f*retouch_factor)));
    weight=l.put(weight*skin[0]*face[0]); RGBA out=src;
    for (int c=0;c<3;++c) {
        Expr detail=l.put(clamp(src[c]-base[c],-2.0f/255.0f,2.0f/255.0f));
        Expr res=l.put(mix(src[c],base[c],weight)-detail);
        res=l.put(mix(src[c],res,degree));
        out[c]=clamp(Halide::select(face[0]>0.001f,res,src[c]),0.0f,1.0f);
    }
    return l.finish(out);
}
inline RGBA retouch_hessian_process(const Sampler &src, const Sampler &face, const Sampler &hessian,
                                   const Sampler &base, const Sampler &skinmap, UV uv, UV roi,
                                   Expr retouch_factor, Expr spotless_factor, Expr degree) {
    f32(uv); f32(roi); Lets l;
    RGBA s=l.put(sample(src,uv[0],uv[1]));
    RGBA out=retouch_hessian_process(s,sample(face,roi[0],roi[1]),sample(hessian,roi[0],roi[1]),
        sample(base,roi[0],roi[1]),sample(skinmap,s[0],s[2]),retouch_factor,spotless_factor,degree);
    return l.finish(out);
}
} // namespace pixelmaster::graph::skin_smooth
