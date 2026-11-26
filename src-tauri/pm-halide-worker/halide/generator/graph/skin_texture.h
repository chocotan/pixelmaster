#pragma once
#include <Halide.h>
#include <array>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pixelmaster::graph::skin_texture {
using Halide::Expr;
using Vec2 = std::array<Expr, 2>;
using Vec4 = std::array<Expr, 4>;
using Sampler = std::function<Vec4(const Vec2&)>;
enum class Framebuffer { Texture, Adreno, Mali };
// A single enum represents the first defined source macro; Default is the #else R.
enum class MaskChannel {
    Default, R, G, B, A, SUM_RG, SUM_RB, SUM_RA, SUM_GB, SUM_GA, SUM_BA,
    SUM_RGB, SUM_RGA, SUM_RBA, SUM_GBA, SUM_RGBA,
    MIN_RG, MIN_RB, MIN_RA, MIN_GB, MIN_GA, MIN_BA,
    MAX_RG, MAX_RB, MAX_RA, MAX_GB, MAX_GA, MAX_BA,
    MIN_RGB, MIN_RGA, MIN_RBA, MIN_GBA, MAX_RGB, MAX_RGA, MAX_RBA, MAX_GBA,
    MIN_RGBA, MAX_RGBA
};
struct Source {
    Sampler texture;
    Vec4 last_frag_data;
    Vec4 last_frag_color_arm;
    Framebuffer framebuffer = Framebuffer::Texture;
};
struct ProcessUniforms {
    Expr degree, sharpen_degree;
    Vec2 sharpen_coord_offset;
    Expr diff_factor, diff_maxthreshold, diff_minthreshold;
};
inline void f32(const Expr& e) {
    if (!e.defined() || e.type() != Halide::Float(32))
        throw std::invalid_argument("texture shader requires scalar F32 expressions");
}
template<size_t N> inline void f32(const std::array<Expr,N>& v) { for (const auto& e:v) f32(e); }
inline void valid(MaskChannel c) {
    if (int(c)<int(MaskChannel::Default) || int(c)>int(MaskChannel::MAX_RGBA))
        throw std::invalid_argument("invalid mask compile flag");
}
inline Vec4 sample(const Sampler& sampler, const Vec2& uv) {
    if (!sampler) throw std::invalid_argument("missing provided texture2D callback");
    f32(uv); auto v=sampler(uv); f32(v); return v;
}
// Bind every source arithmetic stage once; strict_float prevents algebraic reassociation.
struct Stages {
    std::vector<std::pair<std::string,Expr>> lets;
    Expr put(Expr e) {
        f32(e);
        std::string name=Halide::Internal::unique_name("texture_f32");
        lets.emplace_back(name,Halide::strict_float(e));
        return Halide::Internal::Variable::make(Halide::Float(32),name);
    }
    Vec4 put(Vec4 v) { for (auto& e:v) e=put(e); return v; }
    Vec4 finish(Vec4 v) const {
        for(auto& e:v) for(auto i=lets.rbegin();i!=lets.rend();++i)
            e=Halide::Internal::Let::make(i->first,i->second,e);
        return v;
    }
};
inline Expr get_mask_weight(const Vec4& m, MaskChannel channel) {
    f32(m); valid(channel);
    const Expr &r=m[0], &g=m[1], &b=m[2], &a=m[3];
    Expr v;
    using M=MaskChannel;
    switch(channel) {
    case M::Default: case M::R: return r;
    case M::G:return g; case M::B:return b; case M::A:return a;
    case M::SUM_RG:v=r+g;break; case M::SUM_RB:v=r+b;break;
    case M::SUM_RA:v=r+a;break; case M::SUM_GB:v=g+b;break;
    case M::SUM_GA:v=g+a;break; case M::SUM_BA:v=b+a;break;
    case M::SUM_RGB:v=(r+g)+b;break; case M::SUM_RGA:v=(r+g)+a;break;
    case M::SUM_RBA:v=(r+b)+a;break; case M::SUM_GBA:v=(g+b)+a;break;
    case M::SUM_RGBA:v=((r+g)+b)+a;break;
    case M::MIN_RG:v=Halide::min(r,g);break; case M::MIN_RB:v=Halide::min(r,b);break;
    case M::MIN_RA:v=Halide::min(r,a);break; case M::MIN_GB:v=Halide::min(g,b);break;
    case M::MIN_GA:v=Halide::min(g,a);break; case M::MIN_BA:v=Halide::min(b,a);break;
    case M::MAX_RG:v=Halide::max(r,g);break; case M::MAX_RB:v=Halide::max(r,b);break;
    case M::MAX_RA:v=Halide::max(r,a);break; case M::MAX_GB:v=Halide::max(g,b);break;
    case M::MAX_GA:v=Halide::max(g,a);break; case M::MAX_BA:v=Halide::max(b,a);break;
    case M::MIN_RGB: case M::MAX_RGB:v=Halide::min(r,Halide::min(g,b));break; // Source MAX_RGB is min.
    case M::MIN_RGA:v=Halide::min(r,Halide::min(g,a));break;
    case M::MIN_RBA:v=Halide::min(r,Halide::min(b,a));break;
    case M::MIN_GBA:v=Halide::min(g,Halide::min(b,a));break;
    case M::MAX_RGA:v=Halide::max(r,Halide::max(g,a));break;
    case M::MAX_RBA:v=Halide::max(r,Halide::max(b,a));break;
    case M::MAX_GBA:v=Halide::max(g,Halide::max(b,a));break;
    case M::MIN_RGBA:v=Halide::min(Halide::min(r,g),Halide::min(b,a));break;
    case M::MAX_RGBA:v=Halide::max(Halide::max(r,g),Halide::max(b,a));break;
    }
    return Halide::strict_float(Halide::clamp(v,0.0f,1.0f));
}
inline Expr get_extra_mask_weight(const Vec4& m, MaskChannel c) { return get_mask_weight(m,c); }
inline Vec4 box_filter_2x2(const Sampler& sampler, const Vec2& uv, const Vec2& offset) {
    f32(uv); f32(offset); Stages s;
    Vec4 v=s.put(sample(sampler,{uv[0]-offset[0],uv[1]-offset[1]}));
    for (auto sign:std::array<std::array<int,2>,3>{{{{1,-1}},{{-1,1}},{{1,1}}}}) {
        Vec4 cur=s.put(sample(sampler,{sign[0]>0?uv[0]+offset[0]:uv[0]-offset[0],
                                     sign[1]>0?uv[1]+offset[1]:uv[1]-offset[1]}));
        for(int c=0;c<4;++c) v[c]=s.put(v[c]+cur[c]);
    }
    for(auto& e:v) e=s.put(0.25f*e);
    return s.finish(v);
}
inline Vec4 guide(const Sampler& texture, const Vec2& uv, Expr smoothing,
                  const Vec2& coord_offset, int small_kernel_size, Expr kernel_size_rcp) {
    f32(uv); f32(smoothing); f32(coord_offset); f32(kernel_size_rcp);
    if(small_kernel_size==INT32_MIN) throw std::invalid_argument("shader integer subtraction overflow");
    Stages s;
    Vec2 base;
    for(int c=0;c<2;++c) base[c]=s.put(uv[c]-s.put(s.put(coord_offset[c]*0.5f)*float(small_kernel_size-1)));
    Vec4 mean{0.f,0.f,0.f,0.f}, corr{0.f,0.f,0.f,0.f};
    for(int j=0;j<small_kernel_size;++j) for(int i=0;i<small_kernel_size;++i) {
        Vec2 cur{s.put(base[0]+s.put(coord_offset[0]*float(i))),
                 s.put(base[1]+s.put(coord_offset[1]*float(j)))};
        Vec4 color=s.put(sample(texture,cur));
        for(int c=0;c<4;++c) {
            mean[c]=s.put(mean[c]+color[c]);
            corr[c]=s.put(corr[c]+s.put(color[3]*color[c]));
        }
    }
    for(int c=0;c<4;++c) {mean[c]=s.put(mean[c]*kernel_size_rcp);corr[c]=s.put(corr[c]*kernel_size_rcp);}
    Vec4 variance;
    for(int c=0;c<4;++c) variance[c]=s.put(corr[c]-s.put(mean[3]*mean[c]));
    Expr epsilon2=s.put(smoothing*smoothing);
    Expr alpha=s.put(Halide::max(0.f,s.put(variance[3]/s.put(variance[3]+epsilon2))));
    Vec4 out;
    for(int c=0;c<3;++c) out[c]=s.put(mean[c]-s.put(alpha*mean[c]));
    out[3]=alpha;
    return s.finish(out);
}
inline Vec4 source_color(const Source& src,const Vec2& uv) {
    switch(src.framebuffer) {
    case Framebuffer::Texture:return sample(src.texture,uv);
    case Framebuffer::Adreno:f32(src.last_frag_data);return src.last_frag_data;
    case Framebuffer::Mali:f32(src.last_frag_color_arm);return src.last_frag_color_arm;
    }
    throw std::invalid_argument("invalid framebuffer compile flag");
}
inline Vec4 process(const Source& src,const Sampler& guideblur,const Sampler& meanblur,
                    const Vec2& uv,const ProcessUniforms& u,Expr weight,bool masked) {
    f32(uv);f32(u.degree);f32(u.sharpen_degree);f32(u.sharpen_coord_offset);
    f32(u.diff_factor);f32(u.diff_maxthreshold);f32(u.diff_minthreshold);f32(weight);
    Stages s;
    Vec4 color=s.put(source_color(src,uv));
    Vec4 gb=s.put(sample(guideblur,uv));
    Vec4 mean=s.put(box_filter_2x2(meanblur,uv,u.sharpen_coord_offset));
    weight=s.put(weight);
    Expr degree=masked?s.put(u.degree*weight):u.degree;
    Expr scale=masked?s.put(s.put(u.sharpen_degree*weight)*u.diff_factor):s.put(u.sharpen_degree*u.diff_factor);
    Vec4 out=color;
    for(int c=0;c<3;++c) {
        Expr ref=s.put(s.put(gb[3]*color[c])+gb[c]);
        Expr mixed=s.put(s.put(color[c]*s.put(1.f-degree))+s.put(ref*degree));
        Expr diff=s.put(scale*s.put(mixed-mean[c]));
        diff=s.put(Halide::clamp(diff,u.diff_minthreshold,u.diff_maxthreshold));
        Expr sharpened=s.put(mixed+diff);
        Expr result=Halide::select(u.sharpen_degree>0.f,sharpened,mixed);
        out[c]=masked?Halide::select(weight>0.f,result,color[c]):result;
    }
    // Alpha is the selected source expression, never mixed or clamped.
    return s.finish(out);
}
inline Vec4 process_normal(const Source& src,const Sampler& guideblur,const Sampler& meanblur,
                           const Vec2& uv,const ProcessUniforms& u) {
    return process(src,guideblur,meanblur,uv,u,1.f,false);
}
inline Vec4 process_with_mask(const Source& src,const Sampler& guideblur,const Sampler& meanblur,
                              const Sampler& mask,const Vec2& uv,const ProcessUniforms& u,MaskChannel channel) {
    valid(channel);
    return process(src,guideblur,meanblur,uv,u,get_mask_weight(sample(mask,uv),channel),true);
}
inline Vec4 process_with_two_mask(const Source& src,const Sampler& guideblur,const Sampler& meanblur,
                                  const Sampler& mask,const Sampler& extra_mask,const Vec2& uv,
                                  const ProcessUniforms& u,MaskChannel channel,MaskChannel extra_channel) {
    valid(channel);valid(extra_channel);
    return process(src,guideblur,meanblur,uv,u,
                   Halide::strict_float(get_mask_weight(sample(mask,uv),channel)*
                                        get_extra_mask_weight(sample(extra_mask,uv),extra_channel)),true);
}
} // namespace pixelmaster::graph::skin_texture
