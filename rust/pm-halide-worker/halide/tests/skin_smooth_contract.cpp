#include "../generator/graph/skin_smooth.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>

namespace ss = pixelmaster::graph::skin_smooth;
using F = std::array<float,4>;
constexpr int W=65, H=64, Fields=256, Modes=38;
constexpr float Tolerance=5e-5f;

// Independent scalar reference: no expression-header math, enums or helpers here.
namespace oracle {
float clip(float x,float lo,float hi) { return std::min(std::max(x,lo),hi); }
float blend(float x,float y,float a) { return x*(1.0f-a)+y*a; }
float mask(const F &m,int mode) {
    float r=m[0],g=m[1],b=m[2],a=m[3],v=0.0f;
    switch(mode) {
    case 0: case 1:return r; case 2:return g; case 3:return b; case 4:return a;
    case 5:v=r+g;break; case 6:v=r+b;break; case 7:v=r+a;break;
    case 8:v=g+b;break; case 9:v=g+a;break; case 10:v=b+a;break;
    case 11:v=r+g+b;break; case 12:v=r+g+a;break; case 13:v=r+b+a;break;
    case 14:v=g+b+a;break; case 15:v=r+g+b+a;break;
    case 16:v=std::min(r,g);break; case 17:v=std::min(r,b);break; case 18:v=std::min(r,a);break;
    case 19:v=std::min(g,b);break; case 20:v=std::min(g,a);break; case 21:v=std::min(b,a);break;
    case 22:v=std::max(r,g);break; case 23:v=std::max(r,b);break; case 24:v=std::max(r,a);break;
    case 25:v=std::max(g,b);break; case 26:v=std::max(g,a);break; case 27:v=std::max(b,a);break;
    case 28:case 32:v=std::min(r,std::min(g,b));break;
    case 29:v=std::min(r,std::min(g,a));break; case 30:v=std::min(r,std::min(b,a));break;
    case 31:v=std::min(g,std::min(b,a));break;
    case 33:v=std::max(r,std::max(g,a));break; case 34:v=std::max(r,std::max(b,a));break;
    case 35:v=std::max(g,std::max(b,a));break;
    case 36:v=std::min(std::min(r,g),std::min(b,a));break;
    case 37:v=std::max(std::max(r,g),std::max(b,a));break;
    default:throw std::invalid_argument("oracle mask mode");
    }
    return clip(v,0.0f,1.0f);
}
struct Fixture {
    std::array<float,Fields> v;
    F pixel(int k) const { return {v[k],v[k+1],v[k+2],v[k+3]}; }
    // Explicit synthetic sampler evaluated at requested UV. It is not a texture-filter model.
    F texture(int id,float u,float w) const {
        F out;
        for(int c=0;c<4;++c) {
            float a=v[64+id*16+c],b=v[68+id*16+c],d=v[72+id*16+c],e=v[76+id*16+c];
            out[c]=a+b*u+d*w+e*(u*w);
        }
        return out;
    }
};
F box(const Fixture &f) {
    float u=f.v[20],v=f.v[21],sx=f.v[24],sy=f.v[25];
    F src=f.texture(0,u,v),out={0.0f,0.0f,0.0f,src[3]};
    float count=0.0f;
    for(float j=-1.0f;j<2.0f;j+=1.0f) for(float i=-1.0f;i<2.0f;i+=1.0f) {
        F p=f.texture(0,u+sx*i,v+sy*j);
        for(int c=0;c<3;++c) out[c]+=p[c];
        count+=1.0f;
    }
    for(int c=0;c<3;++c)out[c]/=count;
    return out;
}
F process(const Fixture &f) {
    F src=f.pixel(0),m=f.pixel(4),skin=f.pixel(8),base=f.pixel(12),nb=f.pixel(16),out=src;
    float alpha=std::max(std::max(f.v[33]*m[0],f.v[32]*m[2]),0.0f);
    if(alpha*skin[0]>0.0f) {
        F ref{}; for(int c=0;c<3;++c) {float high=src[c]-base[c];ref[c]=nb[c]+high;}
        float diff=f.v[36]*(ref[0]-src[0])+f.v[37];
        diff=clip(diff,f.v[35],f.v[34]);
        alpha=blend(alpha,alpha*diff,f.v[38]);
        for(int c=0;c<3;++c) {
            float res=blend(src[c],ref[c],alpha*skin[0]);
            float high=clip(res-src[c],f.v[40],f.v[39]);out[c]=src[c]+high;
        }
    }
    return out;
}
F simple(const Fixture &f,int mode) {
    F src=f.pixel(0),m=f.pixel(4),skin=f.pixel(8),base=f.pixel(12),nb=f.pixel(16),out=src;
    float weight=mask(m,mode);
    if(weight>0.01f)for(int c=0;c<3;++c) {
        float diff=(src[c]-base[c])*f.v[42];
        out[c]=blend(out[c],clip(nb[c]+diff,0.0f,1.0f),f.v[41]*weight*skin[0]);
    }
    return out;
}
F v2(const Fixture &f) {
    F src=f.pixel(0),m=f.pixel(4),skin=f.pixel(8),base=f.pixel(12),nb=f.pixel(16),out=src;
    float alpha=std::max(std::max(f.v[33]*m[0],f.v[32]*m[2]),0.0f);
    alpha=alpha*skin[0];
    if(alpha>0.0f)for(int c=0;c<3;++c) {
        float high=src[c]-base[c];
        float diff=(nb[c]-base[c])*f.v[36]+nb[c]*f.v[43];
        diff=clip(diff,f.v[35],f.v[34]);
        float threshold=blend(nb[c]*f.v[44],nb[c],f.v[38]);
        float maximum=std::max(threshold,src[c]-high);
        float ref=src[c]+diff-high;
        ref=clip(ref,0.0f,maximum);ref+=high;
        float res=blend(src[c],ref,alpha);
        high=clip(res-src[c],f.v[40],f.v[39]);out[c]=src[c]+high;
    }
    return out;
}
F hessian(const Fixture &f) {
    float lo=1.0f,hi=0.0f;std::array<float,3> h{0.0f,0.0f,0.0f};
    for(int r=-3;r<=3;++r) for(int c=-3;c<=3;++c) {
        F p=f.texture(0,f.v[20]+float(c)*f.v[24]+float(r)*0.0f,
                        f.v[21]+float(c)*0.0f+float(r)*f.v[25]);
        float gray=(p[0]+2.0f*p[1]+p[2])/4.0f;
        if(r>=-1&&r<=1&&c>=-1&&c<=1) {lo=std::min(lo,gray);hi=std::max(hi,gray);}
        int k=(r+3)*7+c+3;
        for(int j=0;j<3;++j)h[j]+=gray*f.v[109+j*49+k];
    }
    for(auto &z:h)z=z*f.v[27]*255.0f;
    float a=h[0],b=h[1],c=h[1],d=h[2];
    float root=std::sqrt(std::pow(a+d,2.0f)/4.0f+b*c-a*d);
    float l1=(a+d)/2.0f+root,l2=(a+d)/2.0f-root;
    float dst=0.0f;
    if(l1*l2>1.0f) {
        float small=std::abs(l1)>std::abs(l2)?l2:l1;
        float big=std::abs(l1)>std::abs(l2)?l1:l2;
        float beta=(small/big)*f.v[26];
        float strength=std::sqrt(small*small+big*big);
        dst=std::exp(-(beta*beta)*2.0f)*(1.0f-std::exp(-(strength*strength)/2.0f));
    }
    dst=h[2]+dst;
    return {clip(dst,0.0f,1.0f),clip(hi-lo,0.0f,1.0f),0.0f,1.0f};
}
F retouch(const Fixture &f) {
    F src=f.texture(0,f.v[20],f.v[21]),face=f.texture(1,f.v[22],f.v[23]),out=src;
    if(face[0]>0.001f) {
        const float detail=2.0f/255.0f;
        float skin=f.texture(4,src[0],src[2])[0];
        F base=f.texture(3,f.v[22],f.v[23]);
        F h=f.texture(2,f.v[22],f.v[23]);
        float mm=std::min(h[1],0.35f)/0.35f;
        float adjust=std::exp(-mm*mm*mm*mm);
        float vo=h[0]*f.v[46];
        float weight=adjust*std::exp(-(1.0f-vo)*(1.0f-vo)/(0.5f+1.5f*f.v[45]));
        weight=weight*skin*face[0];
        for(int c=0;c<3;++c) {
            float det=clip(src[c]-base[c],-detail,detail);
            out[c]=blend(src[c],base[c],weight)-det;
            out[c]=blend(src[c],out[c],f.v[41]);
        }
    }
    for(int c=0;c<3;++c)out[c]=clip(out[c],0.0f,1.0f);
    return out;
}
} // namespace oracle

// Keep sampler coefficients and the independent Hessian kernel storage disjoint.
struct Inputs {
    Halide::Buffer<float> data{Fields,W,H};
    Halide::Buffer<float> kernels{3,49,W,H};
};
// Oracle fixtures keep kernel data in v[109..255], so sampler 0 coefficients (64..79)
// are disjoint. Retouch ignores those kernel entries and uses all five sampler blocks.
Inputs fixtures() {
    Inputs in;std::mt19937 rng(107);std::uniform_real_distribution<float> unit(0.0f,1.0f);
    for(int y=0;y<H;++y)for(int x=0;x<W;++x) {
        std::array<float,Fields> v{};
        for(auto &z:v)z=unit(rng);
        for(int i=0;i<4;++i) {v[i]=unit(rng);v[4+i]=unit(rng)*1.4f-0.2f;v[8+i]=unit(rng);v[12+i]=unit(rng);v[16+i]=unit(rng);}
        v[20]=unit(rng);v[21]=unit(rng);v[22]=unit(rng)*1.2f-0.1f;v[23]=unit(rng)*1.2f-0.1f;
        v[24]=(unit(rng)-0.5f)*0.1f;v[25]=(unit(rng)-0.5f)*0.1f;
        v[26]=unit(rng)*2.0f;v[27]=unit(rng)*0.1f;
        v[32]=unit(rng)*1.2f;v[33]=unit(rng)*1.2f;v[34]=0.8f;v[35]=-0.3f;
        v[36]=unit(rng)*2.0f;v[37]=unit(rng);v[38]=unit(rng);
        v[39]=unit(rng)*0.2f;v[40]=-unit(rng)*0.2f;
        v[41]=unit(rng)*1.2f;v[42]=unit(rng)*2.0f;v[43]=(unit(rng)-0.5f)*0.2f;
        v[44]=unit(rng)*2.0f;v[45]=unit(rng);v[46]=unit(rng)*2.0f;
        for(int id=0;id<5;++id)for(int c=0;c<4;++c) {
            v[64+id*16+c]=0.1f+unit(rng)*0.5f;
            v[68+id*16+c]=(unit(rng)-0.5f)*0.2f;
            v[72+id*16+c]=(unit(rng)-0.5f)*0.2f;
            v[76+id*16+c]=(unit(rng)-0.5f)*0.1f;
        }
        int n=y*W+x;
        // Exact and adjacent threshold cases, across every mask variant.
        if(n<38*9) {
            int edge=n/38;
            float m=0.0f;
            if(edge==1)m=std::nextafter(0.01f,0.0f);
            if(edge==2)m=0.01f;
            if(edge==3)m=std::nextafter(0.01f,1.0f);
            if(edge==4)m=1.0f;
            if(edge==5)m=-0.1f;
            if(edge==6)m=1.2f;
            if(edge==7)m=0.25f;
            if(edge==8)m=0.5f;
            for(int c=0;c<4;++c)v[4+c]=m;
        }
        if(n%13==0)v[8]=0.0f;
        if(n%17==0)v[32]=v[33]=0.0f;
        if(n%19==0)v[41]=0.0f;
        if(n%23==0)v[39]=v[40]=0.0f;
        if(n%29==0)v[24]=v[25]=0.0f;
        if(n%31==0)v[0]=-0.0f;
        if(n%37==0)v[3]=-0.0f;
        if(n%41==0)v[3]=std::numeric_limits<float>::denorm_min();
        if(n%43==0)v[3]=1.5f;
        // Constant face samples hit the strict retouch threshold from both sides.
        if(n<5) {
            const float edge[5]={0.0f,std::nextafter(0.001f,0.0f),0.001f,std::nextafter(0.001f,1.0f),1.0f};
            v[80]=edge[n];v[84]=v[88]=v[92]=0.0f;
        }
        // Inactive retouch still clamps RGB; texture values deliberately span [0,1].
        if(n==0) {v[64]=-0.2f;v[65]=1.2f;for(int k:{68,69,72,73,76,77})v[k]=0.0f;}
        for(int k=0;k<49;++k) {
            float xx=unit(rng)*0.005f,xy=unit(rng)*0.001f,yy=unit(rng)*0.005f;
            if(n%7==0)xx=xy=yy=0.0f;
            if(n%7==1){xx=(k==24?0.02f:0.0f);yy=xx;xy=0.0f;} // equal eigenvalues
            if(n%7==2)xy=0.01f; // determinant-negative branch
            if(n%7==3){xx=(k==24?0.0001f:0.0f);yy=xx;xy=0.0f;}
            in.kernels(0,k,x,y)=xx;in.kernels(1,k,x,y)=xy;in.kernels(2,k,x,y)=yy;
        }
        if(n>=5&&n<=7) {
            // Determinant at 1 and its adjacent representable coefficient values.
            v[64]=v[65]=v[66]=1.0f;
            for(int k:{68,69,70,72,73,74,76,77,78})v[k]=0.0f;
            v[27]=1.0f;
            float yy=0.25f/255.0f;
            if(n==5)yy=std::nextafter(yy,0.0f);
            if(n==7)yy=std::nextafter(yy,1.0f);
            for(int k=0;k<49;++k) {
                in.kernels(0,k,x,y)=k==24?4.0f/255.0f:0.0f;
                in.kernels(1,k,x,y)=0.0f;
                in.kernels(2,k,x,y)=k==24?yy:0.0f;
            }
        }
        for(int k=0;k<Fields;++k)in.data(k,x,y)=v[k];
    }
    return in;
}

ss::RGBA build(int group, const Halide::Buffer<float> &d, const Halide::Buffer<float> &kernels,
               Halide::Expr x,Halide::Expr y,ss::RGBA &source) {
    using Halide::Expr;
    auto v=[&](int k)->Expr{return d(k,x,y);};
    auto pixel=[&](int k)->ss::RGBA{return {v(k),v(k+1),v(k+2),v(k+3)};};
    auto sampler=[&](int id)->ss::Sampler {
        return [&,id](Expr u,Expr w)->ss::RGBA {
            ss::RGBA out;
            for(int c=0;c<4;++c)out[c]=v(64+id*16+c)+v(68+id*16+c)*u+v(72+id*16+c)*w+v(76+id*16+c)*(u*w);
            return out;
        };
    };
    ss::UV uv{v(20),v(21)},roi{v(22),v(23)};
    ss::FacialSamples s{pixel(0),pixel(4),pixel(8),pixel(12),pixel(16)};
    // Export the callback input before applying the port, never derive copy expectations from its output.
    source=(group==0||group==4||group==5)?sampler(0)(uv[0],uv[1]):s.src;
    switch(group) {
    case 0:return ss::facial_smooth_box_blur(sampler(0),uv,v(24),v(25));
    case 1:return ss::facial_smooth_process(s,{v(32),v(33),v(34),v(35),v(36),v(37),v(38),v(39),v(40)});
    case 2:{
        // Host enum variants are selected per fixture; each branch is generated literally.
        ss::RGBA out=ss::facial_smooth_process_simple(s,v(41),v(42),ss::MaskChannel::Default);
        Expr mode=(y*W+x)%Modes;
        for(int m=1;m<Modes;++m) {
            ss::RGBA p=ss::facial_smooth_process_simple(s,v(41),v(42),static_cast<ss::MaskChannel>(m));
            for(int c=0;c<4;++c)out[c]=Halide::select(mode==m,p[c],out[c]);
        }
        return out;
    }
    case 3:return ss::facial_smooth_process_v2(s,{v(32),v(33),v(34),v(35),v(36),v(43),v(44),v(38),v(39),v(40)});
    case 4:{
        ss::HessianParams p{v(24),v(25),v(26),v(27),{},{},{}};
        for(int k=0;k<49;++k){p.gxx[k]=kernels(0,k,x,y);p.gxy[k]=kernels(1,k,x,y);p.gyy[k]=kernels(2,k,x,y);}
        return ss::hessian_blur(sampler(0),uv,p);
    }
    case 5:return ss::retouch_hessian_process(sampler(0),sampler(1),sampler(2),sampler(3),sampler(4),uv,roi,v(45),v(46),v(41));
    }
    throw std::invalid_argument("group");
}

uint32_t bits(float f) {uint32_t u;std::memcpy(&u,&f,sizeof u);return u;}
std::string quote(const std::string &s) {
    std::string o="\"";for(unsigned char c:s) {if(c=='\"'||c=='\\'){o+='\\';o+=char(c);}else if(c=='\n')o+="\\n";else if(c>=32)o+=char(c);}return o+'\"';
}
void guard_checks() {
    auto throws=[](auto fn){bool caught=false;try{fn();}catch(const std::invalid_argument &){caught=true;}if(!caught)throw std::runtime_error("missing Float32/enum guard");};
    ss::RGBA good{Halide::Expr(0.1f),Halide::Expr(0.2f),Halide::Expr(0.3f),Halide::Expr(0.4f)};
    throws([&]{ss::f32(Halide::Expr(1));});
    throws([&]{ss::f32(Halide::cast<double>(1.0f));});
    throws([&]{ss::f32(Halide::Internal::Broadcast::make(Halide::Expr(1.0f),4));});
    throws([&]{ss::f32(Halide::Expr());});
    throws([&]{ss::mask_weight(good,static_cast<ss::MaskChannel>(999));});
    throws([&]{ss::source_color(static_cast<ss::SourceMode>(999),good,good);});
    throws([&]{ss::sample([&](Halide::Expr,Halide::Expr){auto bad=good;bad[3]=Halide::Expr(1);return bad;},0.0f,0.0f);});
    throws([&]{ss::sample(ss::Sampler{},0.0f,0.0f);});
    // All supplied source modes preserve the selected expression itself.
    ss::RGBA framebuffer{Halide::Expr(0.9f),Halide::Expr(0.8f),Halide::Expr(0.7f),Halide::Expr(0.6f)};
    for(auto mode:{ss::SourceMode::Texture,ss::SourceMode::FramebufferFetchAdreno,ss::SourceMode::FramebufferFetchMali}) {
        auto selected=ss::source_color(mode,good,framebuffer);
        const auto &expected=mode==ss::SourceMode::Texture?good:framebuffer;
        for(int c=0;c<4;++c)if(!selected[c].same_as(expected[c]))throw std::runtime_error("source selection changed Expr");
    }
}

int main(int argc,char **argv) {
    std::string backend="cpu";
    if(argc==3&&std::string(argv[1])=="--backend")backend=argv[2];
    else if(argc==2)backend=argv[1];
    else if(argc!=1){std::cerr<<"usage: smooth_contract [--backend] cpu|cuda|opencl\n";return 2;}
    if(backend!="cpu"&&backend!="cuda"&&backend!="opencl"){std::cerr<<"invalid backend\n";return 2;}
    const char *names[]={"FacialSmoothBoxBlur","FacialSmoothProcess","FacialSmoothProcessSimple","FacialSmoothProcessV2","HessianBlur","RetouchHessianProcess"};
    Inputs in=fixtures();bool all=true;
    std::cout<<"{\"backend\":"<<quote(backend)<<",\"fixture_pixels_per_group\":"<<W*H<<",\"tolerance\":5e-5,\"groups\":[";
    for(int group=0;group<6;++group) {
        bool pass=true;size_t failures=0,copies=0,input_checks=0,input_failures=0,input_bit_differences=0;
        float maxerr=0.0f,input_maxerr=0.0f;std::string error;
        try {
            guard_checks();
            Halide::Target target=Halide::get_host_target();target.set_feature(Halide::Target::StrictFloat);
            if(backend=="cuda")target.set_feature(Halide::Target::CUDA);
            if(backend=="opencl")target.set_feature(Halide::Target::OpenCL);
            Halide::Var x("x"),y("y"),c("c"),xo("xo"),yo("yo"),xi("xi"),yi("yi");
            ss::RGBA source;
            ss::RGBA p=build(group,in.data,in.kernels,x,y,source);
            std::vector<Halide::Expr> exports(p.begin(),p.end());
            exports.insert(exports.end(),source.begin(),source.end());
            Halide::Func out("smooth_result");out(x,y,c)=Halide::mux(c,exports);
            out.bound(c,0,8).reorder(c,x,y).unroll(c);
            if(backend=="cpu")out.vectorize(x,8,Halide::TailStrategy::GuardWithIf).parallel(y);
            else out.gpu_tile(x,y,xo,yo,xi,yi,8,8,Halide::TailStrategy::GuardWithIf);
            Halide::Buffer<float> result(W,H,8);out.realize(result,target);result.copy_to_host();
            for(int py=0;py<H;++py)for(int px=0;px<W;++px) {
                oracle::Fixture f;for(int k=0;k<Fields;++k)f.v[k]=in.data(k,px,py);
                if(group==4)for(int j=0;j<3;++j)for(int k=0;k<49;++k)f.v[109+j*49+k]=in.kernels(j,k,px,py);
                F expected;
                switch(group) {
                case 0:expected=oracle::box(f);break; case 1:expected=oracle::process(f);break;
                case 2:expected=oracle::simple(f,(py*W+px)%Modes);break; case 3:expected=oracle::v2(f);break;
                case 4:expected=oracle::hessian(f);break;default:expected=oracle::retouch(f);break;
                }
                F input_expected=(group==0||group==4||group==5)?f.texture(0,f.v[20],f.v[21]):f.pixel(0);
                for(int ch=0;ch<4;++ch) {
                    float input=result(px,py,4+ch),input_ref=input_expected[ch];
                    float input_error=std::abs(input-input_ref);++input_checks;
                    if(std::isfinite(input_error))input_maxerr=std::max(input_maxerr,input_error);
                    input_bit_differences+=bits(input)!=bits(input_ref);
                    if(!std::isfinite(input)||!std::isfinite(input_ref)||input_error>Tolerance) {
                        ++input_failures;++failures;
                        if(error.empty())error="independent exported input sample differs from CPU oracle";
                    }
                    float actual=result(px,py,ch),ref=expected[ch];
                    bool copy=ch==3;
                    if(ch<3&&(group==1||group==3)) {
                        float alpha=std::max(std::max(f.v[33]*f.v[4],f.v[32]*f.v[6]),0.0f);
                        copy=!(alpha*f.v[8]>0.0f);
                    }
                    if(ch<3&&group==2)copy=!(oracle::mask(f.pixel(4),(py*W+px)%Modes)>0.01f);
                    float e=std::abs(actual-ref);if(std::isfinite(e))maxerr=std::max(maxerr,e);
                    float copy_ref=group==4?ref:input;
                    bool ok=std::isfinite(actual)&&std::isfinite(ref)&&e<=Tolerance&&(!copy||bits(actual)==bits(copy_ref));
                    if(copy)++copies;
                    if(!ok) {++failures;if(error.empty()) {std::ostringstream s;s<<"fixture ("<<px<<","<<py<<") channel "<<ch<<" actual="<<actual<<" reference="<<ref;error=s.str();}}
                }
            }
            pass=failures==0;
        } catch(const std::exception &e) {pass=false;error=e.what();}
        all=all&&pass;if(group)std::cout<<",";
        std::cout<<"{\"name\":"<<quote(names[group])<<",\"status\":"<<quote(pass?"PASS":"FAIL")
            <<",\"failed_channels\":"<<failures<<",\"exact_copy_checks\":"<<copies<<",\"max_abs_error\":"<<maxerr
            <<",\"input_sample_checks\":"<<input_checks<<",\"input_sample_failures\":"<<input_failures
            <<",\"input_sample_max_abs_error\":"<<input_maxerr<<",\"input_cpu_bit_differences\":"<<input_bit_differences
            <<",\"error\":"<<quote(error)<<"}";
    }
    std::cout<<"],\"status\":"<<quote(all?"PASS":"FAIL")<<",\"live_framebuffer_fetch_tested\":false}\n";
    return all?0:1;
}
