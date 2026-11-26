#include "../generator/graph/skin_texture.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>

namespace t=pixelmaster::graph::skin_texture;
using F4=std::array<float,4>;
using F2=std::array<float,2>;
using FS=std::function<F4(F2)>;
static float add(float a,float b){volatile float r=a+b;return r;}
static float sub(float a,float b){volatile float r=a-b;return r;}
static float mul(float a,float b){volatile float r=a*b;return r;}
static float divf(float a,float b){volatile float r=a/b;return r;}
static float clampf(float a,float lo,float hi){return std::min(std::max(a,lo),hi);}
static uint32_t bits(float f){uint32_t u;std::memcpy(&u,&f,4);return u;}
// Independent source-order scalar implementation; never calls the Expr math helpers.
static float mask_weight(F4 v,int mode){
    if(mode==0)return v[0];
    if(mode<=4)return v[mode-1];
    static const int pairs[6][2]={{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
    static const int triples[4][3]={{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
    float r=0;
    if(mode<=10){auto p=pairs[mode-5];r=add(v[p[0]],v[p[1]]);}
    else if(mode<=14){auto p=triples[mode-11];r=add(add(v[p[0]],v[p[1]]),v[p[2]]);}
    else if(mode==15)r=add(add(add(v[0],v[1]),v[2]),v[3]);
    else if(mode<=21){auto p=pairs[mode-16];r=std::min(v[p[0]],v[p[1]]);}
    else if(mode<=27){auto p=pairs[mode-22];r=std::max(v[p[0]],v[p[1]]);}
    else if(mode<=35){int j=(mode-28)%4;auto p=triples[j];
        if(mode<=31 || mode==32)r=std::min(v[p[0]],std::min(v[p[1]],v[p[2]]));
        else r=std::max(v[p[0]],std::max(v[p[1]],v[p[2]]));}
    else if(mode==36)r=std::min(std::min(v[0],v[1]),std::min(v[2],v[3]));
    else if(mode==37)r=std::max(std::max(v[0],v[1]),std::max(v[2],v[3]));
    else throw std::invalid_argument("oracle mode");
    return clampf(r,0,1);
}
static F4 scalar_guide(const FS& tex,F2 uv,float smoothing,F2 offset,int n,float rcp){
    F4 mean{},corr{};F2 base;
    for(int c=0;c<2;++c)base[c]=sub(uv[c],mul(mul(offset[c],0.5f),float(n-1)));
    for(int j=0;j<n;++j)for(int i=0;i<n;++i){
        F2 q{add(base[0],mul(offset[0],float(i))),add(base[1],mul(offset[1],float(j)))};
        auto v=tex(q);
        for(int c=0;c<4;++c){mean[c]=add(mean[c],v[c]);corr[c]=add(corr[c],mul(v[3],v[c]));}
    }
    F4 variance;
    for(int c=0;c<4;++c){mean[c]=mul(mean[c],rcp);corr[c]=mul(corr[c],rcp);}
    for(int c=0;c<4;++c)variance[c]=sub(corr[c],mul(mean[3],mean[c]));
    float eps=mul(smoothing,smoothing);
    float alpha=std::max(0.f,divf(variance[3],add(variance[3],eps)));
    F4 out;for(int c=0;c<3;++c)out[c]=sub(mean[c],mul(alpha,mean[c]));out[3]=alpha;return out;
}
static F4 scalar_box(const FS& tex,F2 uv,F2 offset){
    F4 v=tex({sub(uv[0],offset[0]),sub(uv[1],offset[1])});
    for(auto sign:std::array<std::array<int,2>,3>{{{{1,-1}},{{-1,1}},{{1,1}}}}){
        auto q=tex({sign[0]>0?add(uv[0],offset[0]):sub(uv[0],offset[0]),
                    sign[1]>0?add(uv[1],offset[1]):sub(uv[1],offset[1])});
        for(int c=0;c<4;++c)v[c]=add(v[c],q[c]);
    }
    for(float& e:v)e=mul(0.25f,e);return v;
}
struct Uniforms{float degree,sharpen;F2 offset;float factor,hi,lo;};
static F4 scalar_process(F4 src,const FS& guide,const FS& mean,F2 uv,Uniforms u,
                         float weight,bool masked){
    if(masked && !(weight>0.f))return src;
    auto gb=guide(uv);auto out=src;
    float degree=masked?mul(u.degree,weight):u.degree;
    for(int c=0;c<3;++c){float ref=add(mul(gb[3],src[c]),gb[c]);
        out[c]=add(mul(src[c],sub(1.f,degree)),mul(ref,degree));}
    if(u.sharpen>0.f){auto mb=scalar_box(mean,uv,u.offset);
        float scale=masked?mul(mul(u.sharpen,weight),u.factor):mul(u.sharpen,u.factor);
        for(int c=0;c<3;++c){float diff=mul(scale,sub(out[c],mb[c]));
            diff=clampf(diff,u.lo,u.hi);out[c]=add(out[c],diff);}}
    return out;
}
struct Counts{uint64_t checks=0,errors=0,alpha_errors=0;double max_error=0;std::string exception;};
static void compare(Counts& c,float actual,float expected,bool exact=false,bool source_alpha=false){
    ++c.checks;double error=std::abs(double(actual)-double(expected));
    if(std::isfinite(error))c.max_error=std::max(c.max_error,error);
    bool ok=exact?bits(actual)==bits(expected):(std::isfinite(actual)&&std::isfinite(expected)&&error<=5e-5);
    if(!ok){++c.errors;if(source_alpha)++c.alpha_errors;}
}
// The contract supplies this affine sampler explicitly. It is a fixture, not a recovered filter.
static FS scalar_sampler(F4 seed){return [seed](F2 uv){F4 v;for(int c=0;c<4;++c)
    v[c]=add(add(seed[c],mul(uv[0],0.03125f*float(c+1))),mul(uv[1],-0.015625f*float(c+1)));return v;};}
static t::Sampler expr_sampler(Halide::Buffer<float> data,Halide::Expr x,int slot){
    return [data,x,slot](const t::Vec2& uv){t::Vec4 v;
        for(int c=0;c<4;++c)v[c]=Halide::strict_float((data(x,slot+c)+uv[0]*(0.03125f*float(c+1)))+uv[1]*(-0.015625f*float(c+1)));
        return v;};
}
static t::Vec4 choose_masks(t::Vec4 mask,Halide::Expr mode){
    Halide::Expr weight=t::get_mask_weight(mask,t::MaskChannel::Default);
    for(int m=1;m<=37;++m)weight=Halide::select(mode==m,t::get_mask_weight(mask,t::MaskChannel(m)),weight);
    return {weight,weight,weight,weight};
}
static Halide::Buffer<float> realize(t::Vec4 out,Halide::Var x,Halide::Target target,int n){
    Halide::Var c("channel"),xo,xi;
    Halide::Func f;f(x,c)=Halide::mux(c,{out[0],out[1],out[2],out[3]});
    if(target.has_gpu_feature())f.bound(c,0,4).unroll(c).gpu_tile(x,xo,xi,64,Halide::TailStrategy::GuardWithIf);
    else f.bound(c,0,4).unroll(c).vectorize(x,8,Halide::TailStrategy::GuardWithIf);
    Halide::Buffer<float> result(n,4);f.realize(result,target);result.copy_to_host();return result;
}
static int invalid_inputs(){
    int failures=0;
    auto reject=[&](auto fn){try{fn();++failures;}catch(const std::invalid_argument&){} };
    t::Vec4 v{0.f,0.f,0.f,0.f};t::Vec2 uv{0.f,0.f};
    reject([&]{t::get_mask_weight(v,t::MaskChannel(-1));});
    reject([&]{t::get_extra_mask_weight(v,t::MaskChannel(38));});
    reject([&]{auto w=v;w[0]=Halide::cast<double>(1);t::get_mask_weight(w,t::MaskChannel::R);});
    reject([&]{auto w=v;w[1]=Halide::Expr();t::get_mask_weight(w,t::MaskChannel::R);});
    reject([&]{t::f32(Halide::cast(Halide::Float(32,4),Halide::Internal::Ramp::make(0,1,4)));});
    reject([&]{t::f32(Halide::Expr(1));});
    reject([&]{t::f32(Halide::cast(Halide::Float(16),1.f));});
    reject([&]{t::f32(Halide::Expr(true));});
    reject([&]{t::Source s;s.framebuffer=t::Framebuffer(3);t::source_color(s,uv);});
    reject([&]{t::sample({},uv);});
    reject([&]{t::Sampler s=[](const t::Vec2&){return t::Vec4{0,0,0,0};};t::sample(s,uv);});
    reject([&]{t::guide([](const t::Vec2&){return t::Vec4{0.f,0.f,0.f,0.f};},uv,0.1f,uv,INT32_MIN,1.f);});
    return failures;
}
int main(int argc,char** argv){
    std::string backend;
    if(argc==3 && std::string(argv[1])=="--backend")backend=argv[2];
    if(backend!="cpu" && backend!="cuda" && backend!="opencl"){
        std::cout<<"{\"status\":\"INVALID_ARGUMENT\",\"error_count\":1,\"usage\":\"--backend cpu|cuda|opencl\"}\n";return 2;}
    Halide::Target target=Halide::get_host_target();target.set_feature(Halide::Target::StrictFloat);
    if(backend=="cuda")target.set_feature(Halide::Target::CUDA);
    if(backend=="opencl")target.set_feature(Halide::Target::OpenCL);
    constexpr int N=4096,Slots=41;
    Halide::Buffer<float> data(N,Slots);std::mt19937 rng(107);
    std::uniform_real_distribution<float> random(-0.5f,1.5f);
    for(int x=0;x<N;++x){for(int s=0;s<Slots;++s)data(x,s)=random(rng);
        data(x,24)=float(x%38);data(x,25)=float((x/38)%38);
        data(x,26)=0.1f+std::abs(random(rng)); // guide epsilon avoids an undefined 0/0 fixture.
        data(x,27)=(x%7==0)?0.f:((x%7==1)?std::nextafter(0.f,1.f):random(rng));
        data(x,28)=(x%9==0)?-0.f:random(rng);
        data(x,29)=-0.25f;data(x,30)=0.25f;
        data(x,31)=0.03125f;data(x,32)=-0.0625f;
        data(x,33)=float(x%3);data(x,34)=random(rng);data(x,35)=random(rng);
        data(x,36)=random(rng);data(x,37)=random(rng);
        if(x<38*38){ // Every ordered pair is present, including Default and source MAX_RGB.
            data(x,24)=float(x%38);data(x,25)=float(x/38);
        }
        if(x%16==0)for(int c=0;c<4;++c){data(x,12+c)=0.f;data(x,16+c)=0.f;}
        if(x%16==1)for(int c=0;c<4;++c){data(x,12+c)=-0.25f;data(x,16+c)=-0.25f;}
        if(x%16==2)for(int c=0;c<4;++c){data(x,12+c)=0.5f;data(x,16+c)=0.5f;}
        if(x%16==3)for(int c=0;c<4;++c){data(x,12+c)=1.f;data(x,16+c)=1.f;}
        data(x,3)=(x%11==0)?-0.f:data(x,3);
        // Adjacent representable weights, signed zero, and exact sum/min/max ties.
        if(x>=1444 && x<1452){
            static const float gates[]={-0.f,0.f,-0.000001f,0.000001f,0.5f,1.f,1.000001f,-0.5f};
            data(x,24)=1.f;data(x,25)=1.f;data(x,12)=gates[x-1444];data(x,16)=1.f;
            data(x,27)=0.f;data(x,28)=1.f;
        }
        if(x>=1452 && x<1455){
            data(x,24)=5.f;data(x,25)=37.f;
            data(x,12)=0.5f;data(x,13)=x==1452?std::nextafter(0.5f,0.f):(x==1453?0.5f:std::nextafter(0.5f,1.f));
            for(int c=0;c<4;++c)data(x,16+c)=1.f;
        }
        if(x==1455 || x==1456){
            data(x,33)=1.f;data(x,27)=0.f;data(x,28)=1.f;
            for(int c=0;c<3;++c){data(x,20+c)=x==1455?4.f:-4.f;data(x,4+c)=0.f;}
            data(x,7)=1.f;data(x,24)=1.f;data(x,25)=1.f;data(x,12)=1.f;data(x,16)=1.f;
        }
    }
    Halide::Var x("sample");t::Vec2 uv{data(x,34),data(x,35)};
    t::ProcessUniforms u{data(x,28),data(x,27),{data(x,31),data(x,32)},data(x,36),data(x,30),data(x,29)};
    auto srcsample=expr_sampler(data,x,0),gb=expr_sampler(data,x,4),mb=expr_sampler(data,x,8);
    auto rawmask=[&](int slot)->t::Sampler{return [&,slot](const t::Vec2&){return t::Vec4{data(x,slot),data(x,slot+1),data(x,slot+2),data(x,slot+3)};};};
    auto mask=rawmask(12),extra=rawmask(16);
    t::Sampler selected_mask=[&](const t::Vec2& q){return choose_masks(mask(q),Halide::cast<int>(data(x,24)));};
    t::Sampler selected_extra=[&](const t::Vec2& q){return choose_masks(extra(q),Halide::cast<int>(data(x,25)));};
    t::Vec4 adreno{data(x,20),data(x,21),data(x,22),data(x,23)};
    t::Vec4 mali{data(x,37),data(x,38),data(x,39),data(x,40)};
    // Compile flags are host choices; selection here combines three independently built source paths.
    t::Source src{srcsample,adreno,mali,t::Framebuffer::Texture};
    Counts counts[4], input_samples;int validation_errors=invalid_inputs();
    t::Vec4 actual_source;
    const auto sampled_source=srcsample(uv);
    for(int c=0;c<4;++c) actual_source[c]=Halide::select(data(x,33)==0.f,sampled_source[c],data(x,33)==1.f,adreno[c],mali[c]);
    const auto backend_input=realize(actual_source,x,target,N);
    for(int i=0;i<N;++i) {
        F2 q{data(i,34),data(i,35)};
        F4 seed{data(i,0),data(i,1),data(i,2),data(i,3)};
        F4 expected_input=data(i,33)==0.f?scalar_sampler(seed)(q):F4{};
        if(data(i,33)!=0.f) for(int c=0;c<4;++c) expected_input[c]=data(i,(data(i,33)==1.f?20:37)+c);
        for(int c=0;c<4;++c) compare(input_samples,backend_input(i,c),expected_input[c]);
    }
    const char* names[]={"guide","normal","mask","two_mask"};
    for(int api=0;api<4;++api){try{
        t::Vec4 expression;
        if(api==0)expression=t::guide(srcsample,uv,data(x,26),u.sharpen_coord_offset,3,1.f/9.f);
        else {
            std::array<t::Vec4,3> paths;
            for(int fb=0;fb<3;++fb){src.framebuffer=t::Framebuffer(fb);
                if(api==1)paths[fb]=t::process_normal(src,gb,mb,uv,u);
                if(api==2)paths[fb]=t::process_with_mask(src,gb,mb,selected_mask,uv,u,t::MaskChannel::R);
                if(api==3)paths[fb]=t::process_with_two_mask(src,gb,mb,selected_mask,selected_extra,uv,u,t::MaskChannel::R,t::MaskChannel::R);
            }
            for(int c=0;c<4;++c)expression[c]=Halide::select(data(x,33)==0.f,paths[0][c],data(x,33)==1.f,paths[1][c],paths[2][c]);
        }
        auto result=realize(expression,x,target,N);
        for(int i=0;i<N;++i){auto get=[&](int slot){return F4{data(i,slot),data(i,slot+1),data(i,slot+2),data(i,slot+3)};};
            F2 q{data(i,34),data(i,35)},offset{data(i,31),data(i,32)};
            auto st=scalar_sampler(get(0)),guide=scalar_sampler(get(4)),mean=scalar_sampler(get(8));
            F4 source=data(i,33)==0.f?st(q):(data(i,33)==1.f?get(20):get(37));
            Uniforms un{data(i,28),data(i,27),offset,data(i,36),data(i,30),data(i,29)};
            float w=mask_weight(get(12),int(data(i,24))),e=mask_weight(get(16),int(data(i,25)));
            F4 expected=api==0?scalar_guide(st,q,data(i,26),offset,3,1.f/9.f):
                scalar_process(source,guide,mean,q,un,api==3?mul(w,e):w,api>=2);
            const bool bypass=api>=2 && !((api==3?mul(w,e):w)>0.f);
            for(int c=0;c<4;++c) {
                compare(counts[api],result(i,c),expected[c]);
                if(api!=0&&(c==3||bypass)) compare(counts[api],result(i,c),backend_input(i,c),true,c==3);
            }
        }
        if(api==0){ // Uniform loop boundaries, zero kernel, and exact variance-zero alpha.
            for(int n:{-1,0,1,2,5}){
                auto constant=[](const t::Vec2&){return t::Vec4{0.25f,0.5f,0.75f,0.5f};};
                auto r=realize(t::guide(constant,{0.f,0.f},0.25f,{0.03125f,0.0625f},n,n>0?1.f/float(n*n):1.f),x,target,8);
                FS cs=[](F2){return F4{0.25f,0.5f,0.75f,0.5f};};
                auto expected=scalar_guide(cs,{0,0},0.25f,{0.03125f,0.0625f},n,n>0?1.f/float(n*n):1.f);
                for(int c=0;c<4;++c)compare(counts[api],r(0,c),expected[c]);
            }
        }
    }catch(const Halide::Error& e){++counts[api].errors;counts[api].exception=e.what();}
     catch(const std::exception& e){++counts[api].errors;counts[api].exception=e.what();}}
    // Test each mask helper directly, independently of process math, at exact ties and sum cutoffs.
    Counts masks;
    try{for(int mode=0;mode<38;++mode){auto m=mask(uv);auto w=t::get_mask_weight(m,t::MaskChannel(mode));
        auto e=t::get_extra_mask_weight(m,t::MaskChannel(mode));
        auto r=realize({w,e,w,e},x,target,N);
        for(int i=0;i<N;++i){F4 v{data(i,12),data(i,13),data(i,14),data(i,15)};
            compare(masks,r(i,0),mask_weight(v,mode));compare(masks,r(i,1),mask_weight(v,mode));}
    }}catch(const Halide::Error& e){++masks.errors;masks.exception=e.what();}
      catch(const std::exception& e){++masks.errors;masks.exception=e.what();}
    uint64_t errors=validation_errors+masks.errors+input_samples.errors;for(auto& c:counts)errors+=c.errors;
    // Exception strings stay out of JSON to avoid escaping ambiguity; detailed diagnostics go to stderr.
    std::cout<<"{\"backend\":\""<<backend<<"\",\"status\":\""<<(errors?"FAIL":"PASS")
             <<"\",\"error_count\":"<<errors<<",\"computed_tolerance\":0.00005,\"random_pixels_per_api\":4096,\"ordered_mask_pairs\":1444,\"gpu_tile\":"<<(backend=="cpu"?0:64)
             <<",\"validation_errors\":"<<validation_errors<<",\"mask_helper_errors\":"<<masks.errors
             <<",\"independent_input_sample_checks\":"<<input_samples.checks<<",\"independent_input_sample_errors\":"<<input_samples.errors<<",\"apis\":{";
    for(int api=0;api<4;++api){if(api)std::cout<<',';auto& c=counts[api];
        std::cout<<'"'<<names[api]<<"\":{\"checks\":"<<c.checks<<",\"error_count\":"<<c.errors<<",\"source_alpha_bit_errors\":"<<c.alpha_errors<<",\"max_computed_error\":"<<c.max_error<<'}';
        if(!c.exception.empty())std::cerr<<names[api]<<": "<<c.exception<<'\n';}
    if(!masks.exception.empty())std::cerr<<"masks: "<<masks.exception<<'\n';
    std::cout<<"}}\n";return errors?1:0;
}
