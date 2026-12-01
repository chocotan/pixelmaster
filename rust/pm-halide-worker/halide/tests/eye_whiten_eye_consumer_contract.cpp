#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/eye_whiten_affine.h"
#include "../generator/graph/eye_whiten_warp.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace ea = pixelmaster::graph::eye_whiten_affine;
namespace ew = pixelmaster::graph::eye_whiten;
using namespace Halide;
using Matrix = std::array<double, 6>;
constexpr int width = 512, height = 384, ow = 19, oh = 13;

static uint32_t bits(float v) { uint32_t r; std::memcpy(&r, &v, 4); return r; }
static float from_bits(uint32_t v) { float r; std::memcpy(&r, &v, 4); return r; }
static float add(float a, float b) { return _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static float sub(float a, float b) { return _mm_cvtss_f32(_mm_sub_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static float mul(float a, float b) { return _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static double dm(double a, double b) { return _mm_cvtsd_f64(_mm_mul_sd(_mm_set_sd(a), _mm_set_sd(b))); }
static double da(double a, double b) { return _mm_cvtsd_f64(_mm_add_sd(_mm_set_sd(a), _mm_set_sd(b))); }
static double ds(double a, double b) { return _mm_cvtsd_f64(_mm_sub_sd(_mm_set_sd(a), _mm_set_sd(b))); }
static double dd(double a, double b) { return _mm_cvtsd_f64(_mm_div_sd(_mm_set_sd(a), _mm_set_sd(b))); }
static int byte(float v) { return std::clamp(_mm_cvtss_si32(_mm_set_ss(v)), 0, 255); }
// Independent source-shaped oracle. No house helper is used on the expected side.
static std::array<float,2> deltas(int b, int t1, int t2, int m1, int m2, int g) {
  const int a = std::min(m1,g), z = std::min(m2,g);
  const float v1 = mul(float(t1*a+b*(255-a)), from_bits(0x3b808081));
  const int i = _mm_cvttss_si32(_mm_set_ss(v1));
  const float v2 = mul(float(t2*z+i*(255-z)), from_bits(0x3b808081));
  return {sub(v1,float(b)), sub(v2,float(i))};
}
static float degree(float d, float g) {
  return g == 1.f ? add(d,0.f) : g == -1.f ? sub(0.f,d) : add(mul(d,g),0.f);
}
static float field(float e) {
  const float argument = mul(mul(mul(e,e),1.f/256.f),-1.f);
  return float(std::exp(double(argument))); // Target-library qualification, not original WinCRT expf parity.
}
static Matrix inverse(const Matrix &m) {
  const double det = ds(dm(m[0],m[4]),dm(m[1],m[3]));
  const double r = det != 0 ? dd(1.,det) : 0.;
  Matrix a{dm(m[4],r),dm(m[1],-r),0,dm(m[3],-r),dm(m[0],r),0};
  a[2] = ds(dm(-a[0],m[2]),dm(a[1],m[5]));
  a[5] = ds(dm(-a[3],m[2]),dm(a[4],m[5]));
  return a;
}
static std::array<int32_t,2> axis(const Matrix &m, int p, bool column) {
  std::array<int32_t,2> r{};
  for (int k=0;k<2;++k) {
    const double v = column ? dm(m[k*3],double(p)) : da(dm(m[k*3+1],double(p)),m[k*3+2]);
    r[k] = _mm_cvtsd_si32(_mm_set_sd(dm(v,1024.)));
  }
  return r;
}
static std::array<int,3> coordinates(std::array<int32_t,2> a, std::array<int32_t,2> b) {
  const auto v = _mm_add_epi32(_mm_add_epi32(_mm_set_epi32(0,0,a[1],a[0]),
                                           _mm_set_epi32(0,0,b[1],b[0])),_mm_set1_epi32(16));
  const auto i = _mm_packs_epi32(_mm_srai_epi32(v,10),_mm_setzero_si128());
  const auto p = _mm_and_si128(_mm_srli_epi32(v,5),_mm_set1_epi32(31));
  return {int(int16_t(_mm_extract_epi16(i,0))),int(int16_t(_mm_extract_epi16(i,1))),
          _mm_cvtsi128_si32(p) | (_mm_cvtsi128_si32(_mm_srli_si128(p,4))<<5)};
}
static std::array<float,4> weights(int p) {
  const float x = mul(float(p&31),1.f/32.f), y = mul(float(p>>5),1.f/32.f);
  return {mul(sub(1.f,y),sub(1.f,x)),mul(sub(1.f,y),x),mul(y,sub(1.f,x)),mul(y,x)};
}
static int sample_byte(const std::array<int,4> &p, int phase) {
  const auto w = weights(phase);
  std::array<int,4> iw{}; int sum=0;
  for (int k=0;k<4;++k) { iw[k]=std::clamp(_mm_cvtss_si32(_mm_set_ss(mul(w[k],32768.f))),-32768,32767); sum+=iw[k]; }
  if (sum != 32768) { assert(phase==0 && sum==32767); ++iw[3]; }
  int value=16384;
  for (int k=0;k<4;++k) value+=p[k]*iw[k];
  return std::clamp(value>>15,0,255);
}
static float sample_float(const std::array<float,4> &p, int phase) {
  const auto w=weights(phase);
  return add(mul(p[3],w[3]),add(mul(p[2],w[2]),add(mul(p[0],w[0]),mul(p[1],w[1]))));
}
static float gate(float c) { return _mm_comigt_ss(_mm_set_ss(c),_mm_set_ss(from_bits(0x3f7fbe77))) ? 1.f : 0.f; }
static void self_checks() {
  assert(byte(100.5f)==100 && byte(101.5f)==102);
  assert(deltas(100,200,50,128,128,255)[0]==50.1960906982421875f);
  assert(bits(deltas(100,200,50,0,0,0)[0])==bits(0.00000762939453125f));
  const auto d=deltas(100,200,50,128,128,255);
  assert(d[1]==-50.196075439453125f);
  assert(bits(field(0.f))==bits(1.f) && field(16.f)==float(std::exp(-1.)));
  assert(sample_byte({10,20,30,40},528)==25);
  assert(sample_float({0,1,2,3},528)==1.5f);
  assert(gate(1.f)==1.f && gate(31.f/32.f)==0.f && gate(from_bits(0x3f7fbe77))==0.f);
  assert(coordinates({0,0},{-16,16})==(std::array<int,3>{0,0,32}));
  assert(byte(add(mul(add(20.f,30.f),1.f),mul(7.f,0.f)))==50);
}
struct Fixture { const char *name; float g1,g2; Matrix forward; bool compatible; int original_channels; };
static const std::array<Fixture,14> fixtures{{
  {"zero_identity_crop3",0,0,{1,0,0,0,1,0},true,3},
  {"zero_identity_crop4",0,0,{1,0,0,0,1,0},true,4},
  {"first_half_only",.5f,0,{1,0,0,0,1,0},false,4},
  {"second_half_only",0,.5f,{1,0,0,0,1,0},false,3},
  {"both_unit",1,1,{1,0,0,0,1,0},false,4},
  {"negative_half",-.5f,.5f,{1,0,2.5,0,1,-1.25},false,3},
  {"unit_negative",1,-1,{2,0,.25,0,2,-.5},false,4},
  {"scale_down",.5f,1,{.5,0,0,0,.5,0},false,3},
  {"shear",-.5f,1,{1,.25,-.5,-.125,1,.75},false,4},
  {"partial_border",1,.5f,{1,0,1./32,0,1,1./32},false,3},
  {"zero_warp_compatible",0,0,{1,.25,2.5,-.125,1,-1.25},true,4},
  {"outside",1,1,{1,0,600,0,1,500},false,4},
  {"asymmetry_first_fixed",.5f,1,{1,0,0,0,1,0},false,4},
  {"zero_separate_originals",0,0,{1,0,0,0,1,0},false,4}
}};
struct Counts {
  size_t f32=0,u8=0,axes=0,maps=0,accepted=0,rejected=0,partial=0,zero=0,identity=0,alpha=0;
  size_t lambda1=0,lambda2=0,truncation=0,minimum=0,separate=0;
};
static void check(bool ok,const char *stage,int fixture,int x,int y,int c=-1) {
  if (!ok) { std::cerr<<"mismatch stage="<<stage<<" fixture="<<fixture<<" xy="<<x<<','<<y<<" c="<<c<<'\n';
    throw std::runtime_error("numeric eye consumer differs from independent oracle"); }
}
static void contract(const Target &target,const std::string &backend) {
  Buffer<uint8_t> b(width,height,3),t1(width,height,3),t2(width,height,3),masks(width,height,3);
  Buffer<uint8_t> compensation(ow,oh,3),original(ow,oh,4);
  for (int y=0;y<height;++y) for (int x=0;x<width;++x) {
    const int n=x*73+y*173;
    const std::array<int,8> mask_values{0,1,64,127,128,200,254,255};
    for(int c=0;c<3;++c) {
      b(x,y,c)=uint8_t(n+c*97+31); t1(x,y,c)=uint8_t(n*3+c*53+109); t2(x,y,c)=uint8_t(n*7+c*139+13);
      masks(x,y,c)=uint8_t(mask_values[(x+y*3+c*2)%8]);
    }
  }
  // Hardcoded source witnesses: zero-mask reciprocal residue, sequential truncation, and field-route asymmetry.
  for(int c=0;c<3;++c) {
    b(0,0,c)=100; t1(0,0,c)=200; t2(0,0,c)=50;
    b(1,0,c)=100; t1(1,0,c)=200; t2(1,0,c)=50;
    b(2,0,c)=96; t1(2,0,c)=128; t2(2,0,c)=64;
  }
  masks(0,0,0)=masks(0,0,1)=masks(0,0,2)=0;
  masks(1,0,0)=masks(1,0,1)=128; masks(1,0,2)=255;
  masks(2,0,0)=masks(2,0,1)=masks(2,0,2)=255;
  b.set_host_dirty(); t1.set_host_dirty(); t2.set_host_dirty(); masks.set_host_dirty();
  ImageParam columns(Int(32),2),rows(Int(32),2);
  Param<float> g1,g2;
  Var x,y,c;
  Func raw1("eye_consumer_raw1"),raw2("eye_consumer_raw2"),e1("eye_consumer_e1"),e2("eye_consumer_e2");
  Func color("eye_consumer_color"),prepared("eye_consumer_prepared4"),baseline("eye_consumer_baseline");
  Func warped_field("eye_consumer_warped_field"),wb("eye_consumer_wb"),wc("eye_consumer_wc");
  Func residual("eye_consumer_residual"),coverage("eye_consumer_coverage"),map("eye_consumer_map"),output("eye_consumer_output4");
  ew::Color B,T1,T2,E1,E2;
  for(int k=0;k<3;++k) { B[k]=b(x,y,k); T1[k]=t1(x,y,k); T2[k]=t2(x,y,k); }
  const auto d=ew::masked_deltas(B,T1,T2,masks(x,y,0),masks(x,y,1),masks(x,y,2));
  raw1(x,y,c)=mux(c,std::vector<Expr>(d[0].begin(),d[0].end()));
  raw2(x,y,c)=mux(c,std::vector<Expr>(d[1].begin(),d[1].end()));
  ew::Color D1,D2;
  for(int k=0;k<3;++k) { D1[k]=raw1(x,y,k); D2[k]=raw2(x,y,k); }
  const auto a1=ew::evaluate_degree_baseline_nearest_even(D1,g1),a2=ew::evaluate_degree_baseline_nearest_even(D2,g2);
  e1(x,y,c)=mux(c,std::vector<Expr>(a1.begin(),a1.end()));
  e2(x,y,c)=mux(c,std::vector<Expr>(a2.begin(),a2.end()));
  for(int k=0;k<3;++k) { E1[k]=e1(x,y,k); E2[k]=e2(x,y,k); }
  const auto combined=ew::combine_nearest_even(B,E1,E2),f=ew::prepare_field_nearest_even(E1);
  color(x,y,c)=mux(c,std::vector<Expr>(combined.begin(),combined.end()));
  prepared(x,y,c)=mux(c,{f[0],f[1],f[2],Expr(1.f)});
  baseline(x,y,c)=b(x,y,c);
  const auto coords=ea::coordinates(columns(x,0),columns(x,1),rows(y,0),rows(y,1));
  map(x,y)=Tuple(coords[0],coords[1],coords[2]);
  warped_field(x,y,c)=ew::linear_zero_border(prepared,map(x,y)[0],map(x,y)[1],map(x,y)[2],c,width,height,4);
  wb(x,y,c)=ew::linear_zero_border(baseline,map(x,y)[0],map(x,y)[1],map(x,y)[2],c,width,height,3);
  wc(x,y,c)=ew::linear_zero_border(color,map(x,y)[0],map(x,y)[1],map(x,y)[2],c,width,height,3);
  coverage(x,y)=ew::coverage(warped_field(x,y,3));
  ew::Color Ocomp,Wb,Wc,H,R;
  ew::Color4 O;
  for(int k=0;k<3;++k) { Ocomp[k]=compensation(x,y,k); Wb[k]=wb(x,y,k); Wc[k]=wc(x,y,k); H[k]=warped_field(x,y,k); }
  const auto r=ew::residual_nearest_even(Ocomp,Wb,H);
  residual(x,y,c)=mux(c,std::vector<Expr>(r.begin(),r.end()));
  for(int k=0;k<3;++k) R[k]=residual(x,y,k);
  for(int k=0;k<4;++k) O[k]=original(x,y,k);
  const auto out=ew::composite_nearest_even(O,Wc,R,coverage(x,y));
  output(x,y,c)=mux(c,std::vector<Expr>(out.begin(),out.end()));
  auto schedule3=[&](Func f,int w,int h,int channels) {
    f.compute_root().bound(x,0,w).bound(y,0,h).bound(c,0,channels);
    if(backend!="cpu") { Var bx,by,tx,ty; f.gpu_tile(x,y,bx,by,tx,ty,16,8,TailStrategy::GuardWithIf); }
  };
  for(auto f3:{raw1,raw2,e1,e2,color,baseline}) schedule3(f3,width,height,3);
  schedule3(prepared,width,height,4);
  schedule3(warped_field,ow,oh,4);
  for(auto f3:{wb,wc,residual}) schedule3(f3,ow,oh,3);
  schedule3(output,ow,oh,4);
  for(auto f2:{map,coverage}) {
    f2.compute_root().bound(x,0,ow).bound(y,0,oh);
    if(backend!="cpu") { Var bx,by,tx,ty; f2.gpu_tile(x,y,bx,by,tx,ty,16,8,TailStrategy::GuardWithIf); }
  }
  Pipeline pipeline({raw1,raw2,e1,e2,color,prepared,warped_field,wb,wc,residual,coverage,map,output});
  if(const char *emit=std::getenv("EYE_CONSUMER_EMIT"))
    pipeline.compile_to({{backend=="cpu"?OutputFileType::llvm_assembly:OutputFileType::device_code,emit}},
                        pipeline.infer_arguments(),"eye_consumer",target);
  std::vector<Buffer<>> storage;
  for(int k=0;k<4;++k) storage.emplace_back(Buffer<float>(width,height,3));
  storage.emplace_back(Buffer<uint8_t>(width,height,3));
  storage.emplace_back(Buffer<float>(width,height,4));
  storage.emplace_back(Buffer<float>(ow,oh,4));
  storage.emplace_back(Buffer<uint8_t>(ow,oh,3));
  storage.emplace_back(Buffer<uint8_t>(ow,oh,3));
  storage.emplace_back(Buffer<float>(ow,oh,3));
  storage.emplace_back(Buffer<float>(ow,oh));
  storage.emplace_back(Buffer<int16_t>(ow,oh)); storage.emplace_back(Buffer<int16_t>(ow,oh));
  storage.emplace_back(Buffer<uint16_t>(ow,oh)); storage.emplace_back(Buffer<uint8_t>(ow,oh,4));
  Realization result(storage);
  Buffer<float> eraw1(width,height,3),eraw2(width,height,3),ee1(width,height,3),ee2(width,height,3),ef(width,height,4);
  Buffer<uint8_t> ec(width,height,3);
  std::vector<uint32_t> first_half_field; std::vector<uint8_t> first_half_color;
  Counts count;
  for(size_t fi=0;fi<fixtures.size();++fi) {
    const auto &fixture=fixtures[fi]; g1.set(fixture.g1); g2.set(fixture.g2);
    const auto inv=inverse(fixture.forward);
    const auto axes=ea::prepare_nearest_even(fixture.forward,ow,oh);
    std::vector<std::array<int32_t,2>> cols(ow),rs(oh);
    for(int xx=0;xx<ow;++xx) { cols[xx]=axis(inv,xx,true); for(int k=0;k<2;++k) { check(axes[0](xx,k)==cols[xx][k],"axisX",fi,xx,0,k); ++count.axes; } }
    for(int yy=0;yy<oh;++yy) { rs[yy]=axis(inv,yy,false); for(int k=0;k<2;++k) { check(axes[1](yy,k)==rs[yy][k],"axisY",fi,0,yy,k); ++count.axes; } }
    columns.set(axes[0]); rows.set(axes[1]);
    for(int yy=0;yy<oh;++yy) for(int xx=0;xx<ow;++xx) {
      for(int k=0;k<4;++k) original(xx,yy,k)=uint8_t(xx*31+yy*67+k*101+7);
      // C3 profile uses an explicit caller-supplied fourth lane solely to check the Color4 API.
      if(fixture.original_channels==3) original(xx,yy,3)=77;
      for(int k=0;k<3;++k) compensation(xx,yy,k)=fixture.compatible?original(xx,yy,k):uint8_t(xx*19+yy*43+k*71+83);
    }
    original.set_host_dirty(); compensation.set_host_dirty();
    pipeline.realize(result,target);
    for(auto &buffer:storage) buffer.copy_to_host();
    std::array<Buffer<float>,4> gotd{storage[0],storage[1],storage[2],storage[3]};
    Buffer<uint8_t> gotc=storage[4],gotb=storage[7],gotw=storage[8],goto4=storage[14];
    Buffer<float> gotf=storage[5],goth=storage[6],gotr=storage[9],gota=storage[10];
    Buffer<int16_t> gotx=storage[11],goty=storage[12]; Buffer<uint16_t> gotphase=storage[13];
    for(int yy=0;yy<height;++yy) for(int xx=0;xx<width;++xx) {
      for(int k=0;k<3;++k) {
        const auto raw=deltas(b(xx,yy,k),t1(xx,yy,k),t2(xx,yy,k),masks(xx,yy,0),masks(xx,yy,1),masks(xx,yy,2));
        eraw1(xx,yy,k)=raw[0]; eraw2(xx,yy,k)=raw[1];
        ee1(xx,yy,k)=degree(raw[0],fixture.g1); ee2(xx,yy,k)=degree(raw[1],fixture.g2);
        ec(xx,yy,k)=uint8_t(byte(add(add(float(b(xx,yy,k)),ee1(xx,yy,k)),ee2(xx,yy,k))));
        ef(xx,yy,k)=field(ee1(xx,yy,k));
        const std::array<float,4> want{raw[0],raw[1],ee1(xx,yy,k),ee2(xx,yy,k)};
        for(int j=0;j<4;++j) { check(bits(gotd[j](xx,yy,k))==bits(want[j]),"raw/evaluated",fi,xx,yy,k); ++count.f32; }
        if(bits(gotf(xx,yy,k))!=bits(ef(xx,yy,k))) {
          std::cerr<<"field got=0x"<<std::hex<<bits(gotf(xx,yy,k))<<" want=0x"<<bits(ef(xx,yy,k))<<std::dec<<" e1="<<ee1(xx,yy,k)<<'\n';
          check(false,"prepared field target-double-exp",fi,xx,yy,k);
        }
        ++count.f32; check(gotc(xx,yy,k)==ec(xx,yy,k),"combine",fi,xx,yy,k); ++count.u8;
        if(fi==2) { first_half_field.push_back(bits(gotf(xx,yy,k))); first_half_color.push_back(gotc(xx,yy,k)); }
        if(fi==12) {
          const size_t index=(size_t(yy)*width+xx)*3+k;
          check(bits(gotf(xx,yy,k))==first_half_field[index],"lambda2 must not enter field",fi,xx,yy,k);
          count.lambda2+=gotc(xx,yy,k)!=first_half_color[index];
        }
        if(fi==3) check(gotf(xx,yy,k)==1.f,"lambda1 zero field",fi,xx,yy,k);
        if(fi==2 && gotf(xx,yy,k)!=1.f) ++count.lambda1;
        if(fi==0) {
          const float untruncated=add(float(b(xx,yy,k)),raw[0]);
          const int i=int(untruncated),round_i=byte(untruncated),z=std::min(masks(xx,yy,1),masks(xx,yy,2));
          const float wrong=sub(mul(float(int(t2(xx,yy,k))*z+round_i*(255-z)),from_bits(0x3b808081)),float(round_i));
          count.truncation+=i!=round_i && bits(raw[1])!=bits(wrong);
          const auto wrong_min=deltas(b(xx,yy,k),t1(xx,yy,k),t2(xx,yy,k),masks(xx,yy,0),masks(xx,yy,1),255);
          count.minimum+=bits(raw[0])!=bits(wrong_min[0]) || bits(raw[1])!=bits(wrong_min[1]);
        }
      }
      ef(xx,yy,3)=1.f; check(bits(gotf(xx,yy,3))==bits(1.f),"appended one",fi,xx,yy,3); ++count.f32;
    }
    for(int yy=0;yy<oh;++yy) for(int xx=0;xx<ow;++xx) {
      const auto q=coordinates(cols[xx],rs[yy]);
      check(gotx(xx,yy)==q[0] && goty(xx,yy)==q[1] && gotphase(xx,yy)==q[2],"packed map",fi,xx,yy); count.maps+=3;
      std::array<float,4> h{}; std::array<int,3> bw{},cw{};
      for(int k=0;k<4;++k) {
        std::array<int,4> bp{},cp{}; std::array<float,4> fp{};
        for(int j=0;j<4;++j) {
          const int sx=q[0]+(j&1),sy=q[1]+(j>>1);
          if(sx>=0 && sx<width && sy>=0 && sy<height) { fp[j]=ef(sx,sy,k); if(k<3) { bp[j]=b(sx,sy,k); cp[j]=ec(sx,sy,k); } }
        }
        h[k]=sample_float(fp,q[2]); check(bits(goth(xx,yy,k))==bits(h[k]),"H/extra",fi,xx,yy,k); ++count.f32;
        if(k<3) { bw[k]=sample_byte(bp,q[2]); cw[k]=sample_byte(cp,q[2]);
          check(gotb(xx,yy,k)==bw[k] && gotw(xx,yy,k)==cw[k],"Wb/Wc bytes",fi,xx,yy,k); count.u8+=2; }
      }
      const float a=gate(h[3]); check(bits(gota(xx,yy))==bits(a),"coverage",fi,xx,yy); ++count.f32;
      if(a==1.f) ++count.accepted; else ++count.rejected;
      if(h[3]>0.f && h[3]<1.f) { assert(h[3]<=31.f/32.f); ++count.partial; }
      if(h[3]==0.f) ++count.zero;
      for(int k=0;k<3;++k) {
        const float r=mul(sub(float(compensation(xx,yy,k)),float(bw[k])),h[k]);
        const int value=byte(add(mul(add(float(cw[k]),r),a),mul(float(original(xx,yy,k)),sub(1.f,a))));
        check(bits(gotr(xx,yy,k))==bits(r),"residual",fi,xx,yy,k); ++count.f32;
        check(goto4(xx,yy,k)==value,"composite",fi,xx,yy,k); ++count.u8;
        if(fixture.compatible) { check(goto4(xx,yy,k)==original(xx,yy,k),"supplied-compatible zero-gain identity",fi,xx,yy,k); ++count.identity; }
        if(fi==13) count.separate+=goto4(xx,yy,k)!=original(xx,yy,k);
      }
      check(goto4(xx,yy,3)==original(xx,yy,3),"fourth lane preservation",fi,xx,yy,3); ++count.u8; ++count.alpha;
    }
    if(fi==0 || fi==1) { assert(goto4(0,0,0)==7 && goto4(0,0,1)==108 && goto4(0,0,2)==209); assert(goto4(0,0,3)==(fi==0?77:54)); }
    if(fi==2) { assert(gotc(2,0,0)==112 && bits(gotf(2,0,0))==bits(float(std::exp(-1.)))); }
    if(fi==3) { assert(gotc(2,0,0)==64 && gotf(2,0,0)==1.f); }
    if(fi==13) { assert(goto4(0,0,0)==83 && goto4(0,0,1)==154 && goto4(0,0,2)==225 && goto4(0,0,3)==54); }
    std::cout<<"fixture="<<fi<<" name="<<fixture.name<<" original_crop_C"<<fixture.original_channels<<" output_contract_C4 gains="<<fixture.g1<<','<<fixture.g2<<" PASS\n"<<std::flush;
  }
  assert(count.accepted && count.rejected && count.partial && count.zero && count.lambda1 && count.lambda2 && count.truncation && count.minimum && count.separate);
  std::cout<<"metrics fixtures="<<fixtures.size()<<" F32_bit_exact="<<count.f32<<" U8_exact="<<count.u8<<" axis_int32="<<count.axes<<" coordinates="<<count.maps
           <<" A1="<<count.accepted<<" A0="<<count.rejected<<" fractional_border="<<count.partial<<" zero_border="<<count.zero<<" compatible_identity="<<count.identity
           <<" alpha_preserved="<<count.alpha<<" lambda1_field_changes="<<count.lambda1<<" lambda2_color_changes_field_fixed="<<count.lambda2
           <<" byte_truncation_counterexamples="<<count.truncation<<" min_gate_counterexamples="<<count.minimum<<" separate_original_changes="<<count.separate<<'\n';
}
int main(int argc,char **argv) {
  const int saved_round=std::fegetround(); const unsigned saved_csr=_mm_getcsr();
  struct Restore { int round; unsigned csr; ~Restore() { std::fesetround(round); _mm_setcsr(csr); } } restore{saved_round,saved_csr};
  try {
    const std::string backend=argc==2?argv[1]:"cpu";
    if(argc>2 || (backend!="cpu" && backend!="cuda" && backend!="opencl")) throw std::invalid_argument("usage: eye_whiten_eye_consumer_contract [cpu|cuda|opencl]");
    assert(std::fesetround(FE_TONEAREST)==0);
    _mm_setcsr((_mm_getcsr() & ~(_MM_ROUND_MASK | (1u<<15) | (1u<<6))) | _MM_ROUND_NEAREST);
    auto target=get_host_target().with_feature(Target::StrictFloat);
    if(backend=="cuda") { target.set_feature(Target::CUDA); target.set_feature(Target::CUDACapability86); }
    if(backend=="opencl") { target.set_feature(Target::OpenCL); target.set_feature(Target::CLDoubles); }
    std::cout<<"target="<<target.to_string()<<"; source=512x384; output=19x13; RNE; FTZ/DAZ disabled; synthetic supplied NN planes\n"<<std::flush;
    self_checks(); contract(target,backend);
    assert(std::fegetround()==FE_TONEAREST && (_mm_getcsr() & (_MM_ROUND_MASK | (1u<<15) | (1u<<6)))==_MM_ROUND_NEAREST);
    std::cout<<backend<<" EYE_WHITEN_EYE_CONSUMER_CONTRACT_PASS; differences=0; target_double_exp_only=true; original_executed=false; positions_certified=false; full_original_beauty=false; production_ready=false\n";
  } catch(const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; }
}
