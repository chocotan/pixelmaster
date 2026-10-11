#include "Halide.h"
using namespace Halide;
namespace {
Expr reflected(Expr p, Expr n) {
    Expr period = 2 * (n - 1), q = ((p % period) + period) % period;
    return clamp(select(q < n, q, period - q),0,n-1);
}
class BayerPrepare : public Generator<BayerPrepare> {
public:
    Input<Buffer<uint16_t>> raw{"raw",2};
    Input<Buffer<float>> calibration{"calibration",1};
    Input<Buffer<uint32_t>> pattern{"pattern",2};
    Input<int32_t> x0{"x0"}, y0{"y0"};
    Output<Buffer<float>> output{"output",3};
    void generate() {
        Var x,y,c;
        Expr sx = reflected(2*(x+x0)-cast<int>(calibration(0))+(c%2),raw.dim(0).extent());
        Expr sy = reflected(2*(y+y0)-cast<int>(calibration(1))+(c/2),raw.dim(1).extent());
        Expr channel = clamp(cast<int>(calibration(2+(sy%2)*2+sx%2)),0,3);
        Expr black = calibration(6)+calibration(7+channel)+cast<float>(pattern(sx%pattern.dim(0).extent(),sy%pattern.dim(1).extent()));
        output(x,y,c)=max(cast<float>(raw(sx,sy))-black,0.0f)/(calibration(11)-calibration(6));
        calibration.dim(0).set_bounds(0,28);
        output.dim(0).set_bounds(0,512); output.dim(1).set_bounds(0,512); output.dim(2).set_bounds(0,4);
        output.compute_root().parallel(y).vectorize(x,8);
    }
};
class TileGain : public Generator<TileGain> {
public:
    Input<Buffer<float>> input{"input",3}, prediction{"prediction",3};
    Input<int32_t> before_x{"before_x"}, after_x{"after_x"}, before_y{"before_y"}, after_y{"after_y"};
    Output<Buffer<float>> gain{"gain",1};
    void generate() {
        Var c; RDom r(0,512,0,512);
        Expr valid = r.x >= before_x*32 && r.x < 512-after_x*32 && r.y >= before_y*32 && r.y < 512-after_y*32;
        Func si,so;
        si(c)=cast<double>(0); so(c)=cast<double>(0);
        Expr in = select(c==0,input(r.x,r.y,0),c==1,(input(r.x,r.y,1)+input(r.x,r.y,2))*0.5f,input(r.x,r.y,3));
        si(c)+=select(valid,cast<double>(in),cast<double>(Expr(0.0f)));
        Expr out = prediction(2*r.x,2*r.y,c)+prediction(2*r.x+1,2*r.y,c)+prediction(2*r.x,2*r.y+1,c)+prediction(2*r.x+1,2*r.y+1,c);
        so(c)+=select(valid,cast<double>(out)*cast<double>(Expr(0.25f)),cast<double>(Expr(0.0f)));
        Expr cells=cast<double>((512-before_x*32-after_x*32)*(512-before_y*32-after_y*32));
        gain(c)=clamp(select(si(c)/cells>=cast<double>(Expr(0.003f)) && so(c)>0,cast<float>(so(c)/si(c)),1.0e6f),950000.0f,1050000.0f);
        gain.dim(0).set_bounds(0,3); si.compute_root(); so.compute_root(); gain.compute_root();
    }
};
class TileFinish : public Generator<TileFinish> {
public:
    Input<Buffer<float>> input{"input",3}, prediction{"prediction",3}, gain{"gain",1};
    Output<Buffer<float>> output{"output",3};
    void generate() {
        Var x,y,c; Func maximum; RDom r(-1,3,-1,3);
        Expr ix=clamp(x+r.x,0,511),iy=clamp(y+r.y,0,511);
        maximum(x,y)=0.0f;
        maximum(x,y)=max(maximum(x,y),max(max(input(ix,iy,0),input(ix,iy,1)),max(input(ix,iy,2),input(ix,iy,3))));
        Expr t=clamp((maximum(x/2,y/2)-0.96f)/0.03f,0.0f,1.0f), s=t*t*(3.0f-2.0f*t);
        Expr plain=select(c==0,input(x/2,y/2,0),c==1,(input(x/2,y/2,1)+input(x/2,y/2,2))*0.5f,input(x/2,y/2,3));
        Expr v=prediction(x,y,c)/gain(c);
        output(x,y,c)=v+(plain-v)*s;
        output.dim(0).set_bounds(0,1024); output.dim(1).set_bounds(0,1024); output.dim(2).set_bounds(0,3);
        maximum.compute_root().parallel(y).vectorize(x,8); output.compute_root().parallel(y).vectorize(x,8);
    }
};
class DenoiseAccumulate : public Generator<DenoiseAccumulate> {
public:
    Input<Buffer<float>> previous{"previous",3}, tile{"tile",3};
    Input<int32_t> x0{"x0"},y0{"y0"},before_x{"before_x"},after_x{"after_x"},before_y{"before_y"},after_y{"after_y"};
    Output<Buffer<float>> output{"output",3};
    void generate() {
        Var x,y,c; Expr tx=x-x0,ty=y-y0;
        auto ramp=[](Expr d) { Expr t=min((cast<float>(d)+0.5f)/64.0f,1.0f); return max(t*t*(3.0f-2.0f*t),0.001f); };
        Expr cx=tx/2,cy=ty/2;
        Expr wx=min(select(before_x!=0,ramp(cx),1.0f),select(after_x!=0,ramp(511-cx),1.0f));
        Expr wy=min(select(before_y!=0,ramp(cy),1.0f),select(after_y!=0,ramp(511-cy),1.0f));
        Expr valid=tx>=0 && ty>=0 && tx<1024 && ty<1024;
        Expr v=select(c==3,1.0f,tile(clamp(tx,0,1023),clamp(ty,0,1023),min(c,2)));
        output(x,y,c)=previous(x,y,c)+select(valid,wx*wy*v,0.0f);
        previous.dim(0).set_stride(4); previous.dim(2).set_bounds(0,4).set_stride(1);
        output.dim(0).set_stride(4); output.dim(2).set_bounds(0,4).set_stride(1);
        output.compute_root().parallel(y).vectorize(x,8,TailStrategy::GuardWithIf);
    }
};
class DenoiseDevelop : public Generator<DenoiseDevelop> {
public:
    Input<Buffer<float>> acc{"acc",3}, calibration{"calibration",1};
    Input<int32_t> flip{"flip"},crop_x{"crop_x"},crop_y{"crop_y"};
    Output<Buffer<float>> output{"output",3};
    void generate() {
        Var x,y,c; Expr ox=x+crop_x,oy=y+crop_y;
        Expr sx=select((flip&4)!=0,oy,ox),sy=select((flip&4)!=0,ox,oy);
        sx=select((flip&1)!=0,acc.dim(0).extent()-1-sx,sx);
        sy=select((flip&2)!=0,acc.dim(1).extent()-1-sy,sy);
        Expr denom=max(acc(sx,sy,3),1.0e-12f);
        Expr second_green_wb=select(calibration(15)>0.0f,calibration(15),calibration(13));
        Expr minwb=min(min(calibration(12),calibration(13)),min(calibration(14),second_green_wb));
        Expr red=acc(sx,sy,0)/denom*calibration(12)/minwb;
        Expr green=acc(sx,sy,1)/denom*calibration(13)/minwb;
        Expr second_green=acc(sx,sy,1)/denom*second_green_wb/minwb;
        Expr blue=acc(sx,sy,2)/denom*calibration(14)/minwb;
        Expr cc=min(c,2);
        Expr rgb=red*calibration(16+cc*4)+green*calibration(17+cc*4)+blue*calibration(18+cc*4)+second_green*calibration(19+cc*4);
        output(x,y,c)=select(c==3,1.0f,clamp(rgb,0.0f,1.0f));
        acc.dim(0).set_stride(4); acc.dim(2).set_bounds(0,4).set_stride(1);
        output.dim(0).set_stride(4); output.dim(2).set_bounds(0,4).set_stride(1);
        output.compute_root().parallel(y).vectorize(x,8,TailStrategy::GuardWithIf);
    }
};
class DenoiseBlend : public Generator<DenoiseBlend> {
public:
    Input<Buffer<float>> original{"original",3},cleaned{"cleaned",3};
    Input<float> amount{"amount"}; Output<Buffer<float>> output{"output",3};
    void generate() { Var x,y,c; output(x,y,c)=original(x,y,c)+(cleaned(x,y,c)-original(x,y,c))*amount;
        original.dim(0).set_stride(4); original.dim(2).set_bounds(0,4).set_stride(1);
        cleaned.dim(0).set_stride(4); cleaned.dim(2).set_bounds(0,4).set_stride(1);
        output.dim(0).set_stride(4); output.dim(2).set_bounds(0,4).set_stride(1);
        output.compute_root().parallel(y).vectorize(x,8,TailStrategy::GuardWithIf); }
};
}
HALIDE_REGISTER_GENERATOR(BayerPrepare,pm_denoise_prepare)
HALIDE_REGISTER_GENERATOR(TileGain,pm_denoise_gain)
HALIDE_REGISTER_GENERATOR(TileFinish,pm_denoise_finish)
HALIDE_REGISTER_GENERATOR(DenoiseAccumulate,pm_denoise_accumulate)
HALIDE_REGISTER_GENERATOR(DenoiseDevelop,pm_denoise_develop)
HALIDE_REGISTER_GENERATOR(DenoiseBlend,pm_denoise_blend)
