// Test-only JIT of the production graph; product executes its existing AOT worker.
#include "../../src-tauri/pm-halide-worker/halide/generator/graph/remove.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <fstream>
using namespace Halide;
using namespace pm_remove;
static void schedule(SpotGraph &s) {
    s.result.compute_root();
    s.coverage.compute_root();
}
int main(int argc, char **argv) try {
    Var x,y,c;
    const int W=48,H=32;
    Buffer<float> input(W,H,3);
    for(int yy=0;yy<H;yy++)for(int xx=0;xx<W;xx++)for(int cc=0;cc<3;cc++) input(xx,yy,cc)=0.1f+xx*0.008f+yy*0.001f;
    ImageParam image(Float(32),3);image.set(input);
    Func src,points;
    src(x,y,c)=image(clamp(x,0,W-1),clamp(y,0,H-1),clamp(c,0,2));
    points(x,c)=select(c==0,12.5f,16.5f);
    auto clone=spot(src,points,1,4.f,0.f,1.f,20.f,0.f,2,W,H);schedule(clone);
    Buffer<float> copied=clone.result.realize({W,H,3});
    assert(std::abs(copied(12,16,0)-input(32,16,0))<1e-6);
    for(int yy=0;yy<H;yy++)for(int xx=0;xx<W;xx++)
        if(std::hypot(xx-12.f,yy-16.f)>=4.f) assert(copied(xx,yy,0)==input(xx,yy,0));
    auto feather=spot(src,points,1,4.f,1.f,0.5f,20.f,0.f,2,W,H);schedule(feather);
    Buffer<float> blended=feather.result.realize({W,H,3});
    assert(std::abs(blended(12,16,0)-(input(12,16,0)+input(32,16,0))*0.5f)<1e-6);
    assert(blended(15,16,0)>input(15,16,0) && blended(15,16,0)<input(35,16,0));
    // ROI uses global coordinates and reads the SAME full source, including a source
    // point beyond the ROI. Test the actual crop of a second realization.
    Buffer<float> roi(12,10,3);roi.set_min(8,12,0);
    clone.result.realize(roi);
    for(int yy=12;yy<22;yy++)for(int xx=8;xx<20;xx++) assert(roi(xx,yy,0)==copied(xx,yy,0));
    Func second_points;second_points(x,c)=select(c==0,32.5f,16.5f);
    auto second=spot(clone.result,second_points,1,4.f,0.f,1.f,-20.f,0.f,2,W,H);schedule(second);
    Buffer<float> ordered=second.result.realize({W,H,3});
    assert(std::abs(ordered(32,16,0)-input(32,16,0))<1e-6);
    auto reverse_first=spot(src,second_points,1,4.f,0.f,1.f,-20.f,0.f,2,W,H);schedule(reverse_first);
    auto reverse_second=spot(reverse_first.result,points,1,4.f,0.f,1.f,20.f,0.f,2,W,H);schedule(reverse_second);
    Buffer<float> reverse=reverse_second.result.realize({W,H,3});
    assert(std::abs(reverse(12,16,0)-ordered(12,16,0))>0.1f);
    // Uniform surroundings with a black blemish: real normalized Gaussian healing.
    for(int yy=0;yy<H;yy++)for(int xx=0;xx<W;xx++)for(int cc=0;cc<3;cc++) input(xx,yy,cc)=0.4f;
    input(12,16,0)=input(12,16,1)=input(12,16,2)=0.f;
    auto heal=spot(src,points,1,3.f,0.5f,1.f,16.f,0.f,1,W,H);schedule(heal);
    Buffer<float> healed=heal.result.realize({W,H,3});
    assert(healed(12,16,0)>0.39f && healed(0,0,0)==input(0,0,0));
    Func scores=source_scores(src,12.5f,16.5f,3.f,W,H);
    Buffer<float> ranked=scores.realize({48});
    int best=-1;for(int k=0;k<48;k++)if(ranked(k)<1e29f && (best<0 || ranked(k)<ranked(best)))best=k;
    assert(best>=0);
    const float angle=(best%16)*6.283185307179586f/16.f;
    const float ring=best/16==0?2.4f:best/16==1?3.2f:4.2f;
    auto remove=spot(src,points,1,3.f,0.5f,1.f,std::cos(angle)*ring*3.f,std::sin(angle)*ring*3.f,0,W,H);schedule(remove);
    Buffer<float> removed=remove.result.realize({W,H,3});assert(removed(12,16,0)>0.39f);
    // Preview and export cache use the exact same final source patch bytes.
    Func packed=patch(clone.result,clone.coverage);
    Buffer<uint8_t> full=packed.realize({W,H,4});
    Buffer<uint8_t> tile(12,10,4);tile.set_min(8,12,0);packed.realize(tile);
    for(int yy=12;yy<22;yy++)for(int xx=8;xx<20;xx++)for(int cc=0;cc<4;cc++)assert(tile(xx,yy,cc)==full(xx,yy,cc));
    assert(full(0,0,3)==0 && full(12,16,3)==255);
    if(argc>1) {
        std::ofstream artifact(argv[1],std::ios::binary);
        for(int yy=0;yy<H;yy++)for(int xx=0;xx<W;xx++)for(int cc=0;cc<4;cc++) {
            char byte=static_cast<char>(full(xx,yy,cc));artifact.write(&byte,1);
        }
        assert(artifact.good());
    }
    // True red-eye detection and non-red / outside preservation.
    for(int yy=0;yy<H;yy++)for(int xx=0;xx<W;xx++) {
        bool red=std::hypot(xx-24.f,yy-16.f)<3.f;
        input(xx,yy,0)=red?0.7f:0.3f;input(xx,yy,1)=red?0.04f:0.3f;input(xx,yy,2)=red?0.04f:0.3f;
    }
    Func detected=pupil(src,24.5f,16.5f,6.f,5.f,false,W,H);detected.compute_root();
    Realization d=detected.realize();
    Buffer<int> found=d[3];assert(found()==1);
    auto eye_graph=eye(src,detected,0.5f,0.5f,false,false,0.f,0.f);schedule(eye_graph);
    Buffer<float> fixed=eye_graph.result.realize({W,H,3});
    assert(fixed(24,16,0)<0.1f && fixed(0,0,0)==input(0,0,0));
    Func vis=visualize(src,0.01f,W,H);Buffer<float> shown=vis.realize({W,H,3});
    assert(shown(0,0,0)<0.1f);
    // Pet-eye detection and a movable pupil-relative catchlight.
    for(int yy=0;yy<H;yy++)for(int xx=0;xx<W;xx++) {
        bool glow=std::hypot(xx-24.f,yy-16.f)<3.f;
        input(xx,yy,0)=glow?0.5f:0.1f;input(xx,yy,1)=glow?0.7f:0.1f;input(xx,yy,2)=glow?0.3f:0.1f;
    }
    Func pet_pupil=pupil(src,24.5f,16.5f,6.f,5.f,true,W,H);pet_pupil.compute_root();
    auto pet=eye(src,pet_pupil,0.5f,0.5f,true,false,-0.3f,-0.3f);schedule(pet);
    auto light=eye(src,pet_pupil,0.5f,0.5f,true,true,-0.3f,-0.3f);schedule(light);
    Buffer<float> pet_fixed=pet.result.realize({W,H,3});Buffer<float> lit=light.result.realize({W,H,3});
    assert(pet_fixed(24,16,1)<0.04f && pet_fixed(0,0,0)==input(0,0,0));
    bool brighter=false;for(int yy=12;yy<20;yy++)for(int xx=20;xx<28;xx++)brighter|=lit(xx,yy,0)>pet_fixed(xx,yy,0)+0.1f;
    assert(brighter);
    for(int yy=0;yy<H;yy++)for(int xx=0;xx<W;xx++)for(int cc=0;cc<3;cc++) {
        float dd=(xx-24.f)*(xx-24.f)+(yy-16.f)*(yy-16.f);
        input(xx,yy,cc)=0.65f-0.15f*std::exp(-dd/(2.f*0.8f*0.8f));
    }
    auto dust_graph=dust(src,80.f,W,H);for(auto stage:dust_graph.stages)stage.compute_root();
    Buffer<float> candidates=dust_graph.candidates.realize({W,H,2});
    assert(candidates(24,16,0)==1.f && candidates(0,0,0)==0.f);
    std::cout<<"clone/heal/remove/red-eye/pet-eye/catchlight/dust/feather/opacity/ROI/order/patch tile parity: passed\n";
} catch (const Halide::Error &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
