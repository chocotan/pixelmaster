#include "Halide.h"
#include "graph/remove.h"
using namespace Halide;

namespace {
// Reads the accepted repair atlas in source coordinates before every operation.
template<class G> Func repaired_source(G &g, Func &coverage) {
  Var x, y, c;
  Expr xx=clamp(x,0,g.source.dim(0).extent()-1), yy=clamp(y,0,g.source.dim(1).extent()-1);
  Expr index=cast<int>(g.lookup(clamp(xx,0,g.lookup.dim(0).extent()-1),clamp(yy,0,g.lookup.dim(1).extent()-1)))-1;
  Expr p=clamp(index,0,15);
  Expr ax=clamp(xx-cast<int>(g.rects(0,p))+cast<int>(g.rects(4,p)),0,g.atlas.dim(0).extent()-1);
  Expr ay=clamp(yy-cast<int>(g.rects(1,p))+cast<int>(g.rects(5,p)),0,g.atlas.dim(1).extent()-1);
  Expr a=select(index>=0,cast<float>(g.atlas(ax,ay,3))/255.f,0.f);
  Expr s=cast<float>(g.atlas(ax,ay,clamp(c,0,2)))/255.f;
  Expr linear=select(s<=0.04045f,s/12.92f,pow((s+0.055f)/1.055f,2.4f));
  Func base;
  coverage(x,y)=a;
  base(x,y,c)=lerp(g.source(xx,yy,c),linear,a);
  return base;
}
class RemovePatch : public Generator<RemovePatch> {
public:
  Input<Buffer<float,3>> source{"source"};
  Input<Buffer<uint8_t,3>> atlas{"atlas"};
  Input<Buffer<uint32_t,2>> rects{"rects"};
  Input<Buffer<uint8_t,2>> lookup{"lookup"};
  Input<Buffer<float,2>> points{"points"};
  Input<int32_t> count{"count"}, mode{"mode"}, origin_x{"origin_x"}, origin_y{"origin_y"};
  Input<float> radius{"radius"}, feather{"feather"}, opacity{"opacity"}, dx{"dx"}, dy{"dy"};
  Output<Buffer<uint8_t,3>> output{"output"};
  void generate() {
    Var x,y,c;
    Func old_coverage;
    Func base=repaired_source(*this,old_coverage);
    Func pts; pts(x,y)=points(x,y);
    auto graph=pm_remove::spot(base,pts,count,radius,feather,opacity,dx,dy,mode,source.dim(0).extent(),source.dim(1).extent());
    Func coverage; coverage(x,y)=max(graph.coverage(x,y),old_coverage(x,y));
    Func packed=pm_remove::patch(graph.result,coverage);
    output(x,y,c)=packed(x+origin_x,y+origin_y,c);
    source.dim(2).set_bounds(0,4).set_stride(1); source.dim(0).set_stride(4);
    atlas.dim(2).set_bounds(0,4).set_stride(1); atlas.dim(0).set_stride(4);
    output.dim(2).set_bounds(0,4).set_stride(1); output.dim(0).set_stride(4);
    output.reorder(c,x,y).unroll(c).parallel(y);
  }
};
class RemoveScores : public Generator<RemoveScores> {
public:
  Input<Buffer<float,3>> source{"source"};
  Input<Buffer<uint8_t,3>> atlas{"atlas"};
  Input<Buffer<uint32_t,2>> rects{"rects"};
  Input<Buffer<uint8_t,2>> lookup{"lookup"};
  Input<float> target_x{"target_x"}, target_y{"target_y"}, radius{"radius"};
  Output<Buffer<float,1>> output{"output"};
  void generate() {
    Var k; Func coverage;
    Func base=repaired_source(*this,coverage);
    Func scores=pm_remove::source_scores(base,target_x,target_y,radius,source.dim(0).extent(),source.dim(1).extent());
    output(k)=scores(k);
    output.dim(0).set_bounds(0,48);
    source.dim(2).set_bounds(0,4).set_stride(1); source.dim(0).set_stride(4);
    atlas.dim(2).set_bounds(0,4).set_stride(1); atlas.dim(0).set_stride(4);
    output.parallel(k);
  }
};
class RemoveEye : public Generator<RemoveEye> {
public:
  Input<Buffer<float,3>> source{"source"};
  Input<Buffer<uint8_t,3>> atlas{"atlas"};
  Input<Buffer<uint32_t,2>> rects{"rects"};
  Input<Buffer<uint8_t,2>> lookup{"lookup"};
  Input<int32_t> origin_x{"origin_x"}, origin_y{"origin_y"}, pet{"pet"};
  Input<float> center_x{"center_x"}, center_y{"center_y"}, radius_x{"radius_x"}, radius_y{"radius_y"};
  Input<float> pupil_size{"pupil_size"}, darken{"darken"}, opacity{"opacity"};
  Input<int32_t> catchlight{"catchlight"};
  Input<float> light_x{"light_x"}, light_y{"light_y"};
  Output<Buffer<uint8_t,3>> output{"output"};
  void generate() {
    Var x,y,c;
    Func old_coverage;
    Func base=repaired_source(*this,old_coverage);
    Func detected=pm_remove::pupil(base,center_x,center_y,radius_x,radius_y,pet,
        source.dim(0).extent(),source.dim(1).extent());
    detected.compute_root();
    auto graph=pm_remove::eye(base,detected,pupil_size,darken,pet,catchlight,light_x,light_y);
    Func result,coverage;
    // Failed detection leaves the source intact; no guessed pupil is published.
    Expr active=select(detected()[3]!=0,opacity,0.f);
    result(x,y,c)=lerp(base(x,y,c),graph.result(x,y,c),active);
    coverage(x,y)=max(old_coverage(x,y),graph.coverage(x,y)*active);
    Func packed=pm_remove::patch(result,coverage);
    output(x,y,c)=packed(x+origin_x,y+origin_y,c);
    source.dim(2).set_bounds(0,4).set_stride(1); source.dim(0).set_stride(4);
    atlas.dim(2).set_bounds(0,4).set_stride(1); atlas.dim(0).set_stride(4);
    output.dim(2).set_bounds(0,4).set_stride(1); output.dim(0).set_stride(4);
    output.reorder(c,x,y).unroll(c).parallel(y);
  }
};
// LaMa sees the accepted repair cache in source coordinates, before edits.
// Keep prior coverage so LaMa postprocessing can preserve overlapping repairs.
class RemovePreview : public Generator<RemovePreview> {
public:
  Input<Buffer<float,3>> source{"source"};
  Input<Buffer<uint8_t,3>> atlas{"atlas"};
  Input<Buffer<uint32_t,2>> rects{"rects"};
  Input<Buffer<uint8_t,2>> lookup{"lookup"};
  Input<int32_t> origin_x{"origin_x"}, origin_y{"origin_y"};
  Output<Buffer<uint8_t,3>> output{"output"};
  void generate() {
    Var x,y,c;
    Func coverage;
    Func base=repaired_source(*this,coverage);
    Func packed=pm_remove::patch(base,coverage);
    output(x,y,c)=packed(x+origin_x,y+origin_y,c);
    source.dim(2).set_bounds(0,4).set_stride(1); source.dim(0).set_stride(4);
    atlas.dim(2).set_bounds(0,4).set_stride(1); atlas.dim(0).set_stride(4);
    output.dim(2).set_bounds(0,4).set_stride(1); output.dim(0).set_stride(4);
    output.reorder(c,x,y).unroll(c).parallel(y);
  }
};
// Candidate RGBA bytes are metadata: R=detected, G=strength, B=0, A=255.
// Pixel reads, proxy resampling, encoding and detection remain Halide-owned.
class RemoveDust : public Generator<RemoveDust> {
public:
  Input<Buffer<float,3>> source{"source"};
  Input<Buffer<uint8_t,3>> atlas{"atlas"};
  Input<Buffer<uint32_t,2>> rects{"rects"};
  Input<Buffer<uint8_t,2>> lookup{"lookup"};
  Input<int32_t> width{"width"}, height{"height"}, sensitivity{"sensitivity"};
  Output<Buffer<uint8_t,3>> output{"output"};
  void generate() {
    Var x,y,c;
    Func coverage, encoded;
    Func base=repaired_source(*this,coverage);
    Expr sx=(cast<float>(x)+0.5f)*source.dim(0).extent()/width;
    Expr sy=(cast<float>(y)+0.5f)*source.dim(1).extent()/height;
    Expr linear=max(pm_remove::bilinear(base,sx,sy,c,source.dim(0).extent(),source.dim(1).extent()),0.f);
    encoded(x,y,c)=clamp(select(linear<=0.0031308f,linear*12.92f,1.055f*pow(linear,1.f/2.4f)-0.055f),0.f,1.f);
    auto graph=pm_remove::dust(encoded,sensitivity,width,height);
    for (auto stage:graph.stages) stage.compute_root().parallel(stage.args()[1]);
    output(x,y,c)=cast<uint8_t>(select(c==0,graph.candidates(x,y,0)*255.f,
        c==1,round(clamp(graph.candidates(x,y,1),0.f,1.f)*255.f),c==3,255.f,0.f));
    source.dim(2).set_bounds(0,4).set_stride(1); source.dim(0).set_stride(4);
    atlas.dim(2).set_bounds(0,4).set_stride(1); atlas.dim(0).set_stride(4);
    output.dim(2).set_bounds(0,4).set_stride(1); output.dim(0).set_stride(4);
    output.reorder(c,x,y).unroll(c).parallel(y);
  }
};
class RemoveVisualize : public Generator<RemoveVisualize> {
public:
  Input<Buffer<uint8_t,3>> input{"input"};
  Input<int32_t> sensitivity{"sensitivity"};
  Output<Buffer<uint8_t,3>> output{"output"};
  void generate() {
    Var x,y,c; Func encoded;
    encoded(x,y,c)=cast<float>(input(x,y,c))/255.f;
    std::vector<Func> stages;
    Func shown=pm_remove::visualize(encoded,sensitivity,input.dim(0).extent(),input.dim(1).extent(),&stages);
    for (auto stage:stages) stage.compute_root().parallel(stage.args()[1]);
    output(x,y,c)=cast<uint8_t>(select(c==3,255.f,shown(x,y,0)*255.f));
    input.dim(2).set_bounds(0,4).set_stride(1); input.dim(0).set_stride(4);
    output.dim(2).set_bounds(0,4).set_stride(1); output.dim(0).set_stride(4);
    output.reorder(c,x,y).unroll(c).parallel(y);
  }
};
}
HALIDE_REGISTER_GENERATOR(RemovePatch, pm_remove_patch)
HALIDE_REGISTER_GENERATOR(RemoveScores, pm_remove_scores)
HALIDE_REGISTER_GENERATOR(RemovePreview, pm_remove_preview)
HALIDE_REGISTER_GENERATOR(RemoveEye, pm_remove_eye)
HALIDE_REGISTER_GENERATOR(RemoveDust, pm_remove_dust)
HALIDE_REGISTER_GENERATOR(RemoveVisualize, pm_remove_visualize)
