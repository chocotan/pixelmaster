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
    graph.stages[4].compute_root().parallel(y);
    graph.stages[5].compute_root().parallel(y);
    graph.stages[0].compute_at(graph.stages[4],y);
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
}
HALIDE_REGISTER_GENERATOR(RemovePatch, pm_remove_patch)
HALIDE_REGISTER_GENERATOR(RemoveScores, pm_remove_scores)
