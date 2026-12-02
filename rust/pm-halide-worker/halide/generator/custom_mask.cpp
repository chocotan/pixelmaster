#include "Halide.h"
#include "graph/custom_mask.h"
using namespace Halide;
namespace {
class CustomMaskRaster:public Generator<CustomMaskRaster> {
public:
    Input<Buffer<float,3>> source{"source"};
    Input<Buffer<uint8_t,3>> local_masks{"local_masks"};
    Input<Buffer<float,2>> records{"records"};
    Input<int32_t> count{"count"},visible{"visible"},invert{"invert"};
    Input<float> amount{"amount"};
    Output<Buffer<uint8_t,2>> output{"output"};
    void generate() {
        Var x,y,c;Func src,controls;src(x,y,c)=source(x,y,c);controls(x,y)=records(x,y);
        Func semantics=BoundaryConditions::repeat_edge(local_masks);
        Func mask=pm_custom_mask::raster(src,semantics,controls,count,source.dim(0).extent(),source.dim(1).extent(),
            local_masks.dim(0).extent(),local_masks.dim(1).extent(),
            output.dim(0).extent(),output.dim(1).extent(),visible,invert,amount);
        output(x,y)=mask(x,y);
        source.dim(2).set_bounds(0,4).set_stride(1);source.dim(0).set_stride(4);
        local_masks.dim(2).set_bounds(0,68).set_stride(1);local_masks.dim(0).set_stride(68);
        records.dim(0).set_bounds(0,16);output.dim(0).set_stride(8);
        output.compute_root().parallel(y);
    }
};
class CustomMaskOverlay:public Generator<CustomMaskOverlay> {
public:
    Input<Buffer<uint8_t,3>> bank{"bank"};Input<int32_t> slot{"slot"};
    Input<Buffer<float,1>> transform{"transform"};
    Output<Buffer<uint8_t,3>> output{"output"};
    void generate() {
        Var x,y,c;Func input,affine;input(x,y,c)=bank(x,y,c);affine(x)=transform(x);
        Func rgba=pm_custom_mask::overlay(input,slot,affine,bank.dim(0).extent(),bank.dim(1).extent());output(x,y,c)=rgba(x,y,c);
        transform.dim(0).set_bounds(0,6);
        bank.dim(2).set_bounds(0,8).set_stride(1);bank.dim(0).set_stride(8);
        output.dim(2).set_bounds(0,4).set_stride(1);output.dim(0).set_stride(4);
        output.reorder(c,x,y).unroll(c).parallel(y);
    }
};
}
HALIDE_REGISTER_GENERATOR(CustomMaskRaster,pm_custom_mask_raster)
HALIDE_REGISTER_GENERATOR(CustomMaskOverlay,pm_custom_mask_overlay)
