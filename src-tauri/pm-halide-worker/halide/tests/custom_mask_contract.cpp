#include "HalideBuffer.h"
#include "pm_custom_mask_raster.h"
#include "pm_custom_mask_overlay.h"
#include <stdexcept>
#include <cstdio>
using Halide::Runtime::Buffer;
static void require(bool ok,const char *message) {if (!ok) throw std::runtime_error(message);}
int main() {
    try {
        auto source=Buffer<float>::make_interleaved(64,32,4);
        for (int y=0;y<32;++y) for (int x=0;x<64;++x) {
            source(x,y,0)=x<32?0.2f:0.8f;source(x,y,1)=source(x,y,2)=source(x,y,0);source(x,y,3)=1.0f;
        }
        auto bank=Buffer<uint8_t>::make_interleaved(32,16,8);bank.fill(17);
        Buffer<float> records(16,3);records.fill(0.0f);
        auto run=[&](int count,int visible,int invert,float amount,int slot) {
            records.set_host_dirty();auto channel=bank.sliced(2,slot);
            require(pm_custom_mask_raster(source.raw_buffer(),records.raw_buffer(),count,visible,invert,amount,channel.raw_buffer())==0,"raster failed");
            require(bank.copy_to_host()==0,"readback failed");
        };
        records(0,0)=1;records(2,0)=1;records(3,0)=0;records(4,0)=0.5f;
        records(5,0)=1;records(6,0)=0.5f;records(8,0)=1;records(9,0)=1;
        run(1,1,0,1,0);require(bank(0,8,0)<2 && bank(31,8,0)>253,"linear source ramp");
        require(bank(16,8,1)==17,"slot isolation");
        run(1,1,1,.5f,1);require(bank(0,8,1)>126 && bank(31,8,1)<2,"invert/amount");
        run(1,0,1,1,2);require(bank(0,8,2)==0,"visibility");
        run(0,1,0,1,3);require(bank(16,8,3)==0,"empty slot");
        run(0,1,1,1,3);require(bank(16,8,3)==255,"inverted empty slot");
        records.fill(0.0f);records(0,0)=2;records(2,0)=1;records(3,0)=records(4,0)=.5f;
        records(5,0)=records(6,0)=1;records(9,0)=1;
        for (int i=1;i<3;++i) {
            records(0,i)=0;records(1,i)=1;records(3,i)=.25f+(i-1)*.25f;records(4,i)=.5f;
            records(5,i)=.5f+(i-1)*.25f;records(6,i)=.5f;records(7,i)=.15f;records(9,i)=.5f;
        }
        records(2,2)=1;run(3,1,0,1,4);
        require(bank(16,8,4)==128 && bank(16,1,4)==255,"brush subtract component union");
        records(1,1)=records(1,2)=2;run(3,1,0,1,4);
        require(bank(16,8,4)==128 && bank(16,1,4)==0,"intersection");
        records.fill(0.0f);records(0,0)=3;records(2,0)=1;records(3,0)=.15f;records(4,0)=.25f;records(9,0)=1;
        run(1,1,0,1,5);require(bank(8,8,5)==255 && bank(24,8,5)==0,"luminance range");
        records(0,0)=4;records(3,0)=records(4,0)=records(5,0)=.8f;records(7,0)=.01f;
        run(1,1,0,1,6);require(bank(8,8,6)==0 && bank(24,8,6)==255,"color range");
        records(8,0)=1;run(1,1,0,1,7);require(bank(8,8,7)>0 && bank(8,8,7)<255,"range feather");
        auto overlay=Buffer<uint8_t>::make_interleaved(32,16,4);bank.set_host_dirty();
        Buffer<float> affine(6);affine.fill(0.0f);affine(0)=affine(4)=1.0f;
        require(pm_custom_mask_overlay(bank.raw_buffer(),6,affine.raw_buffer(),overlay.raw_buffer())==0,"overlay failed");
        require(overlay.copy_to_host()==0,"overlay readback failed");
        require(overlay(24,8,0)==255 && overlay(24,8,1)==0 && overlay(24,8,3)==255 && overlay(8,8,3)==0,"overlay coverage");
        std::puts("custom mask AOT contract passed");return 0;
    } catch (const std::exception &e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
}
