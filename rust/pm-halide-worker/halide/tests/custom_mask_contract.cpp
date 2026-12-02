#include "HalideBuffer.h"
#include "pm_custom_mask_raster.h"
#include "pm_custom_mask_overlay.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <cstdio>
using Halide::Runtime::Buffer;
static void require(bool ok,const char *message) {if (!ok) throw std::runtime_error(message);}
// Only the SourceCache fields consumed by the bridge under test.
struct SourceCache {Buffer<float> linear;Buffer<uint8_t> local_masks;bool has_local_masks=false;};
static void set_error(char *error,size_t capacity,const char *message) {
    if (error && capacity) std::snprintf(error,capacity,"%s",message);
}
static int pipeline_error(int status,char *error,size_t capacity,const char *label) {
    if (status) set_error(error,capacity,label);
    return status;
}
#include "../runtime/custom_mask_bridge.h"
int main() {
    try {
        auto source=Buffer<float>::make_interleaved(64,32,4);
        for (int y=0;y<32;++y) for (int x=0;x<64;++x) {
            source(x,y,0)=x<32?0.2f:0.8f;source(x,y,1)=source(x,y,2)=source(x,y,0);source(x,y,3)=1.0f;
        }
        auto bank=Buffer<uint8_t>::make_interleaved(32,16,8);bank.fill(17);
        auto local_masks=Buffer<uint8_t>::make_interleaved(1,1,68);local_masks.fill(0);
        Buffer<float> records(16,3);records.fill(0.0f);
        auto run=[&](int count,int visible,int invert,float amount,int slot) {
            records.set_host_dirty();auto channel=bank.sliced(2,slot);
            local_masks.set_host_dirty();
            require(pm_custom_mask_raster(source.raw_buffer(),local_masks.raw_buffer(),records.raw_buffer(),count,visible,invert,amount,channel.raw_buffer())==0,"raster failed");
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

        SourceCache cache;cache.linear=source;
        float slots[40]={};slots[1]=slots[2]=slots[4]=1;
        char error[256]={};
        auto build=[&]() {
            return pm_custom_mask_build(&cache,records.data(),1,slots,32,16,-1,bank.data(),32*16*8,
                nullptr,0,0,0,nullptr,error,sizeof(error));
        };
        const uint8_t ordinary_left=bank(8,8,7),ordinary_right=bank(24,8,7);
        require(build()==0 && bank(8,8,0)==ordinary_left && bank(24,8,0)==ordinary_right,
            "ordinary geometry unchanged with absent semantic bank");
        records.fill(0.0f);records(0,0)=5;records(2,0)=records(9,0)=1;
        require(build()!=0 && std::strstr(error,"load the existing analysis mask bank"),
            "missing semantic bank must fail actionably");
        local_masks=Buffer<uint8_t>::make_interleaved(2,2,68);
        for (int y=0;y<2;++y) for (int x=0;x<2;++x) for (int p=0;p<4;++p) for (int s=0;s<17;++s)
            local_masks(x,y,p*17+s)=p==0 && s==11?201:(p+1)*32+s;
        cache.local_masks=local_masks;cache.local_masks.set_host_dirty();cache.has_local_masks=true;
        require(build()==0 && bank(8,8,0)==128,"bridge passes cached semantic bank");
        for (int semantic=0;semantic<17;++semantic) {
            records(4,0)=semantic;
            records(3,0)=0;run(1,1,0,1,0);
            require(bank(8,8,0)==(semantic==11?201:128+semantic),"all-people semantic max");
            for (int person=0;person<4;++person) {
                records(3,0)=person+2;run(1,1,0,1,0);
                require(bank(8,8,0)==(person==0 && semantic==11?201:(person+1)*32+semantic),
                    "individual person/face semantic selection");
            }
            records(3,0)=1;run(1,1,0,1,0);
            require(bank(8,8,0)==(semantic==0?201:0),"background uses channel 11 only for whole semantic");
        }
        local_masks.fill(0);
        for (int y=0;y<2;++y) {
            local_masks(0,y,0)=255;local_masks(1,y,17)=255;
        }
        records(3,0)=records(4,0)=0;run(1,1,0,1,0);
        require(bank(0,8,0)==255 && bank(31,8,0)==255 && bank(15,8,0)==135,
            "sample each person bilinearly at pixel centers before max, clamp edges");
        local_masks.fill(0);local_masks(1,0,0)=200;local_masks(0,1,0)=40;local_masks(1,1,0)=240;
        records(3,0)=2;run(1,1,0,1,0);
        require(bank(16,8,0)==129,"semantic bilinear sampling in both axes");
        local_masks.fill(0);
        for (int y=0;y<2;++y) for (int x=0;x<2;++x) {
            local_masks(x,y,0)=128;local_masks(x,y,11)=201;
        }
        records(0,1)=1;records(2,1)=1;records(3,1)=0;records(4,1)=.5f;
        records(5,1)=1;records(6,1)=.5f;records(9,1)=1;
        run(2,1,0,1,0);require(bank(8,8,0)==128 && bank(24,8,0)==255,"semantic/geometry add");
        records(1,1)=2;run(2,1,0,1,0);
        require(bank(8,8,0)==0 && bank(24,8,0)==128,"semantic/geometry intersection");
        records(1,1)=0;
        records(0,2)=5;records(1,2)=1;records(2,2)=records(3,2)=records(9,2)=1;
        run(3,1,0,1,0);require(bank(8,8,0)==27 && bank(24,8,0)==54,"semantic/geometry add then semantic subtract");
        run(3,1,1,1,0);require(bank(8,8,0)==228 && bank(24,8,0)==201,"semantic mixed final invert");
        run(3,1,1,1,1);
        require(bank(8,8,1)==bank(8,8,0) && bank(24,8,1)==bank(24,8,0),"copied semantic components in another slot");
        records(0,1)=6;records(2,1)=1;
        run(2,1,0,1,0);require(bank(8,8,0)==127,"inverted base before further regions");
        run(3,1,0,1,0);require(bank(8,8,0)==27,"subtract reduces an already inverted base");
        records.fill(0.0f);records(0,0)=4;records(2,0)=1;
        records(3,0)=records(4,0)=records(5,0)=.8f;records(7,0)=.01f;records(8,0)=records(9,0)=1;
        run(1,1,0,1,0);
        require(bank(8,8,0)==ordinary_left && bank(24,8,0)==ordinary_right,"ordinary geometry ignores populated semantic bank");
        std::puts("custom mask AOT contract passed");return 0;
    } catch (const std::exception &e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
}
