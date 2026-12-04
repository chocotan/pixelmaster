#include "HalideBuffer.h"
#include "pm_denoise_prepare.h"
#include "pm_denoise_gain.h"
#include "pm_denoise_finish.h"
#include "pm_denoise_accumulate.h"
#include "pm_denoise_develop.h"
#include <memory>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
using Halide::Runtime::Buffer;
namespace {
struct DenoiseCache {
    Buffer<uint16_t> raw;
    Buffer<uint32_t> pattern;
    Buffer<float> calibration,acc,next_acc,input,cleaned;
};
void check(int status) { if(status) throw std::runtime_error("denoise AOT returned error " + std::to_string(status)); }
template<class F> int guarded(char* error,size_t cap,F f) { try { f(); return 0; } catch(const std::exception& e) { if(cap) std::snprintf(error,cap,"%s",e.what()); return 1; } }
}
extern "C" int pm_denoise_create(const uint8_t* bytes,size_t len,uint32_t w,uint32_t h,const float* calibration,const uint32_t* pattern,uint32_t pw,uint32_t ph,void** handle,char* error,size_t cap) {
    return guarded(error,cap,[&] {
        if(!bytes || !calibration || !handle || w<2 || h<2 || uint64_t(w)*h>100000000 || len!=uint64_t(w)*h*2) throw std::runtime_error("invalid Bayer mapping");
        auto cache=std::make_unique<DenoiseCache>(); cache->raw=Buffer<uint16_t>(w,h);
        std::memcpy(cache->raw.data(),bytes,len); cache->raw.set_host_dirty();
        cache->calibration=Buffer<float>(28); std::memcpy(cache->calibration.data(),calibration,28*sizeof(float));
        cache->pattern=Buffer<uint32_t>(std::max(pw,1u),std::max(ph,1u)); cache->pattern.fill(0);
        if(pw && ph) std::memcpy(cache->pattern.data(),pattern,pw*ph*sizeof(uint32_t));
        *handle=cache.release();
    });
}
extern "C" void pm_denoise_destroy(void* handle) { delete static_cast<DenoiseCache*>(handle); }
extern "C" void pm_denoise_discard(void* handle) { auto* c=static_cast<DenoiseCache*>(handle); c->acc=Buffer<float>(); c->next_acc=Buffer<float>(); c->input=Buffer<float>(); c->cleaned=Buffer<float>(); }
extern "C" int pm_denoise_prepare_host(void* handle,int32_t x,int32_t y,int32_t first,float* output,char* error,size_t cap) {
    return guarded(error,cap,[&] { auto* c=static_cast<DenoiseCache*>(handle);
        if(first) { c->acc=Buffer<float>::make_interleaved(c->raw.width(),c->raw.height(),4); c->acc.fill(0); c->next_acc=Buffer<float>::make_interleaved(c->raw.width(),c->raw.height(),4); c->cleaned=Buffer<float>(); }
        c->input=Buffer<float>(512,512,4);
        check(pm_denoise_prepare(c->raw.raw_buffer(),c->calibration.raw_buffer(),c->pattern.raw_buffer(),x,y,c->input.raw_buffer()));
        check(c->input.copy_to_host()); std::memcpy(output,c->input.data(),4*512*512*sizeof(float));
    });
}
extern "C" int pm_denoise_finish_host(void* handle,const float* prediction,const int32_t* tile,const uint32_t* crop,uint32_t flip,float* output,char* error,size_t cap) {
    return guarded(error,cap,[&] { auto* c=static_cast<DenoiseCache*>(handle);
        for(size_t i=0;i<3*1024*1024;++i) if(!std::isfinite(prediction[i])) throw std::runtime_error("RawNIND returned non-finite camera RGB");
        Buffer<float> pred(const_cast<float*>(prediction),1024,1024,3), gain(3), finished(output,1024,1024,3);
        check(pm_denoise_gain(c->input.raw_buffer(),pred.raw_buffer(),tile[2],tile[3],tile[4],tile[5],gain.raw_buffer()));
        check(pm_denoise_finish(c->input.raw_buffer(),pred.raw_buffer(),gain.raw_buffer(),finished.raw_buffer()));
        check(finished.copy_to_host());
        for(size_t i=0;i<3*1024*1024;++i) if(!std::isfinite(output[i])) throw std::runtime_error("RawNIND returned non-finite normalized camera RGB");
        int x0=tile[0]*2-static_cast<int>(c->calibration(0)), y0=tile[1]*2-static_cast<int>(c->calibration(1));
        // Separate allocations preserve previous pixels on both host and device.
        check(pm_denoise_accumulate(c->acc.raw_buffer(),finished.raw_buffer(),x0,y0,tile[2],tile[3],tile[4],tile[5],c->next_acc.raw_buffer()));
        std::swap(c->acc,c->next_acc);
        if(tile[6]) { c->cleaned=Buffer<float>::make_interleaved(crop[2],crop[3],4);
            check(pm_denoise_develop(c->acc.raw_buffer(),c->calibration.raw_buffer(),flip,crop[0],crop[1],c->cleaned.raw_buffer()));
            check(c->cleaned.copy_to_host()); }
    });
}
extern "C" int pm_source_install_cleaned(void*,halide_buffer_t*,char*,size_t);
extern "C" int pm_denoise_publish(void* handle,void* source,char* error,size_t cap) {
    auto* c=static_cast<DenoiseCache*>(handle);
    if(c->cleaned.dimensions()!=3) { if(cap) std::snprintf(error,cap,"incomplete denoise job"); return 1; }
    int status=pm_source_install_cleaned(source,c->cleaned.raw_buffer(),error,cap);
    if(!status) pm_denoise_discard(handle);
    return status;
}
