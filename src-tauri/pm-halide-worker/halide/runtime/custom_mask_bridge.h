// Included after SourceCache; allocations/control validation and AOT calls only.
#include "pm_custom_mask_raster.h"
#include "pm_custom_mask_overlay.h"
extern "C" int pm_custom_mask_build(void *handle,const float *records,uint32_t record_count,
    const float *slots,uint32_t width,uint32_t height,int32_t diagnostic_slot,uint8_t *bank_bytes,
    size_t bank_len,uint8_t *overlay_bytes,size_t overlay_len,uint32_t overlay_width,uint32_t overlay_height,
    const float *source_affine,char *error,size_t capacity) {
    try {
        auto *cache=static_cast<SourceCache *>(handle);
        const uint64_t pixels=uint64_t(width)*height;
        if (!cache || !records || !slots || !bank_bytes || !record_count || record_count>512 ||
            !width || !height || width>1024 || height>1024 || bank_len!=pixels*8 ||
            diagnostic_slot < -1 || diagnostic_slot>7 ||
            (diagnostic_slot>=0 && (!overlay_bytes || !source_affine || !overlay_width || !overlay_height ||
                overlay_width>1024 || overlay_height>1024 || overlay_len!=uint64_t(overlay_width)*overlay_height*4)) ||
            (diagnostic_slot<0 && overlay_len!=0)) throw std::runtime_error("invalid bounded custom mask buffers");
        for (size_t i=0;i<size_t(record_count)*16;++i) if (!std::isfinite(records[i])) throw std::runtime_error("non-finite custom mask controls");
        for (uint32_t i=0;i<record_count;++i)
            if (records[size_t(i)*16]==5.0f && !cache->has_local_masks)
                throw std::runtime_error("semantic custom mask requires AI analysis; load the existing analysis mask bank before building masks");
        Buffer<uint8_t> dummy_masks;
        Buffer<uint8_t> *local_masks=&cache->local_masks;
        if (!cache->has_local_masks) {
            dummy_masks=Buffer<uint8_t>::make_interleaved(1,1,68);dummy_masks.fill(0);
            local_masks=&dummy_masks;
        }
        auto bank=Buffer<uint8_t>::make_interleaved(bank_bytes,width,height,8);
        for (int s=0;s<8;++s) {
            const float *p=slots+s*5;
            for (int j=0;j<5;++j) if (!std::isfinite(p[j])) throw std::runtime_error("non-finite custom mask slot");
            // Check float bounds before integer conversion.
            if (p[0]<0 || p[0]>512 || p[1]<0 || p[1]>512) throw std::runtime_error("invalid custom mask slot bounds");
            const int begin=int(p[0]),count=int(p[1]);
            if (p[0]!=begin || p[1]!=count || begin+count>int(record_count) ||
                (p[2]!=0 && p[2]!=1) || (p[3]!=0 && p[3]!=1) || p[4]<0 || p[4]>1)
                throw std::runtime_error("invalid custom mask slot controls");
            Buffer<float> controls(const_cast<float *>(records)+(count?begin*16:0),16,std::max(count,1));
            controls.set_host_dirty();
            auto channel=bank.sliced(2,s);
            int status=pm_custom_mask_raster(cache->linear.raw_buffer(),local_masks->raw_buffer(),controls.raw_buffer(),count,
                int(p[2]),int(p[3]),p[4],channel.raw_buffer());
            if (status!=0) return pipeline_error(status,error,capacity,"custom mask raster");
        }
        if (bank.copy_to_host()!=0) throw std::runtime_error("custom mask bank readback failed");
        if (diagnostic_slot>=0) {
            Buffer<float> affine(6);
            for (int i=0;i<6;++i) {
                if (!std::isfinite(source_affine[i])) throw std::runtime_error("non-finite overlay affine");
                affine(i)=source_affine[i]*float(i<3?width:height)/float(i<3?cache->linear.width():cache->linear.height());
            }
            affine.set_host_dirty();
            auto rgba=Buffer<uint8_t>::make_interleaved(overlay_bytes,overlay_width,overlay_height,4);
            int status=pm_custom_mask_overlay(bank.raw_buffer(),diagnostic_slot,affine.raw_buffer(),rgba.raw_buffer());
            if (status!=0) return pipeline_error(status,error,capacity,"custom mask overlay");
            if (rgba.copy_to_host()!=0) throw std::runtime_error("custom mask overlay readback failed");
        }
        return 0;
    } catch (const std::exception &e) {set_error(error,capacity,e.what());return -1;}
    catch (...) {set_error(error,capacity,"unknown custom mask failure");return -1;}
}
