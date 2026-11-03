// Include the bridge to inspect opaque-cache ownership without adding a product ABI.
#include "pm_u5_prepare_portraiture.h"
#include <stdexcept>
static bool fail_preparation=false,throw_preparation=false;
static auto contract_prepare=[](auto... args) {
  if(throw_preparation) throw std::runtime_error("injected preparation exception");
  return fail_preparation ? -1 : pm_u5_prepare_portraiture(args...);
};
#define pm_u5_prepare_portraiture contract_prepare
#include "../runtime/source_bridge.cpp"
#undef pm_u5_prepare_portraiture
#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>

static void require(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}

static std::vector<float> neutral_parameters() {
  std::vector<float> p(1792, 0.0f);
  for (int i : {10, 11, 13, 17, 148, 165}) p[i] = 1.0f;
  p[28]=220; p[34]=40; p[37]=50; p[149]=25; p[156]=50; p[167]=50; p[1719]=0.5f;
  for (int c=0;c<3;++c) {
    const int base=118+c*5;
    p[base+1]=p[base+2]=p[base+4]=1;
    p[133+c*3+c]=1;
  }
  p[154]=63;
  return p;
}

static std::atomic<size_t> allocated_bytes{0}, peak_bytes{0};
static void *track_malloc(void *, size_t bytes) {
  void *base=nullptr;
  if (posix_memalign(&base,64,bytes+64)!=0) return nullptr;
  *static_cast<size_t *>(base)=bytes;
  const size_t current=allocated_bytes.fetch_add(bytes)+bytes;
  size_t peak=peak_bytes.load();
  while(current>peak && !peak_bytes.compare_exchange_weak(peak,current)) {}
  return static_cast<uint8_t *>(base)+64;
}
static void track_free(void *,void *pointer) {
  if(!pointer) return;
  auto *base=static_cast<uint8_t *>(pointer)-64;
  allocated_bytes.fetch_sub(*reinterpret_cast<size_t *>(base));
  std::free(base);
}

static void run_case(int width, int height, const std::vector<uint16_t> &source,
                     int source_width=0,int source_height=0,bool raw_hdr=false) {
  char error[1024]={};
  void *handle=nullptr;
  auto check=[&](int status) {if (status) throw std::runtime_error(error);};
  check(pm_u3_source_cache_create(reinterpret_cast<const uint8_t *>(source.data()),
      source.size()*2,source_width ? source_width : width,source_height ? source_height : height,0,&handle,error,sizeof(error)));
  std::unique_ptr<SourceCache> cache(static_cast<SourceCache *>(handle));
  auto p=neutral_parameters();
  if(raw_hdr) {p[1733]=p[1741]=1;p[1734]=2;}
  int canvas_w=width,canvas_h=height;
  const int face_width=source_width ? std::min(width,512) : width;
  const int face_height=source_width ? std::max(1,height*face_width/width) : height;
  std::vector<uint8_t> face(size_t(face_width)*face_height*4,0);
  for(int y=0;y<face_height;++y) for(int x=0;x<face_width;++x) {
    face[(size_t(y)*face_width+x)*4]=uint8_t(60+(x*17+y*13)%196);
    face[(size_t(y)*face_width+x)*4+1]=uint8_t((x*7+y*3)%210);
  }
  auto load_face=[&] {check(pm_u4_source_cache_load_byte_sidecar(handle,0,face.data(),face.size(),face_width,face_height,4,error,sizeof(error)));};
  load_face();
  auto render=[&](int purpose,int x,int y,int w,int h) {
    const size_t bytes_per_pixel=p[1741]==1 ? 16 : 4;
    std::vector<uint8_t> result(size_t(w)*h*bytes_per_pixel);
    check(pm_u5_source_cache_render_region(handle,p.data(),p.size(),purpose,w,h,x,y,canvas_w,canvas_h,192,
        result.data(),result.size(),error,sizeof(error)));
    return result;
  };
  auto compare=[&] {
    const auto start=std::chrono::steady_clock::now();
    const size_t bpp=p[1741]==1 ? 16 : 4;
    const int tw=width>1024 ? 1024 : 67,th=height>1024 ? 1018 : 53;
    const bool tiled_reference=width>4096 || height>8192 || uint64_t(width)*height>25165824;
    std::cout << "phase=" << (tiled_reference ? "fallback-tiles" : "original-whole") << std::endl;
    peak_bytes=allocated_bytes.load();
    std::vector<uint8_t> whole;
    if(tiled_reference) {
      whole.resize(size_t(width)*height*bpp);
      cache->clear_prepared();fail_preparation=true;
      for(int y=0;y<height;y+=th) for(int x=0;x<width;x+=tw) {
        const int w=std::min(tw,width-x),h=std::min(th,height-y);
        auto tile=render(1,x,y,w,h);
        require(cache->prepared_parameters.empty(),"original tiled reference prepared a cache");
        for(int row=0;row<h;++row)
          std::memcpy(whole.data()+(size_t(y+row)*width+x)*bpp,tile.data()+size_t(row)*w*bpp,size_t(w)*bpp);
      }
      fail_preparation=false;
    } else whole=render(1,0,0,width,height);
    const auto whole_peak=peak_bytes.load();
    const auto whole_done=std::chrono::steady_clock::now();
    peak_bytes=allocated_bytes.load();
    require(cache->prepared_parameters.empty(),"whole export prepared a cache");
    std::cout << "phase=prepared-tiles" << std::endl;
    uint64_t prepared_device=0;
    const uint8_t *prepared_host=nullptr;
    int existing_hdr_partition_differences=0;
    for(int y=0;y<height;y+=th) for(int x=0;x<width;x+=tw) {
      const int w=std::min(tw,width-x),h=std::min(th,height-y);
      auto tile=render(1,x,y,w,h);
      require(!cache->prepared_parameters.empty(),"tiled export failed to prepare");
      if (!prepared_host) {
        prepared_host=cache->prepared_portraiture.data();
        prepared_device=cache->prepared_portraiture.raw_buffer()->device;
      } else {
        require(prepared_host==cache->prepared_portraiture.data(),"tile replaced prepared host buffer");
        require(prepared_device==cache->prepared_portraiture.raw_buffer()->device,"tile replaced prepared device buffer");
      }
      if(bpp==16 && !tiled_reference) {
        // Existing CPU HDR can differ by a few ULPs across tile partitions.
        // Compare the exact old entrypoint at the same region, without changing
        // product code or weakening float equality to a tolerance.
        auto retained_rgb=std::move(cache->prepared_portraiture);
        auto retained_key=std::move(cache->prepared_parameters);
        cache->prepared_parameters.clear();fail_preparation=true;
        auto legacy=render(1,x,y,w,h);
        fail_preparation=false;
        cache->prepared_portraiture=std::move(retained_rgb);
        cache->prepared_parameters=std::move(retained_key);
        require(legacy==tile,"prepared HDR differs from original same-region HDR");
      }
      bool differs_from_whole=false;
      for(int row=0;row<h;++row) {
        const auto *actual=tile.data()+size_t(row)*w*bpp;
        const auto *expected=whole.data()+(size_t(y+row)*width+x)*bpp;
        if(std::memcmp(actual,expected,size_t(w)*bpp)!=0) {
          require(bpp==16 && !tiled_reference,"prepared tile differs from original same-region reference");
          differs_from_whole=true;
        }
      }
      existing_hdr_partition_differences+=differs_from_whole;
    }
    const size_t tiled_peak=peak_bytes.load()+size_t(width)*height*3;
    if(width>1024 && prepared_device==0) require(tiled_peak<=whole_peak,"prepared scratch plus RGB exceeds original full-frame scratch");
    std::cout << width << 'x' << height << " hdr=" << (bpp==16)
              << " original_baseline_tiled=" << tiled_reference
              << " existing_hdr_partition_differences=" << existing_hdr_partition_differences
              << " whole_scratch_bytes=" << whole_peak << " prepared_scratch_plus_rgb_bytes=" << tiled_peak
              << " whole_ms=" << std::chrono::duration<double,std::milli>(whole_done-start).count()
              << " prepared_tiles_ms=" << std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-whole_done).count() << std::endl;
    if(source_width && !tiled_reference) {
      std::cout << "phase=fallback-tiles" << std::endl;
      cache->clear_prepared(); fail_preparation=true;
      const auto fallback_start=std::chrono::steady_clock::now();
      for(int y=0;y<height;y+=th) for(int x=0;x<width;x+=tw) {
        const int w=std::min(tw,width-x),h=std::min(th,height-y);
        auto tile=render(1,x,y,w,h);
        require(cache->prepared_parameters.empty(),"failed preparation committed a key");
        for(int row=0;row<h;++row)
          require(std::memcmp(tile.data()+size_t(row)*w*bpp,whole.data()+(size_t(y+row)*width+x)*bpp,size_t(w)*bpp)==0,
              "fallback tile differs from original whole export");
      }
      fail_preparation=false;
      std::cout << "original_fallback_tiles_ms=" << std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-fallback_start).count() << std::endl;
    }
  };
  compare();
  if(source_width) return;
  check(halide_reuse_device_allocations(nullptr,true));
  p[1791]=5;fail_preparation=true;
  render(1,0,0,67,53);
  require(cache->prepared_parameters.empty(),"failed preparation reused old parameters");
  require(halide_can_reuse_device_allocations(nullptr),"failed preparation changed allocation pool state");
  fail_preparation=false;
  p[1791]=6;throw_preparation=true;
  render(1,0,0,67,53);
  require(cache->prepared_parameters.empty(),"exception committed a prepared key");
  require(halide_can_reuse_device_allocations(nullptr),"preparation exception changed allocation pool state");
  throw_preparation=false;
  p[1791]=7; render(1,0,0,67,53);
  require(cache->prepared_parameters[1791]==7,"full parameter block did not invalidate");
  require(halide_can_reuse_device_allocations(nullptr),"successful preparation changed allocation pool state");
  p[168]=9;render(1,0,0,67,53);
  require(cache->prepared_parameters[168]==9,"original parameter snapshot bytes were omitted from key");
  auto mutation=cache->mutation_generation;
  load_face();
  require(cache->prepared_parameters.empty() && cache->mutation_generation!=mutation,"face mutation retained stale cache");
  compare();
  float anchors[4]={float(width)/2,float(height)/2,1.25f,-0.75f};
  check(pm_u4_source_cache_load_geometry(handle,anchors,4,error,sizeof(error)));
  require(cache->prepared_parameters.empty(),"warp mutation retained stale cache");
  p[1770]=1; p[1771]=float(width-9);p[1772]=3;p[1773]=2;
  p[1774]=-2;p[1775]=float(height-7);p[1776]=4;
  p[145]=14; p[174]=1;p[175]=96;p[185]=50;
  const auto without_local_mask=render(1,0,0,width,height);
  std::vector<uint8_t> masks(size_t(width)*height*68,100);
  check(pm_u4_source_cache_load_local_tone(handle,3,masks.data(),masks.size(),width,height,68,error,sizeof(error)));
  const auto modern_local=render(1,0,0,width,height);
  require(without_local_mask!=modern_local,"local mask fixture did not affect rendered pixels");
  compare();
  const auto modern_generation=cache->local_mask_generation;
  std::vector<uint8_t> subject(size_t(width)*height,255);
  check(pm_u4_source_cache_load_local_tone(handle,1,subject.data(),subject.size(),width,height,1,error,sizeof(error)));
  require(cache->has_local_masks,"SubjectMask update erased modern local bank");
  require(cache->local_mask_generation!=modern_generation && cache->prepared_parameters.empty(),"SubjectMask update did not invalidate caches");
  require(modern_local==render(1,0,0,width,height),"SubjectMask update changed modern local bank pixels");
  std::vector<uint8_t> legacy(size_t(width)*height,0);
  render(1,0,0,67,53);
  check(pm_u4_source_cache_load_local_tone(handle,3,legacy.data(),legacy.size(),width,height,1,error,sizeof(error)));
  require(!cache->has_local_masks && cache->prepared_parameters.empty(),"legacy LocalTone did not replace modern bank");
  require(without_local_mask==render(1,0,0,width,height),"legacy LocalTone did not take priority over SubjectMask");
  std::fill(legacy.begin(),legacy.end(),255);
  check(pm_u4_source_cache_load_local_tone(handle,3,legacy.data(),legacy.size(),width,height,1,error,sizeof(error)));
  require(without_local_mask!=render(1,0,0,width,height),"legacy LocalTone fixture did not affect pixels");
  compare();
  check(pm_u4_source_cache_load_local_tone(handle,3,masks.data(),masks.size(),width,height,68,error,sizeof(error)));
  require(modern_local==render(1,0,0,width,height),"modern bank did not replace legacy LocalTone");
  compare();
  check(cache->linear.copy_to_host());
  auto cleaned=cache->linear.copy();
  check(pm_source_install_cleaned(handle,cleaned.raw_buffer(),error,sizeof(error)));
  require(cache->prepared_parameters.empty(),"cleaned mutation retained stale cache");
  p[1732]=0.6f;
  compare();
  std::vector<uint8_t> custom(size_t(width)*height,128);
  check(pm_u4_source_cache_load_custom_mask(handle,custom.data(),custom.size(),width,height,1,error,sizeof(error)));
  require(cache->prepared_parameters.empty(),"custom mask mutation retained stale cache");
  compare();
  std::vector<float> curves(110*256*4);
  for(size_t i=0;i<curves.size();++i) curves[i]=float((i/4)%256)/255;
  check(pm_u4_source_cache_load_float_sidecar(handle,5,curves.data(),curves.size(),error,sizeof(error)));
  require(cache->prepared_parameters.empty(),"curve mutation retained stale cache");
  compare();
  const auto without_repair=render(1,0,0,width,height);
  std::vector<uint8_t> repair(256*8*4,0);
  auto put=[&](int offset,uint32_t value) {for(int i=0;i<4;++i) repair[offset+i]=uint8_t(value>>(i*8));};
  std::memcpy(repair.data(),kInpaintMagic,8);
  put(8,2);put(12,552);put(16,width);put(20,height);put(24,1);put(28,1);put(32,1);
  const uint32_t patch[8]={uint32_t(width/3),uint32_t(height/3),8,6,2,2,8,6};
  for(int i=0;i<8;++i) put(40+i*4,patch[i]);
  for(int y=2;y<8;++y) for(int x=2;x<10;++x) {
    const int offset=(y*256+x)*4;
    repair[offset]=230;repair[offset+1]=40;repair[offset+2]=110;repair[offset+3]=255;
  }
  render(1,0,0,67,53);
  check(pm_u6_source_cache_load_inpaint(handle,repair.data(),repair.size(),256,8,4,1,error,sizeof(error)));
  require(cache->prepared_parameters.empty(),"repair mutation retained stale cache");
  require(without_repair!=render(1,0,0,width,height),"repair fixture did not affect rendered pixels");
  compare();
  canvas_w=width+1;
  const auto wider=render(1,0,0,canvas_w,canvas_h);
  const auto wider_tile=render(1,0,0,67,53);
  require(cache->prepared_geometry[0]==uint32_t(canvas_w),"canvas geometry did not invalidate prepared cache");
  for(int row=0;row<53;++row)
    require(std::memcmp(wider_tile.data()+size_t(row)*67*4,wider.data()+size_t(row)*canvas_w*4,67*4)==0,
        "changed-canvas prepared tile differs from original whole export");
  canvas_w=width;
  p[1733]=p[1741]=1;p[1734]=2;
  compare();
  check(pm_u3_source_cache_trim_device(handle,error,sizeof(error)));
  require(cache->prepared_parameters.empty(),"trim retained prepared cache");
  compare();
  require(!halide_can_reuse_device_allocations(nullptr),"preparation overrode idle trim allocation policy");
  p[1741]=p[1733]=0;
  std::fill(face.begin(),face.end(),0);load_face();
  compare();
  const auto zero_coverage=render(1,0,0,width,height);
  p[154]=0;
  require(zero_coverage==render(1,0,0,width,height),"zero face coverage changed Portraiture pixels");
  render(1,0,0,67,53);
  require(cache->prepared_parameters.empty(),"zero Portraiture prepared a cache");
  p[154]=63;render(0,0,0,67,53);
  require(cache->prepared_parameters.empty(),"preview prepared a cache");
}

int main(int argc,char **argv) {
  try {
    halide_set_custom_malloc(track_malloc);
    halide_set_custom_free(track_free);
    if(argc==4 || argc==6 || argc==7) {
      const int w=std::stoi(argv[2]),h=std::stoi(argv[3]);
      std::vector<uint16_t> source(size_t(w)*h*4);
      std::ifstream file(argv[1],std::ios::binary);
      require(bool(file.read(reinterpret_cast<char *>(source.data()),source.size()*2)),"cannot read developed RAW f16");
      run_case(argc>=6 ? std::stoi(argv[4]) : w,argc>=6 ? std::stoi(argv[5]) : h,source,w,h,argc==7 && std::string(argv[6])=="hdr");
    } else {
      for(auto extent : {std::pair<int,int>{127,95},{128,96}}) {
        std::vector<uint16_t> source(size_t(extent.first)*extent.second*4);
        for(size_t i=0;i<source.size();++i) source[i]=i%4==3 ? 0x3c00 : uint16_t(0x2800+(i*197)%4096);
        run_case(extent.first,extent.second,source);
      }
    }
    std::cout << "Native SourceCache prepared Portraiture contracts PASS\n";
    return 0;
  } catch(const std::exception &exception) {std::cerr<<exception.what()<<'\n';return 1;}
}
