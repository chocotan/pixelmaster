use pm_gpu_engine::{passes::warp_build::{DenseWarp,GeometryAnchors,WarpBuild,SHADER}, uniforms::warp::WarpBuildParams};

#[test]
fn warp_shader_validates() {
    let module = naga::front::wgsl::parse_str(SHADER).unwrap_or_else(|e| panic!("{}",e.emit_to_string(SHADER)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all()).validate(&module).unwrap();
}

#[test]
fn dense_contract_sanitizes_only_nonfinite_and_validates_before_allocating() {
    for (w,h,v) in [(0,1,vec![]),(1,0,vec![]),(4097,1,vec![]),(1,4097,vec![]),(2,1,vec![0.;2])] {
        assert!(DenseWarp::new(w,h,&v).is_err());
    }
    let field = DenseWarp::new(2,1,&[f32::NAN,f32::INFINITY,f32::NEG_INFINITY,1e10]).unwrap();
    assert_eq!(&*field.xy,&[0.,0.,0.,1e10]);
    assert_eq!(field.required_bytes(),16);
}

#[test]
fn anchors_preserve_bits_and_bounds_follow_reference_presence_and_sentinel() {
    let anchors = GeometryAnchors::from_rows(&[[0.;4],[0.2,0.3,0.2,0.3],[f32::NAN,2.,0.,0.]]).unwrap();
    assert_eq!(anchors.count(),3);
    assert!(anchors.rows()[2][0].is_nan());
    assert_eq!(anchors.stats()[0][4].to_bits(),2);
    assert_eq!(&anchors.stats()[0][..4],&[0.,0.3,0.2,2.]);
    let b = GeometryAnchors::from_rows(&[[-5.01,0.,0.,0.],[1.;4],[2.;4]]).unwrap();
    assert_eq!(b.stats()[0][4].to_bits(),0);
    let a = GeometryAnchors::from_rows(&[[-5.,0.,0.,0.],[1.;4],[2.;4]]).unwrap();
    assert_eq!(a.stats()[0][4].to_bits(),3);
    assert!(GeometryAnchors::from_rows(&[[0.;4];3201]).is_err());
    assert_eq!(GeometryAnchors::new(&[[[0.;4];64];51]).count(),3200);
}

#[test]
fn plan_is_rg32_and_accounts_for_aligned_scratch_and_all_small_buffers() {
    let params = WarpBuildParams::new([4000,3000],[33,7]);
    let p = WarpBuild::resource_plan(&params,64).unwrap();
    assert_eq!(p.output.format,wgpu::TextureFormat::Rg32Float);
    assert_eq!(p.row_bytes,512);
    assert_eq!(p.output_texture_bytes,33*7*8);
    assert_eq!(p.required_buffer_bytes,512*7+64*16+32+48);
    assert_eq!(WarpBuild::resource_plan(&params,0).unwrap().required_buffer_bytes,512*7+16+32+48);
    assert!(WarpBuild::resource_plan(&params,3201).is_err());
    for bad in [WarpBuildParams::new([0,3000],[33,7]),WarpBuildParams::new([1,1],[4097,1]),WarpBuildParams { grid_origin: [33,0],..params }] { assert!(bad.validate().is_err()); }
}

#[test]
fn cache_covers_source_revision_anchor_bits_and_every_region_field() {
    let p=WarpBuildParams::new([1000,800],[40,30]);
    let a=GeometryAnchors::from_rows(&[[0.2,0.3,0.4,0.5]]).unwrap();
    let key=WarpBuild::cache_key(&p,&a,0x1_0000_0001,2);
    assert_ne!(key,WarpBuild::cache_key(&p,&a,1,2));
    assert_ne!(key,WarpBuild::cache_key(&p,&a,0x1_0000_0001,3));
    for i in 0..4 { let mut rows=a.rows().to_vec(); rows[0][i]+=0.00001; assert_ne!(key,WarpBuild::cache_key(&p,&GeometryAnchors::from_rows(&rows).unwrap(),0x1_0000_0001,2)); }
    for i in 0..8 {
        let mut q=p;
        match i/2 { 0=>q.source_size[i%2]+=1,1=>q.field_size[i%2]+=1,2=>q.grid_size[i%2]+=1,_=>q.grid_origin[i%2]+=1 }
        assert_ne!(key,WarpBuild::cache_key(&q,&a,0x1_0000_0001,2));
    }
}
