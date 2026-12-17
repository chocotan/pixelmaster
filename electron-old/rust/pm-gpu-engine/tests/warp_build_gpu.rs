#[path = "../../test-support/reference_fixture.rs"]
mod reference_fixture;
#[path="warp_build/fixtures.rs"] mod fixtures;
#[path="warp_build/support.rs"] mod support;
#[path="warp_build/transactions.rs"] mod transactions;
use pm_gpu_engine::{GpuContext,passes::{warp_build::{WarpBuild,GeometryAnchors},s1_geometry::GeometryPass,s7_color_finish::ColorPass},texture_pool::TexturePool,uniforms::warp::WarpBuildParams};
use std::{path::PathBuf,process::{Command,Stdio},io::{BufRead,BufReader,Write}};

#[test]
#[ignore="requires selected GPU and native AOT reference; run ml/tools/verify_wgpu_warp.sh"]
fn native_warp_grid_and_s1_rgba_parity() {
    let reference=PathBuf::from(std::env::var_os("PM_WARP_REFERENCE").expect("PM_WARP_REFERENCE required"));
    let dir=PathBuf::from(std::env::var_os("PM_WARP_QA").expect("PM_WARP_QA required"));
    std::fs::create_dir_all(&dir).unwrap();let _=std::fs::remove_file(dir.join("report.json"));
    let ctx=GpuContext::new().unwrap();let build=WarpBuild::new(&ctx.device);let geom=GeometryPass::new(&ctx.device);let color=ColorPass::new(&ctx.device).unwrap();
    let (source,values)=support::source(&ctx,[83,61]);
    let source_path=dir.join("source.rgba32");std::fs::write(&source_path,bytemuck::cast_slice(&values)).unwrap();
    let mut oracle=Command::new(&reference).arg("--server").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut oracle_in=oracle.stdin.take().unwrap();let mut oracle_out=BufReader::new(oracle.stdout.take().unwrap());
    let mut pool=TexturePool::new(32*1024*1024);let mut reports=Vec::new();let mut failures=Vec::new();
    for case in fixtures::cases() {
        let params=WarpBuildParams::new(case.source,case.grid);let plan=WarpBuild::resource_plan(&params,case.anchors.count()).unwrap();
        let warp=pool.acquire(&ctx.device,plan.output).unwrap();
        // Mirrors the owner contract; transient buffers are charged until completion.
        pool.reserve_sidecars(plan.required_buffer_bytes).unwrap();
        let mut encoder=ctx.device.create_command_encoder(&Default::default());build.encode(&ctx.device,&mut encoder,&warp.texture,&params,&case.anchors).unwrap();ctx.queue.submit(Some(encoder.finish()));
        let gpu=support::read(&ctx,&warp.texture,8);pool.reserve_sidecars(0).unwrap();
        let anchor_path=dir.join(format!("{}.anchors.f32",case.name));let reference_path=dir.join(reference_fixture::name(&format!("{}.reference.f32",case.name)));let rgba_path=dir.join(reference_fixture::name(&format!("{}.reference.rgba8",case.name)));
        std::fs::write(&anchor_path,bytemuck::cast_slice(case.anchors.rows())).unwrap();std::fs::write(dir.join(format!("{}.wgpu.f32",case.name)),&gpu).unwrap();
        let args=vec![anchor_path.display().to_string(),reference_path.display().to_string(),case.source[0].to_string(),case.source[1].to_string(),case.grid[0].to_string(),case.grid[1].to_string(),case.anchors.count().to_string(),source_path.display().to_string(),"83".into(),"61".into(),"73".into(),"55".into(),rgba_path.display().to_string()];
        writeln!(oracle_in,"{}",args.join("\t")).unwrap();oracle_in.flush().unwrap();let mut status=String::new();oracle_out.read_line(&mut status).unwrap();assert_eq!(status.trim(),"0","{} native oracle",case.name);
        let native=support::floats(&std::fs::read(&reference_path).unwrap());let actual=support::floats(&gpu);
        let grid_error=actual.chunks_exact(2).zip(native.chunks_exact(2)).map(|(a,b)|((a[0]-b[0]).powi(2)+(a[1]-b[1]).powi(2)).sqrt()).fold(0_f32,f32::max);
        assert!(actual.iter().all(|v|v.is_finite()),"{} finite",case.name);
        let rgba=support::sample(&ctx,&geom,&color,&source,&warp.texture,case.source,[73,55]);let native_rgba=std::fs::read(&rgba_path).unwrap();
        std::fs::write(dir.join(format!("{}.wgpu.rgba8",case.name)),&rgba).unwrap();
        let max=rgba.iter().zip(&native_rgba).map(|(a,b)|a.abs_diff(*b)).max().unwrap();
        let mse=rgba.iter().zip(&native_rgba).map(|(a,b)|(*a as f64-*b as f64).powi(2)).sum::<f64>()/rgba.len() as f64;
        let psnr=if mse==0. {f64::INFINITY}else{10.*(255.*255./mse).log10()};
        // Binary32 rigid MLS has cancellation near coincident centroids; cap drift at 1/100 source pixel.
        let pass=grid_error<=0.01 && max<=1 && psnr>=54.;
        eprintln!("{}: grid_max={grid_error:.8}px RGBA max={max} PSNR={psnr:.4} pass={pass}",case.name);
        if !pass {failures.push(case.name.clone());}
        reports.push(format!("{{\"name\":\"{}\",\"source\":{:?},\"grid\":{:?},\"anchors\":{},\"max_displacement_error_px\":{},\"rgba_max_lsb\":{},\"rgba_psnr_db\":{},\"passed\":{}}}",case.name,case.source,case.grid,case.anchors.count(),grid_error,max,if psnr.is_finite(){psnr.to_string()}else{"null".into()},pass));
        // A regional build must equal the corresponding points of the full grid.
        let region=WarpBuildParams {field_size:[7,5],grid_origin:[3,2],..params};let rp=WarpBuild::resource_plan(&region,case.anchors.count()).unwrap();let tile=pool.acquire(&ctx.device,rp.output).unwrap();pool.reserve_sidecars(rp.required_buffer_bytes).unwrap();
        let mut e=ctx.device.create_command_encoder(&Default::default());build.encode(&ctx.device,&mut e,&tile.texture,&region,&case.anchors).unwrap();ctx.queue.submit(Some(e.finish()));let tile_values=support::floats(&support::read(&ctx,&tile.texture,8));pool.reserve_sidecars(0).unwrap();
        for y in 0..5 {for x in 0..7 {for c in 0..2 {assert_eq!(tile_values[(y*7+x)*2+c],actual[((y+2)*case.grid[0] as usize+x+3)*2+c],"region {}",case.name);}}}
        pool.discard(tile);pool.discard(warp);
    }
    drop(oracle_in);assert!(oracle.wait().unwrap().success());
    std::fs::write(dir.join("report.json"),format!("{{\"reference\":\"production pm_u4_warp_build AOT + verbatim tone_color.cpp S1 JIT\",\"device\":\"{}\",\"grid_gate_px\":0.01,\"rgba_max_gate\":1,\"rgba_psnr_gate_db\":54,\"cases\":[{}]}}",ctx.identity.name,reports.join(",\n"))).unwrap();
    assert!(failures.is_empty(),"failed native parity cases: {failures:?}");
}

#[test]
#[ignore="requires selected GPU"]
fn gpu_empty_build_is_zero() {
    let ctx=GpuContext::new().unwrap();let pass=WarpBuild::new(&ctx.device);let params=WarpBuildParams::new([100,80],[11,7]);let mut pool=TexturePool::new(8192);let plan=WarpBuild::resource_plan(&params,0).unwrap();let output=pool.acquire(&ctx.device,plan.output).unwrap();let mut encoder=ctx.device.create_command_encoder(&Default::default());pass.encode(&ctx.device,&mut encoder,&output.texture,&params,&GeometryAnchors::new(&[])).unwrap();ctx.queue.submit(Some(encoder.finish()));assert!(support::floats(&support::read(&ctx,&output.texture,8)).iter().all(|v|*v==0.));pool.discard(output);
}
