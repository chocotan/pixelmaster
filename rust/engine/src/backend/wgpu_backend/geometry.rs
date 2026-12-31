//! Product preview/viewport geometry forwarding; backend state stays locked through GPU work.
use super::*;
impl WgpuBackend {
    pub(super) fn render_geometry_region(
        &self,
        region: Option<[u32; 4]>,
        width: u32,
        height: u32,
        params: &AdjustParams,
    ) -> Result<Frame> {
        self.render_geometry(region, Some([width, height]), None, params)
    }
    pub(super) fn render_geometry_scaled_region(
        &self,
        canvas: [u32; 2],
        region: [u32; 4],
        params: &AdjustParams,
    ) -> Result<Frame> {
        self.render_geometry(Some(region), Some([region[2], region[3]]), Some(canvas), params)
    }
    pub(super) fn render_geometry_export(&self, params: &AdjustParams) -> Result<Frame> {
        self.render_geometry(None, None, None, params)
    }
    fn render_geometry(
        &self, region: Option<[u32; 4]>, requested_size: Option<[u32; 2]>,
        canvas_override: Option<[u32; 2]>,
        params: &AdjustParams,
    ) -> Result<Frame> {
        self.geometry_inputs(region,requested_size,canvas_override,params,|sidecars,packed,records,local_color,portrait| {
        let frame = self.engine.render_adjusted_roi_rgba_with_portrait(
            packed,
            sidecars,
            records,
            local_color,
            portrait,
            region,
        )?;
        Ok(Frame {
            rgba: frame.rgba,
            width: frame.width,
            height: frame.height,
            gpu_ms: frame.elapsed_ms,
            mip: frame.mip,
        })
        })
    }
    pub(super) fn render_geometry_display(&self, target: &wgpu::Texture, params: &AdjustParams,
        tile: Option<([u32; 2], [u32; 4])>) -> Result<()> {
        let canvas = tile.map(|(size, _)| size);
        let region = tile.map(|(_, rect)| rect);
        self.geometry_inputs(region,Some([target.width(),target.height()]),canvas,params,|sidecars,packed,records,local_color,portrait| {
            self.engine.render_adjusted_to_texture(packed,sidecars,records,local_color,portrait,region,target)
        })
    }
    pub(super) fn render_geometry_portrait_display(&self, target: &wgpu::Texture, params: &AdjustParams,
        tile: Option<([u32; 2], [u32; 4])>) -> Result<()> {
        let canvas = tile.map(|(size, _)| size);
        let region = tile.map(|(_, rect)| rect);
        self.geometry_inputs(region,Some([target.width(),target.height()]),canvas,params,|sidecars,packed,records,local_color,portrait| {
            self.engine.render_adjusted_to_portrait_target(packed,sidecars,records,local_color,portrait,region,target)
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_geometry_display_with_l3_transfer(
        &self,
        target: &wgpu::Texture,
        params: &AdjustParams,
        pair_ids: Option<(u64, u64)>,
        base_extent: [u32; 2],
        base_rgba8: &[u8],
        l2_rgba8: &[u8],
        clean_neighborhood: bool,
    ) -> Result<()> {
        self.geometry_inputs(
            None,
            Some(base_extent),
            None,
            params,
            |sidecars, packed, records, local_color, portrait| {
                self.engine.render_adjusted_with_l3_transfer_to_texture(
                    packed,
                    sidecars,
                    records,
                    local_color,
                    portrait,
                    pair_ids,
                    base_extent,
                    base_rgba8,
                    l2_rgba8,
                    clean_neighborhood,
                    target,
                )
            },
        )
    }
    fn geometry_inputs<T>(&self, region: Option<[u32; 4]>, requested_size: Option<[u32; 2]>,
        canvas_override: Option<[u32; 2]>, params: &AdjustParams,
        draw:impl FnOnce(&pm_gpu_engine::uniforms::color::ColorSidecars,&pm_gpu_engine::uniforms::RenderParams,&[pm_gpu_engine::uniforms::local::LocalControlRecord],
            &pm_gpu_engine::uniforms::local_color::LocalColorSidecars,&pm_gpu_engine::uniforms::portrait::PortraitParams)->Result<T>,
    )->Result<T>{
        let state = self.state()?;
        let source = state.source.context("no wgpu source loaded")?;
        let source_params=state.source_params(params)?;
        let params=&source_params;
        let [width, height] = if let Some(size) = requested_size { size } else {
            let (w, h) = params.crop.frame(crate::crop::SourceSize { width: source.width, height: source.height })
                .map_err(anyhow::Error::msg)?.native_size();
            [w, h]
        };
        ensure!(pm_render_contract::RenderExtent::preview(width, height).is_ok(),
            "SDR full-frame render exceeds the supported product envelope; bounded 100MP export is not supported");
        let output = pm_gpu_engine::export::OutputContract::from_parameters(
            &crate::HalideParameterSnapshot::new(1, *params, [])?.render_parameters())?;
        let records: Vec<_> = wgpu_params::local_records(params)?
            .into_iter()
            .map(
                |record| pm_gpu_engine::uniforms::local::LocalControlRecord {
                    mask: u32::from(record.mask),
                    semantic: u32::from(record.semantic),
                    values: record.values,
                },
            )
            .collect();
        let local_color = wgpu_params::local_color_sidecars(params)?;
        let (canvas_width, canvas_height) = if let Some([cw, ch]) = canvas_override {
            ensure!(
                pm_render_contract::RenderExtent::source(cw, ch).is_ok(),
                "scaled viewport canvas exceeds supported source envelope"
            );
            (cw, ch)
        } else if region.is_some() {
            params
                .crop
                .frame(crate::crop::SourceSize {
                    width: source.width,
                    height: source.height,
                })
                .map_err(anyhow::Error::msg)?
                .native_size()
        } else {
            (width, height)
        };
        let mut packed = wgpu_params::pack_with_geometry_for_output(
            params,
            source,
            canvas_width,
            canvas_height,
            self.engine.has_geometry_sidecar()?,
            output.format(),
        )?;
        if let Some([x, y, w, h]) = region {
            ensure!(
                x.checked_add(w).is_some_and(|n| n <= canvas_width)
                    && y.checked_add(h).is_some_and(|n| n <= canvas_height),
                "viewport exceeds output canvas"
            );
            packed.geometry.tile_origin = [x, y];
            let cw = canvas_width.max(1) as f32;
            let ch = canvas_height.max(1) as f32;
            packed.relight.region = [
                x as f32 / cw,
                y as f32 / ch,
                w as f32 / cw,
                h as f32 / ch,
            ];
        }
        let (effective_sidecars, lut_size) = state.effective_color_sidecars(params)?;
        BackendState::patch_color_params(&mut packed, &effective_sidecars, lut_size);
        self.engine.set_repair_strength(wgpu_params::repair_strength(params)?)?;
        let portrait = wgpu_params::portrait::pack(params)?;
        draw(&effective_sidecars,&packed,&records,&local_color,&portrait)
    }
}
