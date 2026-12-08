//! Global color finishing. S5/S6 input is display-linear sRGB, alpha is straight.
use crate::uniforms::color::{ColorParams, ColorSidecars};
use crate::uniforms::local_color::LocalColorBindings;
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;

mod encode;
pub mod hdr;
mod pipeline;
#[cfg(test)]
mod tests;

pub struct ColorPass {
    native_hdr: bool,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}
