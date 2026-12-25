//! Local SXB research graphs. The production v6 RGB-mask endpoint stays independent.
#[cfg(not(target_os = "macos"))]
use super::{retouch_session_builder_with_ep, TensorElementType, ValueType};
use super::Session;
#[cfg(not(target_os = "macos"))]
use crate::session::{self, CudaExecutionPolicy};
use anyhow::{ensure, Context, Result};
use ort::value::Tensor;
#[cfg(not(target_os = "macos"))]
use sha2::{Digest, Sha256};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Base,
    Hd,
    Shadow,
}

impl Role {
    fn size(self) -> (usize, usize) {
        match self {
            Self::Base => (512, 768),
            Self::Hd => (768, 1152),
            Self::Shadow => (384, 576),
        }
    }
}

pub struct Model {
    role: Role,
    session: Session,
}

pub struct Heads {
    /// Interleaved, unbounded pixel prediction, or signed pixel delta for Shadow.
    pub rgb: Vec<[f32; 3]>,
    pub masks: Option<[Vec<f32>; 2]>,
}

impl Model {
    #[cfg(target_os = "macos")]
    pub fn load(role: Role, path: &Path, sha256: &str) -> Result<Self> {
        let _ = (role, path, sha256);
        anyhow::bail!("SXB CUDA candidate is not supported on macOS")
    }

    #[cfg(not(target_os = "macos"))]
    pub fn load(role: Role, path: &Path, sha256: &str) -> Result<Self> {
        let bytes =
            std::fs::read(path).with_context(|| format!("SXB {role:?} {}", path.display()))?;
        ensure!(
            format!("{:x}", Sha256::digest(&bytes)) == sha256,
            "SXB {role:?} SHA mismatch"
        );
        ensure!(!session::pm_ai_cpu_enabled(), "SXB candidate requires CUDA");
        let device = session::active_cuda_device_id().context("SXB CUDA device missing")?;
        ensure!(device >= 0, "invalid SXB CUDA ordinal");
        session::ensure_ort_dylib()?;
        let policy = CudaExecutionPolicy {
            strict_fp32: true,
            conv_max_workspace: false,
            // DEFAULT failed per-element checks for the base and clean shadow graphs.
            conv_algo_search: match role {
                Role::Base | Role::Shadow => session::configured_conv_algo_override()
                    .unwrap_or(ort::ep::cuda::ConvAlgorithmSearch::Heuristic),
                _ => session::configured_conv_algo_search(),
            },
        };
        let ep = session::cuda_provider_for_device(&policy, device, None);
        let session = retouch_session_builder_with_ep(Some(ep), Some(device))?
            .with_config_entry("session.disable_cpu_ep_fallback", "1")
            .map_err(|e| anyhow::anyhow!("SXB CUDA policy: {e}"))?
            .commit_from_memory(&bytes)
            .with_context(|| format!("SXB {role:?} CUDA:{device}"))?;
        let (h, w) = role.size();
        let inputs: &[(&str, i64)] = match role {
            Role::Base => &[("rgb", 3)],
            Role::Hd => &[("rgb", 3), ("m0_in", 1), ("m1_in", 1)],
            Role::Shadow => &[("rgb_clean", 3)],
        };
        let outputs: &[(&str, i64)] = if role == Role::Shadow {
            &[("shadow_rgb", 3)]
        } else {
            &[("m0", 1), ("m1", 1), ("pred_rgb", 3)]
        };
        for (ports, expected) in [(session.inputs(), inputs), (session.outputs(), outputs)] {
            ensure!(ports.len() == expected.len(), "SXB {role:?} port count");
            for &(name, c) in expected {
                let port = ports
                    .iter()
                    .find(|p| p.name() == name)
                    .with_context(|| format!("missing SXB {role:?} {name}"))?;
                ensure!(
                    matches!(port.dtype(), ValueType::Tensor { ty, shape, .. }
                    if *ty == TensorElementType::Float32 && shape[..] == [1, c, h as i64, w as i64]),
                    "SXB {role:?} {name} must be FP32 [1,{c},{h},{w}]"
                );
            }
        }
        eprintln!(
            "[sxb] {role:?} sha256={sha256} CUDA:{device} FP32 search={}",
            policy.conv_algo_label()
        );
        Ok(Self { role, session })
    }

    pub fn infer(&mut self, rgb: &[[u8; 3]], masks: Option<[Vec<f32>; 2]>) -> Result<Heads> {
        let (h, w) = self.role.size();
        let n = h * w;
        ensure!(
            rgb.len() == n && masks.is_some() == (self.role == Role::Hd),
            "SXB {:?} input mismatch",
            self.role
        );
        let mut x = vec![0.0; n * 3];
        for (i, p) in rgb.iter().enumerate() {
            for c in 0..3 {
                x[c * n + i] = (p[c] as f32 - 127.5) / 127.5;
            }
        }
        let mut trace = match self.role {
            Role::Base => capture_input("414", &x)?,
            Role::Shadow => capture_input("352", &x)?,
            Role::Hd => None,
        };
        let x = Tensor::from_array(([1, 3, h, w], x))?;
        let out = match masks {
            Some([a, b]) => {
                for m in [&a, &b] {
                    ensure!(
                        m.len() == n && m.iter().all(|v| (0.0..=1.0).contains(v)),
                        "SXB HD invalid input mask"
                    );
                }
                let m0 = Tensor::from_array(([1, 1, h, w], a))?;
                let m1 = Tensor::from_array(([1, 1, h, w], b))?;
                self.session
                    .run(ort::inputs!["rgb" => x, "m0_in" => m0, "m1_in" => m1])?
            }
            None if self.role == Role::Shadow => {
                self.session.run(ort::inputs!["rgb_clean" => x])?
            }
            None => self.session.run(ort::inputs!["rgb" => x])?,
        };
        let read = |name: &str, c: usize| -> Result<&[f32]> {
            let (shape, data) = out
                .get(name)
                .with_context(|| format!("missing SXB {name}"))?
                .try_extract_tensor::<f32>()?;
            ensure!(
                shape[..] == [1, c as i64, h as i64, w as i64]
                    && data.len() == n * c
                    && data.iter().all(|x| x.is_finite()),
                "SXB invalid output {name}"
            );
            ensure!(
                c != 1 || data.iter().all(|v| (0.0..=1.0).contains(v)),
                "SXB {name} mask outside [0,1]"
            );
            Ok(data)
        };
        let shadow = self.role == Role::Shadow;
        let p = read(if shadow { "shadow_rgb" } else { "pred_rgb" }, 3)?;
        if let Some(file) = trace.as_mut() {
            if !shadow {
                write_plane(file, read("m0", 1)?)?;
                write_plane(file, read("m1", 1)?)?;
            }
            write_plane(file, p)?;
        }
        let rgb = (0..n).map(|i| [p[i], p[n + i], p[n * 2 + i]]).collect();
        let masks = if shadow {
            None
        } else {
            Some([read("m0", 1)?.to_vec(), read("m1", 1)?.to_vec()])
        };
        Ok(Heads { rgb, masks })
    }
}

// Little-endian NCHW input followed by all unmodified graph outputs.
fn capture_input(role: &str, x: &[f32]) -> Result<Option<std::fs::File>> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let Some(root) = std::env::var_os("PM_RETOUCH_TRACE_DIR") else {
        return Ok(None);
    };
    std::fs::create_dir_all(&root)?;
    let path = Path::new(&root).join(format!(
        "sxb-{role}-{}-{:04}.f32",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = std::fs::File::create_new(path)?;
    write_plane(&mut file, x)?;
    Ok(Some(file))
}

fn write_plane(file: &mut std::fs::File, data: &[f32]) -> Result<()> {
    use std::io::Write;
    let bytes: Vec<_> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    Ok(file.write_all(&bytes)?)
}
