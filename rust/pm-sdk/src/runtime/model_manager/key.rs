use pm_cache::sha256_bytes;

const ORT_RUNTIME_DIGEST: &str = "pm-ort-runtime-v2";

/// Full model & execution-provider session key (`ModelManager` stays shared across photos,
/// switches, and decoupled `Export` transactions).
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ModelKey {
    pub preset_key: &'static str,
    pub actual_model_sha256: [u8; 32],
    pub external_weights_sha256: Option<[u8; 32]>,
    pub runtime_digest: &'static str,
    pub ep: &'static str,
    pub device_uuid: String,
    pub tiling_mode: &'static str,
    pub precision: &'static str,
    pub session_options_hash: [u8; 32],
}

impl ModelKey {
    pub fn build(
        preset_key: &'static str,
        model_sha256: [u8; 32],
        external_weights_sha256: Option<[u8; 32]>,
        cpu: bool,
        device_identity: &str,
        optimize_graph: bool,
    ) -> Self {
        Self::build_with_contract(
            preset_key,
            model_sha256,
            external_weights_sha256,
            if cpu { "cpu" } else { "cuda" },
            device_identity,
            "default",
            optimize_graph,
        )
    }

    pub fn build_with_contract(
        preset_key: &'static str,
        model_sha256: [u8; 32],
        external_weights_sha256: Option<[u8; 32]>,
        ep: &'static str,
        device_uuid: &str,
        tiling_mode: &'static str,
        optimize_graph: bool,
    ) -> Self {
        let mut opts_buf = Vec::with_capacity(96);
        opts_buf.extend_from_slice(ep.as_bytes());
        opts_buf.push(0);
        opts_buf.extend_from_slice(tiling_mode.as_bytes());
        opts_buf.push(u8::from(optimize_graph));
        opts_buf.extend_from_slice(device_uuid.as_bytes());
        Self {
            preset_key,
            actual_model_sha256: model_sha256,
            external_weights_sha256,
            runtime_digest: ORT_RUNTIME_DIGEST,
            ep,
            device_uuid: device_uuid.to_string(),
            tiling_mode,
            precision: "fp32",
            session_options_hash: sha256_bytes(&opts_buf),
        }
    }

    pub fn with_precision(mut self, precision: &'static str) -> Self {
        self.precision = precision;
        self
    }

    pub(super) fn for_device_generation(&self, generation: u64) -> Self {
        let mut key = self.clone();
        if !self.is_cpu() && generation != 1 {
            let mut options = self.session_options_hash.to_vec();
            options.extend_from_slice(&generation.to_le_bytes());
            key.session_options_hash = sha256_bytes(&options);
        }
        key
    }

    // A lazy adapter's CPU fallback is distinct from both CUDA and an explicit
    // CPU session (which may use different thread and optimization options).
    pub(super) fn cpu_fallback(&self) -> Self {
        let mut key = self.clone();
        key.ep = "cpu";
        let mut options = self.session_options_hash.to_vec();
        options.extend_from_slice(b"actual-cpu-fallback");
        key.session_options_hash = sha256_bytes(&options);
        key
    }

    pub const fn is_cpu(&self) -> bool {
        matches!(self.ep.as_bytes(), b"cpu" | b"Cpu" | b"CPU")
    }

    pub fn slot_label(&self) -> String {
        let mut hex = String::with_capacity(16);
        for b in &self.actual_model_sha256[..8] {
            hex.push_str(&format!("{b:02x}"));
        }
        let mut identity = Vec::new();
        for field in [
            self.preset_key,
            self.runtime_digest,
            self.ep,
            &self.device_uuid,
            self.tiling_mode,
            self.precision,
        ] {
            identity.extend_from_slice(&(field.len() as u64).to_le_bytes());
            identity.extend_from_slice(field.as_bytes());
        }
        identity.extend_from_slice(&self.actual_model_sha256);
        identity.push(u8::from(self.external_weights_sha256.is_some()));
        if let Some(external) = self.external_weights_sha256 {
            identity.extend_from_slice(&external);
        }
        identity.extend_from_slice(&self.session_options_hash);
        let digest = sha256_bytes(&identity);
        let identity_hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        format!(
            "{}:{}:{}:{}:{}:{}",
            self.preset_key, self.ep, self.device_uuid, self.tiling_mode, hex, identity_hex
        )
    }
}
