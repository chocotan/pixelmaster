use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

struct TestDirectory(PathBuf);
impl TestDirectory {
    fn new() -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/next_optimizations/model_manager/source_loader",
        );
        let path = root.join(format!(
            "test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path)?;
        Ok(Self(path))
    }
    fn write(&self, name: &str, bytes: &[u8]) -> Result<PathBuf> {
        let path = self.0.join(name);
        std::fs::write(&path, bytes)?;
        Ok(path)
    }
}
impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// Tiny ONNX Add([3], initializer [2]) fixtures encoded from the protobuf schema.
// Keep generated model/initializer files in QA only, never commit binary weights.
fn varint(mut value: u64) -> Vec<u8> {
    let mut bytes = Vec::new();
    while value >= 128 {
        bytes.push((value as u8) | 128);
        value >>= 7;
    }
    bytes.push(value as u8);
    bytes
}
fn integer(field: u64, value: u64) -> Vec<u8> {
    [varint(field << 3), varint(value)].concat()
}
fn message(field: u64, bytes: impl AsRef<[u8]>) -> Vec<u8> {
    let bytes = bytes.as_ref();
    [
        varint((field << 3) | 2),
        varint(bytes.len() as u64),
        bytes.to_vec(),
    ]
    .concat()
}
fn info(name: &str) -> Vec<u8> {
    let shape = message(1, integer(1, 1));
    let tensor_type = [integer(1, 1), message(2, shape)].concat();
    [message(1, name), message(2, message(1, tensor_type))].concat()
}
fn graph(external: bool) -> Vec<u8> {
    let node = [
        message(1, "x"),
        message(1, "bias"),
        message(2, "y"),
        message(4, "Add"),
    ]
    .concat();
    let mut tensor = [integer(1, 1), integer(2, 1), message(8, "bias")].concat();
    if external {
        for (key, value) in [
            ("location", "weights.bin"),
            ("offset", "0"),
            ("length", "4"),
        ] {
            tensor.extend(message(13, [message(1, key), message(2, value)].concat()));
        }
        tensor.extend(integer(14, 1));
    } else {
        tensor.extend(message(9, 2.0f32.to_le_bytes()));
    }
    let graph = [
        message(1, node),
        message(2, "source-loader-test"),
        message(5, tensor),
        message(11, info("x")),
        message(12, info("y")),
    ]
    .concat();
    [integer(1, 8), message(7, graph), message(8, integer(2, 13))].concat()
}
fn external_source(graph: ModelData, weights: ModelData) -> ModelSource {
    ModelSource {
        graph,
        external_initializers: vec![ExternalInitializer {
            name: "weights.bin".into(),
            data: weights,
        }],
    }
}
fn cpu() -> Result<SessionBuilder> {
    crate::session::ensure_ort_dylib()?;
    Ok(Session::builder()?
        .with_no_environment_execution_providers()
        .map_err(|error| anyhow::anyhow!("CPU environment policy: {error:?}"))?
        .with_execution_providers([ort::ep::CPU::default().build().error_on_failure()])
        .map_err(|error| anyhow::anyhow!("CPU provider: {error:?}"))?
        .with_intra_threads(1)
        .map_err(|error| anyhow::anyhow!("CPU threads: {error:?}"))?)
}
fn run(session: &mut Session) -> Result<Vec<f32>> {
    let input = ort::value::Tensor::from_array(([1usize], vec![3.0f32]))?;
    let outputs = session.run(ort::inputs!["x" => input])?;
    Ok(outputs["y"].try_extract_tensor::<f32>()?.1.to_vec())
}

#[test]
fn content_identity_matches_file_and_memory_without_a_fake_path() -> Result<()> {
    let directory = TestDirectory::new()?;
    let bytes = graph(false);
    let path = directory.write("graph.onnx", &bytes)?;
    let disk = ModelLoader::new(ModelSource::file(&path))?;
    let memory = ModelLoader::new(ModelSource::memory(bytes.clone().into()))?;
    assert_eq!(
        disk.identity().graph_sha256,
        pm_cache::FileStamp::from_path(&path)?.digest()
    );
    assert_eq!(
        memory.identity().graph_sha256,
        <[u8; 32]>::from(Sha256::digest(&bytes))
    );
    assert_eq!(disk.source().file_path(), Some(path.as_path()));
    assert!(memory.source().file_path().is_none());
    let changed = ModelLoader::new(ModelSource::memory(
        b"different actual payload".as_slice().into(),
    ))?;
    assert_ne!(memory.identity().sha256(), changed.identity().sha256());
    fn assert_send<T: Send>() {}
    assert_send::<ModelLoader>();
    assert_send::<Session>();
    Ok(())
}

#[test]
fn external_identity_tracks_names_bytes_and_not_storage_or_injection_order() -> Result<()> {
    let directory = TestDirectory::new()?;
    let model = graph(true);
    let model_file = directory.write("graph.onnx", &model)?;
    let weights = 2.0f32.to_le_bytes();
    let weight_file = directory.write("explicit-weight-source.dat", &weights)?;
    let disk = ModelLoader::new(external_source(
        ModelData::File(model_file.clone()),
        ModelData::File(weight_file.clone()),
    ))?;
    let memory = ModelLoader::new(external_source(
        ModelData::Memory(model.into()),
        ModelData::Memory(weights.as_slice().into()),
    ))?;
    assert_eq!(
        disk.identity(),
        &ModelSourceIdentity {
            graph_sha256: pm_cache::FileStamp::from_path(&model_file)?.digest(),
            external_initializers: vec![ExternalInitializerIdentity {
                name: "weights.bin".into(),
                sha256: pm_cache::FileStamp::from_path(&weight_file)?.digest(),
            }],
        }
    );
    let mut changed = memory.source().clone();
    changed.external_initializers[0].data =
        ModelData::Memory(3.0f32.to_le_bytes().as_slice().into());
    assert_ne!(
        memory.identity().sha256(),
        ModelLoader::new(changed)?.identity().sha256()
    );
    let mut a = memory.source().clone();
    a.external_initializers.push(ExternalInitializer {
        name: "sub/second.bin".into(),
        data: ModelData::Memory(vec![1].into()),
    });
    let mut b = a.clone();
    b.external_initializers.reverse();
    assert_eq!(
        ModelLoader::new(a.clone())?.identity(),
        ModelLoader::new(b)?.identity()
    );
    let before_rename = ModelLoader::new(a.clone())?.identity().sha256();
    a.external_initializers[0].name = "renamed.bin".into();
    assert_ne!(ModelLoader::new(a)?.identity().sha256(), before_rename);
    Ok(())
}

#[test]
fn rejects_duplicate_traversal_and_non_normalized_external_names() {
    for name in [
        "",
        "/absolute",
        "../weights.bin",
        "nested/../weights.bin",
        "./weights.bin",
        "nested//weights.bin",
        "nested/",
        "C:/weights.bin",
        "nested\\weights.bin",
        "weights\0.bin",
    ] {
        let mut source = external_source(
            ModelData::Memory(vec![1].into()),
            ModelData::Memory(vec![2].into()),
        );
        source.external_initializers[0].name = name.into();
        assert!(ModelLoader::new(source).is_err(), "accepted {name:?}");
    }
    let mut duplicate = external_source(
        ModelData::Memory(vec![1].into()),
        ModelData::Memory(vec![2].into()),
    );
    duplicate
        .external_initializers
        .push(duplicate.external_initializers[0].clone());
    assert!(ModelLoader::new(duplicate).is_err());
}

#[test]
fn rejects_empty_and_missing_graph_or_declared_weights() -> Result<()> {
    let directory = TestDirectory::new()?;
    let empty = directory.write("empty.onnx", &[])?;
    for source in [
        ModelSource::file(empty),
        ModelSource::file(&directory.0),
        ModelSource::file(directory.0.join("missing.onnx")),
        ModelSource::memory(Arc::from([])),
    ] {
        assert!(ModelLoader::new(source).is_err());
    }
    for weights in [
        ModelData::Memory(Arc::from([])),
        ModelData::File(directory.0.join("missing.bin")),
    ] {
        assert!(ModelLoader::new(external_source(
            ModelData::Memory(graph(true).into()),
            weights
        ))
        .is_err());
    }
    Ok(())
}

#[test]
fn file_version_guard_rejects_changed_graph_and_external_weights() -> Result<()> {
    let directory = TestDirectory::new()?;
    let path = directory.write("graph.onnx", &graph(true))?;
    let weights = directory.write("explicit-weight-source.dat", &2.0f32.to_le_bytes())?;
    let source = external_source(
        ModelData::File(path.clone()),
        ModelData::File(weights.clone()),
    );
    let loader = ModelLoader::new(source.clone())?;
    std::fs::write(&weights, 3.0f32.to_le_bytes())?;
    assert!(loader.ensure_current().is_err());
    let loader = ModelLoader::new(source)?;
    std::fs::write(&path, b"changed graph")?;
    assert!(loader.ensure_current().is_err());
    Ok(())
}

#[test]
#[ignore = "requires a local ORT dylib; explicit CPU EP only"]
fn actual_cpu_file_memory_external_equivalence_and_buffer_lifetime() -> Result<()> {
    let directory = TestDirectory::new()?;
    let path = directory.write("embedded.onnx", &graph(false))?;
    let mut file = ModelLoader::new(ModelSource::file(path))?.load(cpu()?)?;
    let mut memory = ModelLoader::new(ModelSource::memory(graph(false).into()))?.load(cpu()?)?;
    assert_eq!(run(&mut file)?, vec![5.0]);
    assert_eq!(run(&mut file)?, run(&mut memory)?);
    let path = directory.write("external.onnx", &graph(true))?;
    let weights_path = directory.write("explicit-weight-source.dat", &2.0f32.to_le_bytes())?;
    for model in [ModelData::File(path), ModelData::Memory(graph(true).into())] {
        for weights in [
            ModelData::File(weights_path.clone()),
            ModelData::Memory(2.0f32.to_le_bytes().as_slice().into()),
        ] {
            let mut session =
                ModelLoader::new(external_source(model.clone(), weights))?.load(cpu()?)?;
            assert_eq!(run(&mut session)?, vec![5.0]);
        }
    }
    let bytes: Arc<[u8]> = 2.0f32.to_le_bytes().as_slice().into();
    let weak = Arc::downgrade(&bytes);
    let mut session = {
        let loader = ModelLoader::new(external_source(
            ModelData::Memory(graph(true).into()),
            ModelData::Memory(bytes),
        ))?;
        loader.load(cpu()?)?
    };
    assert!(weak.upgrade().is_none());
    assert_eq!(run(&mut session)?, vec![5.0]);
    println!("CPU file/memory/explicit external sources all output [5]; session works after source and injected buffers drop");
    Ok(())
}

#[test]
#[ignore = "requires a local ORT dylib; explicit CPU EP only"]
fn actual_cpu_invalid_missing_external_and_stale_files_fail() -> Result<()> {
    let directory = TestDirectory::new()?;
    let invalid = directory.write("invalid.onnx", b"invalid ONNX")?;
    for source in [
        ModelSource::file(invalid),
        ModelSource::memory(b"invalid ONNX".as_slice().into()),
    ] {
        assert!(ModelLoader::new(source)?.load(cpu()?).is_err());
    }
    let external = directory.write("external.onnx", &graph(true))?;
    for source in [
        ModelSource::file(external),
        ModelSource::memory(graph(true).into()),
    ] {
        assert!(ModelLoader::new(source)?.load(cpu()?).is_err());
    }
    let path = directory.write("stale.onnx", &graph(false))?;
    let loader = ModelLoader::new(ModelSource::file(&path))?;
    std::fs::write(&path, b"changed source")?;
    assert!(loader
        .load(cpu()?)
        .unwrap_err()
        .to_string()
        .contains("artifact changed"));
    let weights = directory.write("explicit.dat", &2.0f32.to_le_bytes())?;
    let loader = ModelLoader::new(external_source(
        ModelData::Memory(graph(true).into()),
        ModelData::File(weights.clone()),
    ))?;
    std::fs::remove_file(weights)?;
    assert!(loader.load(cpu()?).is_err());
    println!("CPU invalid graphs, missing external initializers, changed graph and removed explicit weights all fail");
    Ok(())
}

#[test]
#[ignore = "requires a local ORT dylib; explicit CPU EP only"]
fn actual_cpu_retouch_file_loader_keeps_optimized_cache_and_invalidation() -> Result<()> {
    use crate::retouch_endpoint::{RetouchEndpointModel, RetouchPaths, RetouchPreset};
    let directory = TestDirectory::new()?;
    let path = directory.write("retouch.onnx", &graph(false))?;
    let mut model =
        RetouchEndpointModel::new_research(RetouchPreset::HairFlyaway, RetouchPaths::from_model(&path))?;
    model.prewarm_shape(16, 16)?;
    assert!(model.session_loaded());
    model.unload_session();
    model.set_cache_dir(Some(directory.0.clone()));
    model.prewarm_shape(16, 16)?;
    let cache_files = || -> Result<Vec<PathBuf>> {
        Ok(std::fs::read_dir(directory.0.join("optimized-retouch"))?
            .map(|entry| entry.map(|entry| entry.path()))
            .filter(|entry| match entry {
                Ok(path) => path.extension().and_then(|value| value.to_str()) != Some("lock"),
                Err(_) => true,
            })
            .collect::<std::io::Result<Vec<_>>>()?)
    };
    let cached = cache_files()?;
    assert_eq!(cached.len(), 1);
    assert_eq!(
        cached[0].extension().and_then(|value| value.to_str()),
        Some("ort")
    );
    model.unload_session();
    model.prewarm_shape(16, 16)?;
    assert_eq!(cache_files()?, cached);
    std::fs::write(&path, b"invalid replacement")?;
    model.actual_model_sha256()?;
    assert!(!model.session_loaded());
    assert!(model.prewarm_shape(16, 16).is_err());
    println!("Retouch real file load, optimized cache creation/reuse and changed-file session invalidation verified on CPU");
    Ok(())
}
