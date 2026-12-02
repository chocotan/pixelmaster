#!/usr/bin/env python3
"""Build a relocatable local SDK distribution from already built binaries.
No models are copied. Existing output directories are never deleted/replaced.
"""
import argparse,hashlib,json,platform,shutil,subprocess,tomllib
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    repo=Path(__file__).resolve().parents[1]
    workers=args.workers.resolve();out=args.out.resolve()
    if out.exists():parser.error(f'output already exists: {out}; choose a fresh destination')
    required={
        'bin/pixelmaster':repo/'rust/target/release/pixelmaster',
        'lib/libpm_sdk_capi.so':repo/'rust/target/release/libpm_sdk_capi.so',
        'node/native/pm_napi.node':repo/'rust/target/release/libpm_napi.so',
        'include/pm_sdk.h':repo/'rust/pm-sdk-capi/include/pm_sdk.h',
        'examples/render.c':repo/'rust/pm-sdk-capi/examples/render.c',
        'examples/render.py':repo/'rust/pm-sdk-capi/examples/render.py',
        'README.md':repo/'sdk/README.md',
        'docs/model-provenance.md':repo/'docs/08-模型来源与合规清单.md',
        'docs/c-api.md':repo/'rust/pm-sdk-capi/README.md',
        'docs/cli.md':repo/'rust/pm-sdk-cli/README.md',
    }
    for backend in ['cuda','opencl','cpu']:
        worker=workers/f'pm-halide-worker-{backend}'
        if worker.is_file():required[f'runtime/workers/{worker.name}']=worker
    if not any(k.startswith('runtime/workers/') for k in required):parser.error('worker directory contains no supported workers')
    for name,source in required.items():
        if not source.is_file():parser.error(f'missing {source}; build SDK release targets first')
    out.mkdir(parents=True)
    for name,source in required.items():
        dest=out/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    for name in ['index.cjs','index.d.ts','package.json','README.md']:
        shutil.copy2(repo/'sdk/node'/name,out/'node'/name)
    shutil.copytree(repo/'sdk/node/examples',out/'node/examples')
    shutil.copytree(repo/'sdk/node/test',out/'node/test')
    notice=out/'NOTICE.md'
    notice.write_text('PixelMaster SDK local development distribution.\n\n'
      'Models and ONNX Runtime are supplied separately by the host. Model redistribution is not granted by this bundle.\n'
      'The current model provenance and usage restrictions are recorded in docs/08-模型来源与合规清单.md in the source repository.\n'
      'System LibRaw, JPEG and C/C++ runtime dependencies must be installed. CUDA/OpenCL require their vendor runtime.\n'
      'Halide license copies for the included backends are in licenses/.\n')
    for backend in ['cuda','opencl','cpu']:
        license=workers/f'aot-{backend}/Halide-LICENSE.txt'
        if license.is_file():
            (out/'licenses').mkdir(exist_ok=True);shutil.copy2(license,out/f'licenses/Halide-{backend}.txt')
    version=tomllib.loads((repo/'rust/pm-sdk/Cargo.toml').read_text())['package']['version']
    manifest={'sdkAbiVersion':1,'sdkVersion':version,'platform':platform.system().lower(),'architecture':platform.machine(),'workers':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (out/'runtime/workers').iterdir()}}
    (out/'runtime/runtime.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'sdk.json').write_text(json.dumps({'runtimeDir':'runtime','backend':'auto','cacheDir':'cache'},indent=2)+'\n')
    (out/'models-config.example.json').write_text(json.dumps({'runtimeDir':'runtime','backend':'auto','cacheDir':'cache','modelsDir':'/absolute/path/to/authorized/models','ortLibrary':'/absolute/path/to/libonnxruntime.so'},indent=2)+'\n')
    (out/'recipe.json').write_bytes(subprocess.check_output([str(out/'bin/pixelmaster'),'defaults']))
    subprocess.run(['npm','pack','--pack-destination',str(out)],cwd=out/'node',check=True)
    hashes={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*')) if p.is_file() and not p.is_symlink()}
    (out/'SHA256SUMS.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(json.dumps({'sdkVersion':version,'directory':str(out),'files':len(hashes)},indent=2))
if __name__=='__main__':main()
