#!/usr/bin/env python3
"""Build a relocatable local SDK distribution from already built binaries.
No models are copied. Existing output directories are never deleted/replaced.
"""
import argparse,hashlib,json,shutil,subprocess,tomllib
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    repo=Path(__file__).resolve().parents[1]
    out=args.out.resolve()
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
    libraw = repo/'build/libraw-0.22.3-linux'
    if libraw.is_dir():
        for file in ('COPYRIGHT', 'LICENSE.LGPL', 'LICENSE.CDDL'):
            required['licenses/LibRaw-'+file+'.txt'] = libraw/file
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
      'The prepared Linux build links LibRaw 0.22.3; system builds need a matching LibRaw runtime. Install JPEG, LCMS2, zlib and the C/C++ and OpenMP runtimes. Rendering uses the local wgpu adapter.\n')
    version=tomllib.loads((repo/'rust/pm-sdk/Cargo.toml').read_text())['package']['version']
    (out/'sdk.json').write_text(json.dumps({'renderBackend':'wgpu','backend':'cpu','cacheDir':'cache'},indent=2)+'\n')
    (out/'models-config.example.json').write_text(json.dumps({'renderBackend':'wgpu','backend':'cpu','cacheDir':'cache','modelsDir':'/absolute/path/to/authorized/models','ortLibrary':'/absolute/path/to/libonnxruntime.so'},indent=2)+'\n')
    (out/'recipe.json').write_bytes(subprocess.check_output([str(out/'bin/pixelmaster'),'defaults']))
    subprocess.run(['npm','pack','--pack-destination',str(out)],cwd=out/'node',check=True)
    hashes={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*')) if p.is_file() and not p.is_symlink()}
    (out/'SHA256SUMS.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(json.dumps({'sdkVersion':version,'directory':str(out),'files':len(hashes)},indent=2))
if __name__=='__main__':main()
