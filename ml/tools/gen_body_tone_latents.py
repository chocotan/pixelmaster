#!/usr/bin/env python3
"""Freeze native BodySkinUnify60-coefficient and12-attention labels for both stages.

Read-only existing teacher/model/pairs; clones ONNX solely to expose a proven internal
coefficient tensor. Each source retains its original group/split, both stages share
one commit. Stage2 labels use TEACHER first-stage quantized images (teacher forcing).
This creates local research evidence, not a trainable student or license clearance.

CUDA_VISIBLE_DEVICES=1 python tools/gen_body_tone_latents.py --pairs DATA --out NEW --limit 15 --gpu 1
Use '--limit 0' for all existing frozen IDs in a NEW output directory. workers=1 only.
"""
import argparse,copy,hashlib,json,os,tempfile,time
from pathlib import Path
import sys
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from turing_sdk.body_tone import (MODEL_PATH,MODEL_SHA256,native_resize_shape,pack_body_input,
                                  canonical_luts,canonical_attention,apply_lut_attention,output_u8,compose_two_stages)
COEFF='/weight_predicter/t_branch/t_branch.10/Conv_output_0'
BASIS='onnx::Mul_645'
IDENTITY='onnx::Add_646'
DEFAULT_SPLIT=ROOT/'runs-v9-body-skin-unify100-crhd229-3080/split.json'


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for c in iter(lambda:f.read(1024*1024),b''):h.update(c)
 return h.hexdigest()


def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def atomic(path,writer):
 path=Path(path).resolve();path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():raise FileExistsError('immutable output already exists: '+str(path))
 fd,tmp=tempfile.mkstemp(prefix='.',suffix='.tmp',dir=path.parent);os.close(fd)
 tmp=Path(tmp).resolve()
 writer(tmp)
 if tmp.parent!=path.parent or tmp==path or path.exists():raise RuntimeError('unexpected atomic publication path')
 os.replace(tmp,path)


def atomic_json(path,obj):
 atomic(path,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'))


def atomic_npz(path,**arrays):
 def write(p):
  with p.open('wb') as f:np.savez(f,**arrays)
 atomic(path,write)


def clone_with_coefficients(model_path,expected_sha=MODEL_SHA256):
 import onnx
 from onnx import helper,numpy_helper,TensorProto
 if sha(model_path)!=expected_sha:raise ValueError('native model identity mismatch')
 model=onnx.load(str(model_path))
 original_outputs=[o.name for o in model.graph.output]
 if original_outputs!=['luts','attentions_scaled']:raise ValueError('unexpected native output order')
 producer={o:n for n in model.graph.node for o in n.output}
 node=producer.get(COEFF)
 if node is None or node.op_type!='Conv':raise ValueError('native coefficient tensor must be final60 Conv')
 initial={i.name:i for i in model.graph.initializer}
 if node.input[1] not in initial or list(initial[node.input[1]].dims)!=[60,192,1,1]:raise ValueError('unexpected coefficient head shape')
 basis=numpy_helper.to_array(initial[BASIS]).astype(np.float32)
 identity=numpy_helper.to_array(initial[IDENTITY]).astype(np.float32)
 if basis.shape!=(1,5,12,14739) or identity.shape!=(1,1,1,14739):raise ValueError('wrong native LUT basis/identity shape')
 clone=copy.deepcopy(model)
 clone.graph.output.append(helper.make_tensor_value_info(COEFF,TensorProto.FLOAT,['batch_size',60,1,1]))
 onnx.checker.check_model(clone)
 # Native weights/operators must be identical, only graph outputs were appended.
 if (len(clone.graph.node)!=len(model.graph.node) or
     any(a.SerializeToString()!=b.SerializeToString() for a,b in zip(model.graph.node,clone.graph.node)) or
     any(a.SerializeToString()!=b.SerializeToString() for a,b in zip(model.graph.initializer,clone.graph.initializer))):
  raise RuntimeError('clone unexpectedly changed native operators or weights')
 return clone,basis,identity


def reconstruct_luts(coefficients,basis,identity):
 c=np.asarray(coefficients);b=np.asarray(basis);i=np.asarray(identity)
 if c.dtype!=np.float32 or c.ndim not in [2,4] or c.shape[1:] not in [(60,),(60,1,1)] or not np.isfinite(c).all():
  raise ValueError('native coefficients must be finitefloat32 Nx60x1x1 or Nx60')
 if b.shape!=(1,5,12,14739) or i.shape!=(1,1,1,14739) or not np.isfinite(b).all() or not np.isfinite(i).all():
  raise ValueError('invalid native basis/identity')
 batch=c.shape[0]
 planar=(c.reshape(batch,5,12,1)*b).sum(axis=1,keepdims=True)+i
 return np.asarray(planar.reshape(batch,12,3,4913).transpose(0,1,3,2).reshape(batch,12,14739),dtype=np.float32)


def checked_stage(session,image_u8,mask_u8,basis,identity,tolerance=1e-6):
 tensor=pack_body_input(image_u8,mask_u8)
 outputs=session.run(['luts','attentions_scaled',COEFF],{'input':tensor})
 if not isinstance(outputs,(tuple,list)) or len(outputs)!=3:raise ValueError('three explicit native outputs required')
 luts,attention,coeff=outputs
 reconstructed=reconstruct_luts(coeff,basis,identity)
 native=np.asarray(luts,dtype=np.float32)
 if native.shape!=reconstructed.shape or not np.isfinite(native).all():raise ValueError('native LUT shape/finiteness invalid')
 error=float(np.max(np.abs(native-reconstructed)))
 if error>tolerance:raise ValueError(f'coefficient reconstruction mismatch: {error} > {tolerance}')
 table=canonical_luts(native);weights=canonical_attention(attention,12)
 if weights.shape[1:]!=image_u8.shape[:2] or table.shape[0]!=12:raise ValueError('native attention shape mismatch')
 return dict(luts=native,attention=np.asarray(attention,np.float32),coefficients=coeff.reshape(60).copy(),
             reconstructed=reconstructed,input_n4hw=tensor,max_lut_abs=error)


def outer_endpoint(source,raw,edit):
 # Exact current teacher1119 ordinaryRGB adapter. Alpha is applied ONCE.
 control=(raw-source)*np.float32(.5)+np.float32(.5)
 neutral=np.all(np.abs(control-np.float32(.5))<np.float32(.002),axis=2,keepdims=True)
 layer=np.where(neutral,source,np.clip(source+2*control-1,0,1))
 return source+np.clip(3*edit,0,1)[...,None]*(layer-source)


def two_stage_labels(session,source_u8,condition_u8,edit_u8,old_target_u8,basis,identity,attention_dtype='float32'):
 for name,a,channels in [('source',source_u8,3),('condition',condition_u8,None),('edit',edit_u8,None),('target',old_target_u8,3)]:
  if a.dtype!=np.uint8 or (channels and (a.ndim!=3 or a.shape[-1]!=channels)) or (not channels and a.ndim!=2):raise ValueError('uint8 source/mask/target required: '+name)
 if source_u8.shape!=old_target_u8.shape or condition_u8.shape!=source_u8.shape[:2] or edit_u8.shape!=condition_u8.shape:raise ValueError('source masks and target must align')
 nh,nw=native_resize_shape(*source_u8.shape[:2])
 small=cv2.resize(source_u8,(nw,nh),interpolation=cv2.INTER_LINEAR)
 condition=cv2.resize(condition_u8,(nw,nh),interpolation=cv2.INTER_LINEAR)
 first=checked_stage(session,small,condition,basis,identity)
 intermediate=output_u8(apply_lut_attention(small.astype(np.float32)/255,first['luts'],first['attention']))
 second=checked_stage(session,intermediate,condition,basis,identity)
 source=source_u8.astype(np.float32)/255;edit=edit_u8.astype(np.float32)/255
 native_raw=compose_two_stages(source,first['luts'],first['attention'],second['luts'],second['attention'])
 reconstructed_raw=compose_two_stages(source,first['reconstructed'],first['attention'],second['reconstructed'],second['attention'])
 native_target=np.rint(np.clip(outer_endpoint(source,native_raw,edit),0,1)*255).astype(np.uint8)
 reconstructed_target=np.rint(np.clip(outer_endpoint(source,reconstructed_raw,edit),0,1)*255).astype(np.uint8)
 raw_error=int(np.max(np.abs(np.rint(native_raw*255).astype(np.int16)-np.rint(reconstructed_raw*255).astype(np.int16))))
 target_error=int(np.max(np.abs(native_target.astype(np.int16)-reconstructed_target.astype(np.int16))))
 old_error=int(np.max(np.abs(native_target.astype(np.int16)-old_target_u8.astype(np.int16))))
 if raw_error>1 or target_error>1 or old_error>1:raise ValueError(f'endpoint closure failed raw={raw_error}, reconstructed={target_error}, stored_teacher={old_error} u8')
 storage=np.float16 if attention_dtype=='float16' else np.float32
 a1=first['attention'][0].astype(storage);a2=second['attention'][0].astype(storage)
 stored_attention_raw=compose_two_stages(source,first['reconstructed'],a1.astype(np.float32),second['reconstructed'],a2.astype(np.float32))
 attention_raw_error=int(np.max(np.abs(np.rint(stored_attention_raw*255).astype(np.int16)-np.rint(reconstructed_raw*255).astype(np.int16))))
 if attention_raw_error>1:raise ValueError('attention storage quantization changes result >1u8')
 arrays=dict(stage1_image_u8=small,stage2_image_u8=intermediate,condition_u8=condition,
             coefficients_stage1=first['coefficients'],coefficients_stage2=second['coefficients'],
             attentions_stage1=a1,attentions_stage2=a2,raw_result_u8=np.rint(native_raw*255).astype(np.uint8),target_u8=native_target)
 stats=dict(stage1_lut_max_abs=first['max_lut_abs'],stage2_lut_max_abs=second['max_lut_abs'],
            raw_reconstruction_max_u8=raw_error,endpoint_reconstruction_max_u8=target_error,
            stored_teacher_endpoint_max_u8=old_error,attention_storage=attention_dtype,
            attention_storage_max_abs=max(float(np.abs(a1.astype(np.float32)-first['attention'][0]).max()),float(np.abs(a2.astype(np.float32)-second['attention'][0]).max())),
            attention_storage_endpoint_max_u8=attention_raw_error,
            coefficient_stage1_range=[float(first['coefficients'].min()),float(first['coefficients'].max())],
            coefficient_stage2_range=[float(second['coefficients'].min()),float(second['coefficients'].max())])
 return arrays,stats


def selected_records(pairs,split_path,limit):
 pairs=Path(pairs).resolve();split_path=Path(split_path).resolve()
 split=json.loads(split_path.read_text());manifest=json.loads((pairs/'manifest.json').read_text())
 if split.get('preset')!='body_skin_unify' or Path(split['pairs']).resolve()!=pairs or split['teacher']['sha256']!=sha(pairs/'manifest.json'):
  raise ValueError('source split/teacher identity mismatch')
 train,val=split['train'],split['val'];groups=split['source_groups']
 if not train or not val or len(set(train+val))!=len(train+val) or digest(groups)!=split['source_groups_sha256'] or set(groups)!=set(train+val):raise ValueError('invalid source IDs/groups')
 if {groups[x] for x in train}&{groups[x] for x in val}:raise ValueError('source group leakage')
 entry=manifest['teachers']['body_skin_unify'];payload=entry['contract']
 if entry['signature']!=digest(payload) or payload['models']['native_body_skin_unify_v17']!=MODEL_SHA256 or payload['params']!={'degree':100,'body_skin_unify':100,'twice_alpha':1}:raise ValueError('wrong teacher signature/model/degree')
 if payload['source_sha256']['body_tone']!=sha(ROOT/'turing_sdk/body_tone.py') or payload['source_sha256']['runtime']!=sha(ROOT/'turing_sdk/runtime.py'):
  raise ValueError('frozen teacher implementation changed')
 ordered=[('train',key) for key in train]+[('val',key) for key in val]
 if limit:
  nt=min(len(train),max(1,int(round(limit*.8))));nv=min(len(val),max(0,limit-nt))
  ordered=[('train',key) for key in train[:nt]]+[('val',key) for key in val[:nv]]
 result=[]
 for partition,key in ordered:
  record=json.loads((pairs/'commits'/(key+'.json')).read_text())
  if record.get('schema')!=2 or record.get('status')!='complete' or record['source_group_id']!=groups[key] or record['teacher_signatures']['body_skin_unify']!=entry['signature']:
   raise ValueError('source commit group/teacher mismatch')
  required=[f'body_skin_unify/input/{key}.png',f'body_skin_unify/target/{key}.png',f'conditioning/{key}.png',f'masks/{key}.png']
  for rel in required:
   f=pairs/rel
   if f.is_symlink() or pairs not in f.resolve().parents or sha(f)!=record['artifacts'].get(rel):raise ValueError('source artifact mismatch: '+rel)
  source=Path(record['source'])
  if not source.is_file() or sha(source)!=record['source_sha256']:raise ValueError('original source changed/missing')
  result.append(dict(id=key,partition=partition,group=groups[key],source=record['source'],source_sha256=record['source_sha256'],
                     source_commit_sha256=sha(pairs/'commits'/(key+'.json')),source_artifacts={rel:record['artifacts'][rel] for rel in required}))
 return result,split,entry


def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--pairs',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
 p.add_argument('--split',type=Path,default=DEFAULT_SPLIT);p.add_argument('--limit',type=int,default=15)
 p.add_argument('--gpu',choices=['0','1','cpu'],default='cpu');p.add_argument('--workers',type=int,default=1)
 p.add_argument('--attention-dtype',choices=['float32','float16'],default='float32')
 a=p.parse_args(argv)
 if a.limit<0 or a.workers!=1:p.error('nonnegative limit and workers1 required')
 cv2.setNumThreads(1)
 records,split,entry=selected_records(a.pairs,a.split,a.limit)
 clone,basis,identity=clone_with_coefficients(MODEL_PATH)
 a.out=a.out.resolve()
 if a.out.exists() and any(a.out.iterdir()):raise FileExistsError('new immutable output directory required')
 a.out.mkdir(parents=True,exist_ok=True)
 import onnx,onnxruntime as ort
 clone_path=a.out/'native_with_coefficients_research.onnx'
 atomic(clone_path,lambda f:onnx.save(clone,str(f)))
 atomic_npz(a.out/'native_basis_identity_research.npz',basis=basis,identity=identity)
 providers=['CPUExecutionProvider']
 if a.gpu!='cpu':
  if os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu:raise ValueError('CUDA_VISIBLE_DEVICES must explicitly match physical GPU')
  if 'CUDAExecutionProvider' not in ort.get_available_providers():raise RuntimeError('CUDA provider unavailable')
  providers=['CUDAExecutionProvider','CPUExecutionProvider']
 options=ort.SessionOptions();options.intra_op_num_threads=2;options.log_severity_level=3
 session=ort.InferenceSession(str(clone_path),options,providers=providers)
 if a.gpu!='cpu' and 'CUDAExecutionProvider' not in session.get_providers():raise RuntimeError('CUDA initialization failed')
 header=dict(schema_version=1,kind='body-tone-native60-latents-two-stage',source_pairs=str(a.pairs.resolve()),
    source_teacher_manifest_sha256=sha(a.pairs/'manifest.json'),source_teacher_signature=entry['signature'],
    source_split=str(a.split.resolve()),source_split_sha256=sha(a.split),source_group_map_sha256=split['source_groups_sha256'],
    source_model_sha256=MODEL_SHA256,clone_graph_sha256=sha(clone_path),generator_sha256=sha(Path(__file__)),
    body_tone_sha256=sha(ROOT/'turing_sdk/body_tone.py'),basis_tensor_sha256=hashlib.sha256(basis.tobytes()).hexdigest(),
    basis_file_sha256=sha(a.out/'native_basis_identity_research.npz'),basis_shape=list(basis.shape),identity_shape=list(identity.shape),
    coefficient_tensor=COEFF,coefficient_shape=[60],attention_shape='12xHnetxWnet',attention_dtype=a.attention_dtype,
    reconstruction_tolerance=1e-6,endpoint_max_u8_tolerance=1,
    stage2_input='teacher first-stage LUT result, native8U truncation, same condition; teacher forcing',
    teacherforcing_limitation='student runtime intermediate differs from teacher forcing; requires separate closed-loop evaluation',
    color_order='RGBengineering',degree=100,twice_alpha=1,purpose='local existing-source research evidence; basis/identity retain native source restrictions',
    selection=[dict(id=r['id'],partition=r['partition'],group=r['group'],source_sha256=r['source_sha256']) for r in records])
 header['signature']=digest(header)
 atomic_json(a.out/'manifest.json',header)
 def rgb(path):
  x=cv2.imread(str(path),cv2.IMREAD_COLOR)
  if x is None:raise ValueError('cannot decode '+str(path))
  return cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
 stats=[];started=time.monotonic()
 for n,record in enumerate(records,1):
  key=record['id'];pairs=a.pairs
  source=rgb(pairs/f'body_skin_unify/input/{key}.png');target=rgb(pairs/f'body_skin_unify/target/{key}.png')
  condition=cv2.imread(str(pairs/f'conditioning/{key}.png'),0);edit=cv2.imread(str(pairs/f'masks/{key}.png'),0)
  arrays,quality=two_stage_labels(session,source,condition,edit,target,basis,identity,a.attention_dtype)
  artifact=a.out/'samples'/(key+'.npz');atomic_npz(artifact,**arrays)
  if any(sha(a.pairs/rel)!=expected for rel,expected in record['source_artifacts'].items()) or sha(record['source'])!=record['source_sha256']:
   raise RuntimeError('source/artifacts changed during label generation: '+key)
  commit=dict(schema_version=1,status='complete',manifest_signature=header['signature'],**record,
              artifact=str(artifact.relative_to(a.out)),artifact_sha256=sha(artifact),
              arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in arrays.items()},checks=quality,
              stage_group_rule='stage1/stage2 are a single source group and commit, cannot split across partitions')
  atomic_json(a.out/'commits'/(key+'.json'),commit);stats.append(dict(id=key,partition=record['partition'],**quality))
  print(f'{n}/{len(records)} latent source committed stageLUT {quality["stage1_lut_max_abs"]:.3g}/{quality["stage2_lut_max_abs"]:.3g} oldtargetΔ{quality["stored_teacher_endpoint_max_u8"]}u8',flush=True)
 # Verify immutable upstream identities again before claiming dataset complete.
 if (sha(a.pairs/'manifest.json')!=header['source_teacher_manifest_sha256'] or sha(a.split)!=header['source_split_sha256'] or
     sha(MODEL_PATH)!=MODEL_SHA256 or sha(Path(__file__))!=header['generator_sha256'] or
     sha(ROOT/'turing_sdk/body_tone.py')!=header['body_tone_sha256']):
  raise RuntimeError('upstream implementation/model/data identity changed during generation')
 atomic_json(a.out/'generation_summary.json',dict(schema_version=1,status='complete',sources=len(stats),stages=2*len(stats),
   train_sources=sum(r['partition']=='train' for r in stats),val_sources=sum(r['partition']=='val' for r in stats),
   max_lut_abs=max(max(r['stage1_lut_max_abs'],r['stage2_lut_max_abs']) for r in stats),
   max_original_endpoint_u8=max(r['stored_teacher_endpoint_max_u8'] for r in stats),
   elapsed_seconds=time.monotonic()-started,rows=stats))
 print('Native two-stage latent closure/data complete:',a.out,flush=True)


if __name__=='__main__':main()
