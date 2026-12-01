"""Schema5 body-only shared RGB+SKIN_FULL -> coefficient60/attention12 bundle.

The student predictor runs twice through the native NumPy 12x17³ LUT reconstruction
and 8U intermediate contract. Its editmask is applied only at the final native-style
outer blend, never as predictor input. Degree is ordinary cached endpoint interpolation.
This research bundle retains the fixed native basis' provenance/restrictions; an export
status of passed means serialization checks, NOT production/GUI/visual qualification.

No torch or training-module import. CPU ORT is lazy with two intra-op threads. A supplied
512² body crop is the trained domain; larger/non-square >=256 input follows the explicit
native short256/long-floor32 adaptation, not a claim of original full-resolution parity.
"""
from pathlib import Path
import threading
import numpy as np

from .student import PreparedEndpoint, _source_copy, _degree
from .masked_face_student import _sha, _digest, _valid_sha, _json, _hash_file, _groups
from .body_tone import NativeBodySkinUnify, MODEL_SHA256, canonical_attention

ARCHITECTURE = 'BodyLUTStudent-RGBFull4-Coeff60-Attention12-v1'
_ROOT = Path(__file__).resolve().parent.parent
_IMPLEMENTATION_PATHS = ('train/body_lut_student.py', 'train/train_body_lut_student.py',
                         'tools/gen_body_tone_latents.py', 'turing_sdk/body_tone.py')
_RUNTIME = 'shared4ch predictor run twice with native basis/LUT kernel and8U intermediate; twice_alpha1; outeralpha/deadzone once; degree external'


def _safe(root, relative):
    if not isinstance(relative,str) or not relative or Path(relative).is_absolute():
        raise ValueError('artifact path must be relative')
    path=Path(root)/relative
    if path.is_symlink() or not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('artifact path escapes immutable dataset')
    return path


def _architecture(value):
    if (not isinstance(value,dict) or value.get('name')!=ARCHITECTURE or value.get('in_ch')!=4
            or value.get('coefficient_channels')!=60 or value.get('attention_channels')!=12
            or value.get('shared_two_stage') is not True or isinstance(value.get('base'),bool)
            or not isinstance(value.get('base'),int) or not 1<=value['base']<=256
            or value.get('coefficients')!='absolute native coefficients, arbitrary signed; whitened with train-only statistics for loss'
            or value.get('attentions')!='spatial softmax over12 channels at input spatial extent'):
        raise ValueError('expected shared RGBFull4 coefficient60/attention12 architecture')


def _load_basis(path, tensor_sha):
    try:
        with np.load(path,allow_pickle=False) as bundle:
            if set(bundle.files)!={'basis','identity'}:raise ValueError('basis NPZ must contain only basis/identity')
            basis,identity=bundle['basis'],bundle['identity']
    except (OSError,ValueError,TypeError) as exc:
        raise ValueError('invalid safe native basis NPZ') from exc
    if (basis.dtype!=np.float32 or identity.dtype!=np.float32 or basis.shape!=(1,5,12,14739)
            or identity.shape!=(1,1,1,14739) or not np.isfinite(basis).all() or not np.isfinite(identity).all()):
        raise ValueError('native basis/identity shape/dtype/finite mismatch')
    import hashlib
    if not _valid_sha(tensor_sha) or hashlib.sha256(basis.tobytes()).hexdigest()!=tensor_sha:
        raise ValueError('native basis tensor SHA mismatch')
    basis,identity=basis.copy(),identity.copy();basis.setflags(write=False);identity.setflags(write=False)
    return basis,identity


def _statistics(stats,train):
    if not isinstance(stats,dict) or stats.get('train_source_ids')!=train or stats.get('samples')!=2*len(train):
        raise ValueError('normalization must bind only train sources and both stages')
    for name,size in [('coefficient_mean',60),('coefficient_std',60),('unclipped_coefficient_std',60),('attention_prior',12)]:
        a=np.asarray(stats.get(name))
        if a.shape!=(size,) or a.dtype.kind not in 'fi' or not np.isfinite(a).all():raise ValueError('invalid normalization '+name)
        if name=='coefficient_std' and np.any(a<=0):raise ValueError('coefficient std must be positive')
        if name in ('unclipped_coefficient_std','attention_prior') and np.any(a<0):raise ValueError('normalization must be nonnegative')
    prior=np.asarray(stats['attention_prior'])
    if not np.isclose(prior.sum(),1,atol=1e-5,rtol=0):raise ValueError('attention prior must sum to one')
    floor=stats.get('std_floor')
    if isinstance(floor,bool) or not isinstance(floor,(int,float)) or not np.isfinite(floor) or floor<=0:
        raise ValueError('normalization std floor must be positive finite')
    if not np.allclose(stats['coefficient_std'],np.maximum(stats['unclipped_coefficient_std'],floor),atol=1e-7,rtol=1e-5):
        raise ValueError('coefficient std/floor inconsistent')


def verify_body_lut_report(bundle_or_model_path,report_path=None):
    """Return (verified report,basis,identity), never load checkpoints with torch."""
    given=Path(bundle_or_model_path).resolve();model=given/'model.onnx' if given.is_dir() else given
    report=_json(Path(report_path).resolve() if report_path else model.with_suffix('.onnx.export.json'))
    if (report.get('schema_version')!=5 or report.get('status')!='passed' or report.get('preset')!='body_skin_unify'
            or report.get('runtime')!=_RUNTIME):raise ValueError('expected schema5 shared two-stage body LUT bundle')
    _architecture(report.get('architecture'))
    _hash_file(model,report.get('onnx_sha256'),'student predictor ONNX')
    if isinstance(report.get('onnx_bytes'),bool) or report.get('onnx_bytes')!=model.stat().st_size:raise ValueError('predictor byte size mismatch')
    if not _valid_sha(report.get('checkpoint_sha256')) or isinstance(report.get('epoch'),bool) or not isinstance(report.get('epoch'),int) or report['epoch']<1:
        raise ValueError('trained checkpoint identity/epoch missing')
    c=report.get('contract')
    if (not isinstance(c,dict) or _digest(c)!=report.get('contract_sha256') or c.get('schema_version')!=5
            or c.get('preset')!='body_skin_unify' or c.get('architecture')!=report['architecture']):raise ValueError('schema5 contract identity mismatch')
    _architecture(c['architecture'])
    data=c.get('data')
    if not isinstance(data,dict):raise ValueError('latent dataset identity missing')
    root=Path(data.get('root','')).resolve()
    _hash_file(root/'manifest.json',data.get('manifest_sha256'),'native latent manifest')
    header=_json(root/'manifest.json');unsigned=dict(header);signature=unsigned.pop('signature',None)
    if (header.get('schema_version')!=1 or header.get('kind')!='body-tone-native60-latents-two-stage'
            or signature!=_digest(unsigned) or signature!=data.get('manifest_signature')
            or header.get('source_model_sha256')!=MODEL_SHA256 or data.get('source_model_sha256')!=MODEL_SHA256
            or header.get('degree')!=100 or header.get('twice_alpha')!=1 or header.get('color_order')!='RGBengineering'):
        raise ValueError('native teacher latent signature/model/degree/color identity mismatch')
    if header.get('basis_shape')!=[1,5,12,14739] or header.get('identity_shape')!=[1,1,1,14739]:
        raise ValueError('native basis descriptor mismatch')
    b=report.get('basis_bundle')
    if not isinstance(b,dict) or set(b)!={'path','sha256'}:raise ValueError('basis bundle path/SHA missing')
    local_basis=model.parent/'native_basis_identity_research.npz'
    _hash_file(local_basis,b.get('sha256'),'bundled native basis')
    if b['sha256']!=data.get('basis_sha256') or b['sha256']!=header.get('basis_file_sha256'):
        raise ValueError('fixed bundled native basis identity mismatch')
    basis,identity=_load_basis(local_basis,header.get('basis_tensor_sha256'))
    _hash_file(root/'native_with_coefficients_research.onnx',header.get('clone_graph_sha256'),'native coefficient clone')
    if header['clone_graph_sha256']!=data.get('clone_graph_sha256'):raise ValueError('native clone identity mismatch')
    pairs=Path(data.get('source_pairs','')).resolve()
    if pairs!=Path(header.get('source_pairs','')).resolve():raise ValueError('source pairs path mismatch')
    teacher_path=pairs/'manifest.json';_hash_file(teacher_path,header.get('source_teacher_manifest_sha256'),'source body teacher manifest')
    if header['source_teacher_manifest_sha256']!=data.get('teacher_manifest_sha256'):raise ValueError('source teacher identity mismatch')
    teacher=_json(teacher_path);entry=teacher.get('teachers',{}).get('body_skin_unify',{});payload=entry.get('contract',{})
    if (teacher.get('schema')!=2 or payload.get('schema')!=2 or payload.get('preset')!='body_skin_unify'
            or entry.get('signature')!=_digest(payload) or header.get('source_teacher_signature')!=entry.get('signature')
            or payload.get('params')!={'degree':100,'body_skin_unify':100,'twice_alpha':1}
            or payload.get('models',{}).get('native_body_skin_unify_v17')!=MODEL_SHA256):
        raise ValueError('original body teacher signature/parameter/model mismatch')
    for name in ('body_tone','runtime'):
        _hash_file(_ROOT/'turing_sdk'/(name+'.py'),payload.get('source_sha256',{}).get(name),'teacher '+name+' source')
    split_path=_hash_file(header.get('source_split'),header.get('source_split_sha256'),'source split')
    if header['source_split_sha256']!=data.get('source_split_sha256'):raise ValueError('source split identity mismatch')
    split=_json(split_path);train,val,groups=_groups(split,'original body')
    if (split.get('preset')!='body_skin_unify' or Path(split.get('pairs','')).resolve()!=pairs
            or split.get('teacher')!={'manifest':str(teacher_path),'sha256':header['source_teacher_manifest_sha256']}
            or split.get('source_groups_sha256')!=header.get('source_group_map_sha256')
            or data.get('original_group_map_sha256')!=header['source_group_map_sha256']):raise ValueError('original body split/teacher/groups mismatch')
    selected=header.get('selection');records=data.get('records')
    if not isinstance(selected,list) or not selected or not isinstance(records,dict):raise ValueError('latent selections/records missing')
    ids=[item.get('id') for item in selected if isinstance(item,dict)]
    if len(ids)!=len(selected) or any(not isinstance(i,str) or not i or '/' in i or '\\' in i for i in ids) or len(set(ids))!=len(ids) or set(records)!=set(ids):
        raise ValueError('latent source ID coverage invalid')
    parts={'train':[],'val':[]}
    for item in selected:
        key,partition=item['id'],item.get('partition');record=records[key]
        if partition not in parts or key not in split[partition] or item.get('group')!=groups[key] or not _valid_sha(item.get('source_sha256')):
            raise ValueError('latent partition/group differs from original frozen source')
        parts[partition].append(key)
        if any(record.get(k)!=item.get(k) for k in ('partition','group','source_sha256')):raise ValueError('latent record/group mismatch')
        cp=root/'commits'/(key+'.json');_hash_file(cp,record.get('commit_sha256'),'latent commit');commit=_json(cp)
        if (commit.get('schema_version')!=1 or commit.get('status')!='complete' or commit.get('manifest_signature')!=signature
                or any(commit.get(k)!=item.get(k) for k in ('id','partition','group','source_sha256'))
                or commit.get('artifact')!=f'samples/{key}.npz' or record.get('artifact')!=commit['artifact']
                or record.get('artifact_sha256')!=commit.get('artifact_sha256')):raise ValueError('latent complete commit identity mismatch')
        _hash_file(_safe(root,record['artifact']),record['artifact_sha256'],'latent stage labels')
        checks=commit.get('checks',{})
        for field,limit in [('stage1_lut_max_abs',1e-6),('stage2_lut_max_abs',1e-6),('stored_teacher_endpoint_max_u8',1)]:
            value=checks.get(field)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or not 0<=value<=limit:raise ValueError('native latent closure evidence failed')
        source_commit=pairs/'commits'/(key+'.json');_hash_file(source_commit,commit.get('source_commit_sha256'),'source teacher commit');original=_json(source_commit)
        if (original.get('schema')!=2 or original.get('status')!='complete' or original.get('source_group_id')!=groups[key]
                or original.get('source_sha256')!=item['source_sha256']
                or original.get('teacher_signatures',{}).get('body_skin_unify')!=entry['signature']):raise ValueError('original teacher source/group mismatch')
        artifacts=record.get('source_artifacts')
        if not isinstance(artifacts,dict) or artifacts!=commit.get('source_artifacts'):raise ValueError('source artifact identities missing')
        required=[f'body_skin_unify/input/{key}.png',f'body_skin_unify/target/{key}.png',f'conditioning/{key}.png',f'masks/{key}.png']
        if set(artifacts)!=set(required):raise ValueError('four source artifacts required')
        for rel,expected in artifacts.items():
            if original.get('artifacts',{}).get(rel)!=expected:raise ValueError('original source artifact SHA differs')
            _hash_file(_safe(pairs,rel),expected,'frozen input/target/condition/editmask')
    if data.get('train')!=parts['train'] or data.get('val')!=parts['val'] or not parts['train'] or not parts['val']:
        raise ValueError('latent train/val coverage mismatch')
    if {groups[k] for k in parts['train']}&{groups[k] for k in parts['val']}:raise ValueError('latent source group leakage')
    stats=c.get('normalization')
    if not isinstance(stats,dict) or _digest(stats)!=c.get('normalization_sha256'):raise ValueError('normalization SHA mismatch')
    _statistics(stats,parts['train'])
    implementations=c.get('implementation_sha256')
    if not isinstance(implementations,dict) or set(implementations)!=set(_IMPLEMENTATION_PATHS):raise ValueError('frozen implementation policy mismatch')
    for name,expected in implementations.items():_hash_file(_ROOT/name,expected,'frozen implementation '+name)
    if header.get('body_tone_sha256')!=payload['source_sha256']['body_tone'] or header.get('generator_sha256')!=implementations['tools/gen_body_tone_latents.py']:
        raise ValueError('native label generator/core identity differs')
    numeric=report.get('numerical_validation',{});tol=numeric.get('tolerance');probes=numeric.get('probes')
    if (numeric.get('provider')!='CPUExecutionProvider' or isinstance(tol,bool) or not isinstance(tol,(int,float))
            or not np.isfinite(tol) or not 0<tol<=1e-4 or not isinstance(probes,list) or len(probes)!=6):raise ValueError('invalid schema5 CPU fidelity validation')
    found=set()
    for p in probes:
        shape,error,m=p.get('shape'),p.get('max_abs'),p.get('mask_level')
        if (not isinstance(shape,list) or len(shape)!=4 or shape[:2]!=[1,4] or any(isinstance(v,bool) or not isinstance(v,int) or v<=0 for v in shape)
                or isinstance(error,bool) or not isinstance(error,(int,float)) or not np.isfinite(error) or not 0<=error<=tol
                or isinstance(m,bool) or m not in (0.,.25,1.)):raise ValueError('invalid schema5 two-head numerical probe')
        found.add((shape[2],shape[3],m))
    if found!={(h,w,m) for h,w in ((256,256),(320,384)) for m in (0.,.25,1.)}:raise ValueError('six schema5 head fidelity probes required')
    return report,basis,identity


def reconstruct_luts(coefficients,basis,identity):
    """Exact native planar-basis reduction to interleaved C0-fast 12x17³ RGB LUTs."""
    c=np.asarray(coefficients)
    if c.dtype!=np.float32 or c.ndim!=2 or c.shape[1]!=60 or c.shape[0]<1 or not np.isfinite(c).all():raise ValueError('finite float32 Nx60 coefficients required')
    planar=(c.reshape(c.shape[0],5,12,1)*basis).sum(axis=1,keepdims=True)+identity
    return np.asarray(planar.reshape(c.shape[0],12,3,4913).transpose(0,1,3,2).reshape(c.shape[0],12,14739),dtype=np.float32)


def _mask(value,shape,label):
    if value is None:raise ValueError('positive degree requires explicit '+label)
    m=np.asarray(value)
    if m.shape==shape[:2]:m=m[...,None]
    if m.shape!=shape[:2]+(1,) or m.dtype not in (np.dtype('float32'),np.dtype('float64')) or not np.isfinite(m).all() or m.min()<0 or m.max()>1:
        raise ValueError(label+' must be same-coordinate HW/HW1 float32/64 in[0,1]')
    return m.copy()


class _StudentLUTAdapter:
    def __init__(self,predictor,basis,identity):self.predictor,self.basis,self.identity=predictor,basis,identity
    def run(self,names,feeds):
        if names!=['luts','attentions_scaled'] or set(feeds)!={'input'}:raise ValueError('unexpected native adapter interface')
        x=feeds['input'];out=self.predictor.run(['coefficients','attentions'],{'rgb_full':x})
        if not isinstance(out,(list,tuple)) or len(out)!=2:raise ValueError('two student heads required')
        coefficients,att=np.asarray(out[0]),np.asarray(out[1])
        if coefficients.shape!=(x.shape[0],60) or coefficients.dtype!=np.float32 or att.shape!=(x.shape[0],12,*x.shape[-2:]) or att.dtype!=np.float32:
            raise ValueError('student coefficient60/attention12 shapes/dtypes invalid')
        if not np.isfinite(coefficients).all() or not np.isfinite(att).all():raise ValueError('student heads must be finite')
        for weights in att:canonical_attention(weights,12)
        return [reconstruct_luts(coefficients,self.basis,self.identity),att]


class BodyLUTStudentEndpoint:
    """Lazy CPU research bundle; source is body RGB, two masks are explicit and distinct."""
    def __init__(self,bundle_or_model_path,session_factory=None,report_path=None):
        p=Path(bundle_or_model_path).resolve();self.model_path=p/'model.onnx' if p.is_dir() else p
        self._factory,self._report_path=session_factory,report_path
        self._session,self._native,self.report=None,None,None;self._lock=threading.Lock()
    @property
    def session_loaded(self):return self._session is not None
    def _get_native(self):
        with self._lock:
            if self._native is None:
                self.report,basis,identity=verify_body_lut_report(self.model_path,self._report_path)
                if self._factory is None:
                    import onnxruntime as ort
                    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1;opts.log_severity_level=3
                    session=ort.InferenceSession(str(self.model_path),opts,providers=['CPUExecutionProvider'])
                else:session=self._factory(str(self.model_path))
                ins,outs=session.get_inputs(),session.get_outputs()
                if (len(ins)!=1 or ins[0].name!='rgb_full' or ins[0].type!='tensor(float)' or len(ins[0].shape)!=4 or ins[0].shape[1]!=4
                        or any(isinstance(d,int) for d in ins[0].shape[2:])):raise ValueError('student requires dynamic float32 rgb_full N4HW input')
                output={v.name:v for v in outs}
                if set(output)!={'coefficients','attentions'}:raise ValueError('student requires coefficient/attention outputs')
                a,b=output['coefficients'],output['attentions']
                if (a.type!='tensor(float)' or a.shape[1:]!=[60] or b.type!='tensor(float)' or len(b.shape)!=4 or b.shape[1]!=12
                        or any(isinstance(d,int) for d in b.shape[2:])):raise ValueError('student output contracts must be Nx60 and Nx12xHxW')
                self._session=session;self._native=NativeBodySkinUnify(session=_StudentLUTAdapter(session,basis,identity))
            return self._native
    def process(self,image,skin_full_mask=None,editmask=None,degree=100):
        d=_degree(degree)
        if d==0:return _source_copy(image)
        return self.prepare(image,skin_full_mask,editmask).at(d)
    def prepare(self,image,skin_full_mask,editmask):
        source=_source_copy(image)
        if min(source.shape[:2])<256:raise ValueError('native body LUT adaptation requires both dimensions>=256; no implicit upscale')
        condition=_mask(skin_full_mask,source.shape,'SKIN_FULL conditioning mask')
        edit=_mask(editmask,source.shape,'outer editmask')
        native=self._get_native()
        raw=native.process(source,condition,channel_order='RGBengineering')
        src32=source.astype(np.float32)
        control=(raw-src32)*np.float32(.5)+np.float32(.5)
        neutral=np.all(np.abs(control-np.float32(.5))<np.float32(.002),axis=2,keepdims=True)
        layer=np.where(neutral,src32,np.clip(src32+np.float32(2)*control-np.float32(1),0,1))
        endpoint=src32+np.clip(np.float32(3)*edit.astype(np.float32),0,1)*(layer-src32)
        endpoint=np.where(edit>0,np.clip(endpoint,0,1).astype(source.dtype),source)
        return PreparedEndpoint(source,endpoint,preset='body_skin_unify')


__all__=['BodyLUTStudentEndpoint','verify_body_lut_report','reconstruct_luts']
