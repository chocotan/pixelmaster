"""Distinct schema3 RGB+bodymask HLSmooth endpoint consumer; no torch/teacher import.

Default calls require the teacher-qualified 512² body ROI and explicit same-coordinate
mask. allow_unqualified_sizes=True is an explicit engineering/fixture adaptation only:
pad16 RGB=edge, mask=0, never resize. This does not qualify non512 original-kernel behavior.
Degree0 is exact identity without mask, files or session. HLSmooth degree is ordinary
endpoint interpolation, NEVER body-neutral's sat(2*m*d)/sat(2*m) ratio.
"""
from pathlib import Path
import threading
import numpy as np

from .student import PreparedEndpoint, _source_copy, _degree
from .masked_face_student import _sha, _digest, _valid_sha, _json, _hash_file, _reference, _groups

FEATURE = 'body_hlsmooth'
ARCHITECTURE = 'MaskedHLSmoothUNet-RGBMask4-RGB3-v1'
DEGREE_CONTROL = 'ordinary source+(endpoint100-source)*degree/100; no ZXH double alpha; no second mask'
# Exact recovered contract from the actual immutable 512/high30/low40 teacher manifest.
# Do not import the numerical reference to construct or execute filters at model load.
KERNEL_CONTRACT_SHA256 = 'd3daaa5b08c05fe730957bd043c1ea4cf049c599559e4e9d4890c9f5bd3e173c'
ROOT = Path(__file__).resolve().parent.parent
SOURCE_FILES = {k: ROOT/'turing_sdk'/(k+'.py') for k in ('body_hlsmooth','runtime')}
GENERATOR = ROOT/'tools/gen_body_hlsmooth_pairs.py'
TENSOR = {'input':'float32 NCHW RGB[0,1]+bodymask[0,1],4channels',
          'output':'RGB raw100 endpoint,3channels', 'spatial_multiple':16,
          'encoder':'zero mask-zero RGB before first convolution',
          'zero_mask':'where exact original RGB bypass',
          'soft_mask':'condition only; no second residual scale'}


def _kernel(value):
    if not isinstance(value,dict) or _digest(value)!=KERNEL_CONTRACT_SHA256:
        raise ValueError('wrong recovered fixed512 high30 low40 kernel contract')


def verify_masked_hlsmooth_report(model_path, report_path=None, source_contract_path=None):
    """Verify exact task/teacher/kernel/source lineage without reading torch objects."""
    model=Path(model_path).resolve()
    report=_json(Path(report_path).resolve() if report_path else model.with_suffix('.onnx.export.json'))
    expected_fields={'schema_version','feature','architecture','status','onnx','onnx_sha256','onnx_bytes',
        'checkpoint','checkpoint_sha256','contract','contract_sha256','epoch','step','selection_metric',
        'degree_control','tensor_contract','numerical_validation'}
    if set(report)!=expected_fields:
        raise ValueError('HLSmooth report fields differ from schema3 export')
    if (report.get('schema_version')!=3 or report.get('feature')!=FEATURE or report.get('architecture')!=ARCHITECTURE
            or report.get('status')!='passed' or report.get('degree_control')!=DEGREE_CONTROL
            or report.get('selection_metric')!='full512_effect_mae'):
        raise ValueError('expected schema3 masked HLSmooth report with ordinary degree control')
    _hash_file(model,report.get('onnx_sha256'),'HLSmooth ONNX')
    if isinstance(report.get('onnx_bytes'),bool) or report.get('onnx_bytes')!=model.stat().st_size:
        raise ValueError('HLSmooth ONNX size mismatch')
    _hash_file(report.get('checkpoint'),report.get('checkpoint_sha256'),'HLSmooth checkpoint')
    if any(isinstance(report.get(k),bool) or not isinstance(report.get(k),int) or report[k]<1 for k in ('epoch','step')):
        raise ValueError('HLSmooth report requires completed epoch/step')
    contract=report.get('contract')
    if not isinstance(contract,dict) or _digest(contract)!=report.get('contract_sha256'):
        raise ValueError('HLSmooth contract SHA mismatch')
    if (contract.get('schema_version')!=1 or contract.get('architecture')!=ARCHITECTURE or contract.get('preset')!=FEATURE
            or contract.get('input_channels')!=4 or contract.get('output_channels')!=3
            or isinstance(contract.get('degree_endpoint'),bool) or contract.get('degree_endpoint')!=100
            or contract.get('crop')!=512 or contract.get('degree_control')!=DEGREE_CONTROL):
        raise ValueError('HLSmooth architecture/input/degree/full512 mismatch')
    if report.get('tensor_contract')!=TENSOR:raise ValueError('HLSmooth tensor/encoder contract mismatch')
    _kernel(contract.get('kernel_contract'))
    train,val,groups=_groups(contract,'HLSmooth')
    source_ckpt=_hash_file(contract.get('source_checkpoint'),contract.get('source_checkpoint_sha256'),'source masked body checkpoint')
    parent_contract_path=(Path(source_contract_path).resolve() if source_contract_path else source_ckpt.parent.parent/'masked-contract.json')
    old=_json(parent_contract_path)
    if not _valid_sha(contract.get('source_contract_sha256')) or _digest(old)!=contract['source_contract_sha256']:
        raise ValueError('source masked body contract canonical SHA mismatch')
    if (old.get('schema_version')!=1 or old.get('architecture')!='MaskedBodyUNet-RGBMask4-RGB3-v1'
            or old.get('preset')!='body_neutral_gray' or old.get('input_channels')!=4 or old.get('output_channels')!=3
            or old.get('degree_endpoint')!=100 or old.get('crop')!=512):
        raise ValueError('source must be full512 masked4 body-neutral checkpoint contract')
    old_train,old_val,old_groups=_groups(old,'warm start')
    if train!=old_train or val!=old_val:raise ValueError('HLSmooth split changed from warm start')
    teacher=contract.get('teacher')
    if not isinstance(teacher,dict) or set(teacher)!={'manifest','sha256'}:raise ValueError('HLSmooth teacher identity missing')
    teacher_path=_hash_file(teacher['manifest'],teacher['sha256'],'HLSmooth teacher manifest')
    manifest=_json(teacher_path);entry=manifest.get('teachers',{}).get(FEATURE,{})
    payload=entry.get('contract',{})
    if (manifest.get('schema')!=2 or payload.get('schema')!=2 or payload.get('preset')!=FEATURE
            or _digest(payload)!=entry.get('signature') or entry.get('signature')!=contract.get('teacher_signature')):
        raise ValueError('HLSmooth teacher signature/schema mismatch')
    if payload.get('size')!=512 or payload.get('params')!={'degree':100,'body_hlsmooth':100,'high_ui':30,'low_ui':40}:
        raise ValueError('HLSmooth teacher requires degree100 high30 low40 fixed512')
    if payload.get('models')!={}:raise ValueError('HLSmooth teacher is numerical kernel, not a neural body model')
    _kernel(payload.get('kernel_contract'))
    hashes=payload.get('source_sha256')
    if not isinstance(hashes,dict) or set(hashes)!=set(SOURCE_FILES):raise ValueError('HLSmooth source policy mismatch')
    for name,path in SOURCE_FILES.items():_hash_file(path,hashes[name],'HLSmooth '+name+' source')
    _hash_file(GENERATOR,payload.get('generator_sha256'),'HLSmooth generator')
    if not isinstance(payload.get('qualification'),str) or not payload['qualification'].strip():
        raise ValueError('HLSmooth qualification missing')
    parent_ref=payload.get('parent_body_pairs_manifest');parent_path=_reference(parent_ref,'parent body pairs manifest')
    if parent_ref!=contract.get('parent_body_pairs_manifest'):raise ValueError('parent body reference mismatch')
    expected_parent={'manifest':str(parent_path),'sha256':parent_ref['sha256']}
    if old.get('teacher')!=expected_parent or Path(old.get('pairs','')).resolve()!=parent_path.parent:
        raise ValueError('warm-start teacher does not match parent body manifest')
    pm=_json(parent_path);pe=pm.get('teachers',{}).get('body_neutral_gray',{});pp=pe.get('contract',{})
    if (pm.get('schema')!=2 or pp.get('preset')!='body_neutral_gray' or _digest(pp)!=pe.get('signature')
            or pe.get('signature')!=old.get('teacher_signature')):
        raise ValueError('parent body teacher signature mismatch')
    pairs=Path(contract.get('pairs','')).resolve()
    if pairs!=teacher_path.parent:raise ValueError('HLSmooth pairs/manifest path mismatch')
    commits,parent_commits=contract.get('commit_sha256'),contract.get('parent_commit_sha256');ids=set(train+val)
    if not isinstance(commits,dict) or set(commits)!=ids or not isinstance(parent_commits,dict) or set(parent_commits)!=ids:
        raise ValueError('HLSmooth/parent commit coverage mismatch')
    for key in ids:
        cp=_hash_file(pairs/'commits'/(key+'.json'),commits[key],'HLSmooth commit')
        parent_commit_path=_reference(parent_commits[key],'parent body commit')
        if parent_commit_path!=(parent_path.parent/'commits'/(key+'.json')).resolve():raise ValueError('parent body commit path mismatch')
        cc,pc=_json(cp),_json(parent_commit_path);source=pc.get('source_sha256')
        if (cc.get('schema')!=2 or pc.get('schema')!=2 or cc.get('status')!='complete' or pc.get('status')!='complete'
                or cc.get('parent_commit')!=parent_commits[key] or not _valid_sha(source)
                or cc.get('source_sha256')!=source or cc.get('source')!=pc.get('source')
                or groups[key]!='source-sha256--'+source or old_groups[key]!=pc.get('source_group_id')
                or cc.get('source_group_id')!=groups[key]
                or cc.get('teacher_signatures',{}).get(FEATURE)!=entry['signature']
                or pc.get('teacher_signatures',{}).get('body_neutral_gray')!=pe['signature']):
            raise ValueError('HLSmooth raw-source/group/commit lineage mismatch')
        for child_rel,parent_rel in ((f'{FEATURE}/input/{key}.png',f'body_neutral_gray/input/{key}.png'),(f'masks/{key}.png',f'masks/{key}.png')):
            ch,ph=cc.get('artifacts',{}).get(child_rel),pc.get('artifacts',{}).get(parent_rel)
            if not _valid_sha(ch) or ch!=ph:raise ValueError('HLSmooth input/mask differs from immutable parent')
    numeric=report.get('numerical_validation',{});tol=numeric.get('max_abs_tolerance');probes=numeric.get('probes')
    if (numeric.get('provider')!='CPUExecutionProvider' or isinstance(tol,bool) or not isinstance(tol,(float,int))
            or not np.isfinite(tol) or not 0<tol<=1e-4 or not isinstance(probes,list)):
        raise ValueError('invalid HLSmooth CPU numerical validation')
    required={(h,w,m) for h,w in ((256,256),(320,384)) for m in (0.,.25,1.)};found=set()
    for p in probes:
        shape,error,m=p.get('input_shape'),p.get('max_abs'),p.get('mask')
        if (not isinstance(shape,list) or len(shape)!=4 or shape[:2]!=[1,4]
                or not all(isinstance(v,int) and not isinstance(v,bool) and v>0 for v in shape)
                or isinstance(error,bool) or not isinstance(error,(float,int)) or not np.isfinite(error) or not 0<=error<=tol
                or isinstance(m,bool) or not isinstance(m,(float,int)) or not np.isfinite(m) or m not in (0.,.25,1.)
                or (m==0 and p.get('zero_exact') is not True) or (m!=0 and p.get('zero_exact') is not None)):
            raise ValueError('invalid HLSmooth numerical probe/zero-mask proof')
        found.add((shape[2],shape[3],m))
    if found!=required or len(probes)!=6:raise ValueError('six HLSmooth numerical probes required')
    report['consumer_source_contract_path']=str(parent_contract_path)
    return report


def _mask(value,shape):
    if value is None:raise ValueError('positive HLSmooth degree requires explicit body mask')
    m=np.asarray(value)
    if m.shape==shape[:2]:m=m[...,None]
    if m.shape!=shape[:2]+(1,) or m.dtype not in (np.dtype('float32'),np.dtype('float64')):
        raise ValueError('body mask must be matching HW/HW1 float32/float64')
    if not np.isfinite(m).all() or m.min()<0 or m.max()>1:raise ValueError('body mask must be finite [0,1]')
    return m.copy()


class MaskedHLSmoothStudent:
    """Fixed512 body-only endpoint; optional non512 mode is unqualified engineering adaptation."""
    def __init__(self,model_path,session_factory=None,report_path=None,source_contract_path=None,*,allow_unqualified_sizes=False):
        self.model_path=Path(model_path).resolve();self.report_path=report_path;self.source_contract_path=source_contract_path
        self.allow_unqualified_sizes=allow_unqualified_sizes
        self._factory=session_factory;self._session=None;self._lock=threading.Lock();self.report=None
    @property
    def session_loaded(self):return self._session is not None
    def _get_session(self):
        with self._lock:
            if self._session is None:
                self.report=verify_masked_hlsmooth_report(self.model_path,self.report_path,self.source_contract_path)
                if self._factory is None:
                    import onnxruntime as ort
                    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1;opts.log_severity_level=3
                    s=ort.InferenceSession(str(self.model_path),opts,providers=['CPUExecutionProvider'])
                else:s=self._factory(str(self.model_path))
                ins,outs=s.get_inputs(),s.get_outputs()
                if len(ins)!=1 or len(outs)!=1:raise ValueError('HLSmooth session requires one input/output')
                for v,c in ((ins[0],4),(outs[0],3)):
                    if v.type!='tensor(float)' or len(v.shape)!=4 or v.shape[1]!=c or any(isinstance(d,int) for d in v.shape[2:]):
                        raise ValueError('HLSmooth session requires dynamic float32 N4HW->N3HW')
                self._input_name,self._output_name=ins[0].name,outs[0].name;self._session=s
            return self._session
    def process(self,image,mask=None,degree=100):
        d=_degree(degree)
        if d==0:return _source_copy(image)
        return self.prepare(image,mask).at(d)
    def prepare(self,image,mask):
        src=_source_copy(image);m=_mask(mask,src.shape);h,w=src.shape[:2]
        if not self.allow_unqualified_sizes and (h,w)!=(512,512):
            raise ValueError('HLSmooth teacher is qualified only at512x512; non512 requires explicit unqualified-size opt-in')
        ph,pw=(-h)%16,(-w)%16
        rgb=np.pad(src.astype(np.float32),((0,ph),(0,pw),(0,0)),mode='edge')
        pm=np.pad(m.astype(np.float32),((0,ph),(0,pw),(0,0)),mode='constant')
        x=np.ascontiguousarray(np.concatenate([rgb,pm],2).transpose(2,0,1)[None],dtype=np.float32)
        s=self._get_session();outputs=s.run([self._output_name],{self._input_name:x})
        if not isinstance(outputs,(list,tuple)) or len(outputs)!=1:raise ValueError('HLSmooth invalid output list')
        y=np.asarray(outputs[0])
        if y.shape!=(1,3,h+ph,w+pw) or y.dtype!=np.float32 or not np.isfinite(y).all():
            raise ValueError('HLSmooth raw output shape/dtype/finite failure')
        raw=y[0].transpose(1,2,0);zero=pm[...,0]==0
        if not np.array_equal(raw[zero],rgb[zero]):raise ValueError('HLSmooth model changed zero-mask RGB beforeclip')
        endpoint=raw[:h,:w].clip(0,1).astype(src.dtype);endpoint=np.where(m>0,endpoint,src)
        return PreparedEndpoint(src,endpoint,preset=FEATURE)


__all__=['MaskedHLSmoothStudent','verify_masked_hlsmooth_report']
