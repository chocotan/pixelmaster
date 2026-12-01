"""Independent lazy CPU consumer for schema-3 RGB+bodymask MaskedBodyUNet.

No torch dependency, no expansion of existing RGB3 StudentEndpointModel policies.
Float32/float64 HWC RGB [0,1] accepted. Degree zero preserves dtype and exact values
without reading export files or constructing a session. Positive degrees require
an explicit matching float mask. CPU ORT is lazy and bounded to two threads.
Mask is conditioning plus exact-zero gate, never a second soft residual multiply.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading
import numpy as np

ARCHITECTURE='MaskedBodyUNet-RGBMask4-RGB3-v1'


def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _valid_sha(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def _hash_file(path,expected,label):
    if not _valid_sha(expected) or not Path(path).is_file() or _sha(path)!=expected:
        raise ValueError(label+' missing or SHA mismatch')


def verify_masked_report(model_path,report_path=None):
    """Verify serialized provenance only; never deserialize torch checkpoint bytes."""
    model=Path(model_path).resolve()
    path=Path(report_path).resolve() if report_path else model.with_suffix('.onnx.export.json')
    report=json.loads(path.read_text())
    if (report.get('schema_version')!=3 or report.get('status')!='passed' or
        report.get('feature')!='body_neutral_gray' or report.get('architecture')!=ARCHITECTURE):
        raise ValueError('expected qualified schema3 masked body4->RGB3 report')
    _hash_file(model,report.get('onnx_sha256'),'masked ONNX')
    _hash_file(report.get('checkpoint',''),report.get('checkpoint_sha256'),'masked checkpoint')
    contract=report.get('contract')
    if not isinstance(contract,dict) or _digest(contract)!=report.get('contract_sha256'):
        raise ValueError('masked report contract SHA mismatch')
    if (contract.get('schema_version')!=1 or contract.get('architecture')!=ARCHITECTURE or contract.get('input_channels')!=4 or
        contract.get('output_channels')!=3 or contract.get('preset')!='body_neutral_gray' or
        contract.get('degree_endpoint')!=100):
        raise ValueError('masked architecture/input/output/degree contract mismatch')
    tensor=report.get('tensor_contract',{})
    if (tensor.get('input')!='float32 NCHW RGB[0,1]+bodymask[0,1], 4 channels' or
        tensor.get('output')!='3-channel RGB raw endpoint' or tensor.get('spatial_multiple')!=16 or
        tensor.get('zero_mask')!='torch.where exact RGB copy' or
        tensor.get('soft_mask')!='condition only, no second multiply'):
        raise ValueError('masked tensor contract mismatch')
    _hash_file(contract.get('source_checkpoint',''),contract.get('source_checkpoint_sha256'),'source RGB checkpoint')
    if not _valid_sha(contract.get('source_contract_sha256')):raise ValueError('source contract SHA missing')
    train,val=contract.get('train'),contract.get('val')
    if any(not isinstance(ids,list) or not ids or not all(isinstance(i,str) and i for i in ids) or len(ids)!=len(set(ids)) for ids in (train,val)):
        raise ValueError('invalid source split IDs')
    if set(train)&set(val):raise ValueError('train/val ID leakage')
    groups=contract.get('source_groups')
    if (not isinstance(groups,dict) or set(groups)!=set(train+val) or
        any(not isinstance(g,str) or not g.strip() for g in groups.values()) or
        _digest(groups)!=contract.get('source_groups_sha256')):raise ValueError('source group map/signature mismatch')
    if {groups[k] for k in train}&{groups[k] for k in val}:raise ValueError('source group leakage')
    teacher=contract.get('teacher',{})
    _hash_file(teacher.get('manifest',''),teacher.get('sha256'),'teacher manifest')
    manifest=json.loads(Path(teacher['manifest']).read_text())
    entry=manifest.get('teachers',{}).get('body_neutral_gray',{})
    payload=entry.get('contract',{})
    if (manifest.get('schema')!=2 or payload.get('schema')!=2 or payload.get('preset')!='body_neutral_gray' or
        payload.get('size')!=512 or _digest(payload)!=entry.get('signature') or
        entry.get('signature')!=contract.get('teacher_signature')):raise ValueError('teacher signature/role mismatch')
    params=payload.get('params',{})
    if isinstance(params.get('neutral_gray'),bool) or params.get('neutral_gray')!=100:
        raise ValueError('teacher must be body degree100')
    sources=payload.get('source_sha256',{});models=payload.get('models',{})
    if set(sources)!={'body_neutral','blend','runtime'} or not all(_valid_sha(v) for v in sources.values()):
        raise ValueError('teacher body source policy mismatch')
    if not {'zxh','skin_body_seg','skin_full_seg'}.issubset(models) or not models or not all(_valid_sha(v) for v in models.values()):
        raise ValueError('teacher body model policy mismatch')
    numerical=report.get('numerical_validation',{});tol=numerical.get('max_abs_tolerance');probes=numerical.get('probes',[])
    if not isinstance(tol,(float,int)) or not np.isfinite(tol) or not 0<tol<=1e-4:
        raise ValueError('numerical fidelity tolerance missing/invalid')
    required={(256,256,0.0),(256,256,.25),(256,256,1.0),(320,384,0.0),(320,384,.25),(320,384,1.0)}
    found=set()
    for probe in probes:
        shape=probe.get('input_shape',[]);error=probe.get('max_abs')
        if (len(shape)!=4 or shape[:2]!=[1,4] or not isinstance(error,(float,int)) or not np.isfinite(error) or not 0<=error<=tol):
            raise ValueError('invalid numerical fidelity probe')
        found.add((shape[2],shape[3],probe.get('mask')))
    if not required.issubset(found):raise ValueError('mask0/soft/1 numerical probes incomplete')
    return report


def _image(value):
    a=np.asarray(value)
    if a.dtype not in (np.dtype('float32'),np.dtype('float64')) or a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<1:
        raise ValueError('image must be nonempty HWC RGB float32/float64')
    if not np.isfinite(a).all() or a.min()<0 or a.max()>1:raise ValueError('image range must be finite [0,1]')
    return a


def _mask(value,shape):
    if value is None:raise ValueError('positive body degree requires an explicit body mask')
    m=np.asarray(value)
    if m.shape==shape[:2]:m=m[...,None]
    if m.shape!=shape[:2]+(1,) or m.dtype not in (np.dtype('float32'),np.dtype('float64')):
        raise ValueError('mask must be matching HW or HW1 float32/float64')
    if not np.isfinite(m).all() or m.min()<0 or m.max()>1:raise ValueError('mask must be finite [0,1]')
    return m


def _degree(value):
    if isinstance(value,(bool,np.bool_)) or not np.isscalar(value) or not np.isfinite(value) or not 0<=value<=100:
        raise ValueError('degree must be finite [0,100]')
    return float(value)


@dataclass(frozen=True)
class PreparedMaskedBodyEndpoint:
    source: np.ndarray
    endpoint100: np.ndarray
    blend_mask: np.ndarray

    def __post_init__(self):
        src=_image(self.source).copy();endpoint=_image(self.endpoint100).copy();m=_mask(self.blend_mask,src.shape).copy()
        if endpoint.shape!=src.shape:raise ValueError('endpoint shape mismatch')
        if not np.array_equal(endpoint[m[...,0]==0],src[m[...,0]==0]):raise ValueError('endpoint mask-zero contract violation')
        for a in (src,endpoint,m):a.setflags(write=False)
        object.__setattr__(self,'source',src);object.__setattr__(self,'endpoint100',endpoint);object.__setattr__(self,'blend_mask',m)

    def at(self,degree):
        d=_degree(degree)
        if d==0:return self.source.copy()
        if d==100:return self.endpoint100.copy()
        m=self.blend_mask;a100=np.clip(2*m,0,1)
        ratio=np.divide(np.clip(2*m*(d/100),0,1),a100,out=np.zeros_like(m),where=a100>0)
        result=self.source+(self.endpoint100-self.source)*ratio
        return np.where(m>0,result,self.source).astype(self.source.dtype,copy=False)


class MaskedBodyStudent:
    """Lazy, source-bound CPU model. Session factory(path) permits CPU fake fixtures."""
    def __init__(self,model_path,session_factory=None,report_path=None):
        self.model_path=Path(model_path);self.report_path=report_path
        self._factory=session_factory;self._session=None;self._lock=threading.Lock();self.report=None

    def _get_session(self):
        with self._lock:
            if self._session is None:
                self.report=verify_masked_report(self.model_path,self.report_path)
                if self._factory is None:
                    import onnxruntime as ort
                    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
                    options.log_severity_level=3
                    session=ort.InferenceSession(str(self.model_path),options,providers=['CPUExecutionProvider'])
                else:session=self._factory(str(self.model_path))
                inputs,outputs=session.get_inputs(),session.get_outputs()
                if (len(inputs)!=1 or len(outputs)!=1 or inputs[0].type!='tensor(float)' or outputs[0].type!='tensor(float)' or
                    len(inputs[0].shape)!=4 or inputs[0].shape[1]!=4 or len(outputs[0].shape)!=4 or outputs[0].shape[1]!=3):
                    raise ValueError('session must expose float32 N4HW input and N3HW output')
                self._session=session
            return self._session

    def process(self,image,mask=None,degree=100):
        source=_image(image)
        if _degree(degree)==0:return source.copy()
        return self.prepare(source,mask).at(degree)

    def prepare(self,image,mask):
        source=_image(image);m=_mask(mask,source.shape)
        session=self._get_session();h,w=source.shape[:2];ph,pw=(-h)%16,(-w)%16
        rgb32=source.astype(np.float32)
        pad_rgb=np.pad(rgb32,((0,ph),(0,pw),(0,0)),mode='edge')
        pad_mask=np.pad(m.astype(np.float32),((0,ph),(0,pw),(0,0)),mode='constant')
        tensor=np.ascontiguousarray(np.concatenate([pad_rgb,pad_mask],2).transpose(2,0,1)[None],dtype=np.float32)
        output=session.run(None,{session.get_inputs()[0].name:tensor})[0]
        if output.shape!=(1,3,h+ph,w+pw) or output.dtype!=np.float32 or not np.isfinite(output).all():
            raise ValueError('masked output shape/dtype/finite contract violation')
        raw=output[0].transpose(1,2,0)
        zero=pad_mask[...,0]==0
        # Assert BEFORE numpy hard protection/clip, so wrong model implementations cannot hide behind the wrapper.
        if not np.array_equal(raw[zero],pad_rgb[zero]):raise ValueError('model changed mask-zero RGB; strict contract violation')
        endpoint=raw[:h,:w].clip(0,1).astype(source.dtype)
        endpoint=np.where(m>0,endpoint,source)
        return PreparedMaskedBodyEndpoint(source,endpoint,m)
