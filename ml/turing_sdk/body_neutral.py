"""Recovered opaque Body ZXH145 blend with explicit engineering masks.

Network145 is shared with Face. Body shader878 uses a(d)=saturate(2*m*d/100),
m=BodyMask*FullMask*(1-NavelsMask). Masks and original chip production are not
recovered end to end; callers must provide/record their mask adaptations explicitly.
No face-student model is relabelled as a body student. No degree is learned here.
"""
from dataclasses import dataclass
import numpy as np

from .runtime import run_dynamic
from .blend import linear_light_opaque


def _mask(value, shape, name):
    a=np.asarray(value,dtype=np.float32)
    if a.shape!=shape[:2]+(1,) or not np.isfinite(a).all() or a.min()<0 or a.max()>1:
        raise ValueError(name+' must be finite HxWx1 in [0,1]')
    return a


def _degree(value):
    if isinstance(value,(bool,np.bool_)) or not np.isscalar(value) or not np.isfinite(value) or not 0<=value<=100:
        raise ValueError('body degree must be finite in [0,100]')
    return float(value)


@dataclass(frozen=True)
class PreparedBodyEndpoint:
    """Opaque body endpoint100 + SAME m; reuse saturating degree without reinference."""
    source: np.ndarray
    endpoint100: np.ndarray
    blend_mask: np.ndarray

    def __post_init__(self):
        s=np.array(self.source,dtype=np.float32,copy=True)
        e=np.array(self.endpoint100,dtype=np.float32,copy=True)
        if s.ndim!=3 or s.shape[-1]!=3 or e.shape!=s.shape or not np.isfinite(s).all() or not np.isfinite(e).all():
            raise ValueError('source/endpoint must be finite matching HxWx3')
        if s.min()<0 or s.max()>1 or e.min()<0 or e.max()>1:raise ValueError('endpoint/source range must be [0,1]')
        m=_mask(self.blend_mask,s.shape,'blend_mask').copy()
        for a in (s,e,m):a.setflags(write=False)
        object.__setattr__(self,'source',s);object.__setattr__(self,'endpoint100',e);object.__setattr__(self,'blend_mask',m)

    def at(self,degree):
        d=_degree(degree)
        if d==0:return self.source.copy()
        if d==100:return self.endpoint100.copy()
        a100=np.clip(2*self.blend_mask,0,1)
        ad=np.clip(2*self.blend_mask*np.float32(d/100),0,1)
        ratio=np.divide(ad,a100,out=np.zeros_like(ad),where=a100>0)
        return self.source+(self.endpoint100-self.source)*ratio


def prepare_body_neutral(rt,source,body_mask,full_mask,navels_mask):
    """Prepare engineering Body ZXH100 endpoint from raw shared145 network.

    Navel input is mandatory: a zero mask must be explicitly declared by callers,
    not silently advertised as original navel protection. Runtime uses only supplied
    regions. The default32 alignment is network architecture, not original chip ROI.
    """
    source=np.asarray(source,dtype=np.float32)
    if source.ndim!=3 or source.shape[-1]!=3 or not np.isfinite(source).all() or source.min()<0 or source.max()>1:
        raise ValueError('source must be finite RGB HxWx3 in [0,1]')
    body=_mask(body_mask,source.shape,'body_mask')
    full=_mask(full_mask,source.shape,'full_mask')
    navels=_mask(navels_mask,source.shape,'navels_mask')
    control=run_dynamic(rt,'zxh',source,multiple=32,max_side=None)
    endpoint=linear_light_opaque(source,control,2.0,body,full,navels)
    return PreparedBodyEndpoint(source,endpoint,body*full*(1-navels))
