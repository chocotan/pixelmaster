"""Four-input body retouching U-Net: native RGB plus body blend mask; RGB output only.

Mask conditions the network and gates exactly zero support via torch.where. It is
NOT multiplied into residual magnitude again: target already contains the soft mask.
This architecture is distinct from the three-input LightUNet export contract.
"""
import numpy as np
import torch
import torch.nn.functional as F
from unet import LightUNet


class MaskedBodyUNet(LightUNet):
    def __init__(self,base=32,residual_scale=.1):
        super().__init__(in_ch=4,out_ch=3,base=base,residual_scale=residual_scale)

    def forward(self,x):
        rgb,mask=x[:,:3],x[:,3:4]
        s1=self.e1(x)
        s2=self.e2(F.avg_pool2d(s1,2))
        s3=self.e3(F.avg_pool2d(s2,2))
        s4=self.e4(F.avg_pool2d(s3,2))
        b=self.bot(F.avg_pool2d(s4,2))
        def up(t,reference):return F.interpolate(t,size=reference.shape[-2:],mode='bilinear',align_corners=False)
        d4=self.d4(torch.cat([up(b,s4),s4],1))
        d3=self.d3(torch.cat([up(d4,s3),s3],1))
        d2=self.d2(torch.cat([up(d3,s2),s2],1))
        d1=self.d1(torch.cat([up(d2,s1),s1],1))
        return torch.where(mask>0,rgb+self.residual_scale*self.head(d1),rgb)

    def delta(self,x):
        return self.forward(x)-x[:,:3]

    def init_rgb_weights(self,state):
        """Copy all old RGB weights exactly; new mask-column weights start at zero."""
        expanded={key:value.detach().clone() for key,value in state.items()}
        weight=expanded['e1.0.weight']
        if weight.ndim!=4 or weight.shape[1]!=3:raise ValueError('source must have three RGB input channels')
        expanded['e1.0.weight']=torch.cat([weight,torch.zeros_like(weight[:,:1])],1)
        self.load_state_dict(expanded,strict=True)
        if any(not torch.isfinite(v).all() for v in self.state_dict().values()):
            raise ValueError('nonfinite warm-start model weights')



def endpoint_at_degree(source,endpoint100,mask,degree):
    """External body slider using the SAME stored blend m, not a new soft multiply.

    m reconstructed from PNG is a quantized approximation of original float m.
    """
    if not np.isscalar(degree) or isinstance(degree,(bool,np.bool_)) or not np.isfinite(degree) or not 0<=degree<=100:
        raise ValueError('body degree must be finite in [0,100]')
    if degree==0:return source.copy()
    if degree==100:return endpoint100.copy()
    a100=np.clip(2*mask,0,1)
    ratio=np.divide(np.clip(2*mask*(degree/100),0,1),a100,out=np.zeros_like(a100),where=a100>0)
    return source+(endpoint100-source)*ratio[...,None]
