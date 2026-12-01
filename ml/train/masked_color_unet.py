"""Five-channel body-tone research student, with explicit one-time known-alpha composition.

Input N5HW = RGB + SKIN_FULL conditioning + body editmask, all [0,1].
Output N3HW is a finished strength100 endpoint, NOT a rawD/control layer. No degree
input; consumers interpolate source->endpoint externally and never mask it again.
Original teacher deadzone is learned through endpoint targets, not imposed as a
hard gate during training. This architecture is separate from legacy LightUNet.
"""
import torch
from torch import nn
import torch.nn.functional as F

ARCHITECTURE = 'MaskedColorUNet-RGBFullEdit5-RGB3-v1'


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.GELU(),
                         nn.Conv2d(cout,cout,3,padding=1),nn.GELU())


def weighted_color_stats(rgb, weight):
    """Per-image mean/std (six values). Empty masks give finite zero statistics."""
    mass=weight.sum((2,3)).clamp_min(1e-6)
    mean=(rgb*weight).sum((2,3))/mass
    variance=((rgb-mean[:,:,None,None]).square()*weight).sum((2,3))/mass
    # Positive epsilon keeps gradients finite for constant/empty supports.
    std=(variance.clamp_min(0)+1e-8).sqrt()
    present=(weight.sum((2,3))>0).to(rgb.dtype)
    return torch.cat([mean,std*present],dim=1)


def compose_raw_color(source, raw, editmask):
    """Apply known shader1119 alpha ONCE to a raw prediction (not an old endpoint)."""
    alpha=(3*editmask).clamp(0,1)
    return source+alpha*(raw.clamp(0,1)-source)


class MaskedColorUNet(nn.Module):
    def __init__(self,base=16,local_scale=.1,gain_scale=.25,bias_scale=.1):
        super().__init__()
        if not isinstance(base,int) or base<1:raise ValueError('positive integer base required')
        self.base=base;self.local_scale=local_scale;self.gain_scale=gain_scale;self.bias_scale=bias_scale
        c1,c2,c3,c4=base,base*2,base*4,base*8
        self.e1=block(5,c1);self.e2=block(c1,c2);self.e3=block(c2,c3);self.e4=block(c3,c4)
        self.bot=nn.Sequential(nn.Conv2d(c4,c4,3,padding=2,dilation=2),nn.GELU(),nn.Conv2d(c4,c4,3,padding=1),nn.GELU())
        self.d4=block(c4*2,c4);self.d3=block(c4+c3,c3);self.d2=block(c3+c2,c2);self.d1=block(c2+c1,c1)
        self.local_head=nn.Conv2d(c1,3,3,padding=1)
        self.global_mlp=nn.Sequential(nn.Linear(c4+14,64),nn.GELU(),nn.Linear(64,6))
        nn.init.zeros_(self.local_head.weight);nn.init.zeros_(self.local_head.bias)
        nn.init.zeros_(self.global_mlp[-1].weight);nn.init.zeros_(self.global_mlp[-1].bias)

    def config(self):
        return dict(name=ARCHITECTURE,in_ch=5,out_ch=3,base=self.base,local_scale=self.local_scale,
                    gain_scale=self.gain_scale,bias_scale=self.bias_scale,
                    output='finished strength100 endpoint, alpha=clip(3*editmask) composed once',
                    conditioning='SKIN_FULL and body editmask; global masked RGB mean/std and encoder pooling',
                    deadzone='not hard-gated during training; target includes teacher deadzone')

    def forward(self,x):
        source=x[:,:3];full=x[:,3:4];edit=x[:,4:5]
        s1=self.e1(x);s2=self.e2(F.avg_pool2d(s1,2));s3=self.e3(F.avg_pool2d(s2,2));s4=self.e4(F.avg_pool2d(s3,2))
        b=self.bot(F.avg_pool2d(s4,2))
        stats=torch.cat([weighted_color_stats(source,full),weighted_color_stats(source,edit),
                         full.mean((2,3)),edit.mean((2,3)),b.mean((2,3))],dim=1)
        params=self.global_mlp(stats)
        gain=self.gain_scale*torch.tanh(params[:,:3])[:,:,None,None]
        bias=self.bias_scale*torch.tanh(params[:,3:])[:,:,None,None]
        def up(t,shape):return F.interpolate(t,size=shape,mode='bilinear',align_corners=False)
        d4=self.d4(torch.cat([up(b,s4.shape[-2:]),s4],1))
        d3=self.d3(torch.cat([up(d4,s3.shape[-2:]),s3],1))
        d2=self.d2(torch.cat([up(d3,s2.shape[-2:]),s2],1))
        d1=self.d1(torch.cat([up(d2,s1.shape[-2:]),s1],1))
        raw=source*(1+gain)+bias+self.local_scale*self.local_head(d1)
        return compose_raw_color(source,raw,edit)


def validate_input(x):
    if x.ndim!=4 or x.shape[1]!=5 or min(x.shape[-2:])<16 or any(s%16 for s in x.shape[-2:]):
        raise ValueError('input must be N5HW with spatial dimensions>=16 divisible16')
    if not x.is_floating_point() or not torch.isfinite(x).all() or x.min()<0 or x.max()>1:
        raise ValueError('input must be finite floating point [0,1]')


def blend_degree(source,endpoint,degree):
    if not isinstance(degree,(int,float)) or not 0<=degree<=100:
        raise ValueError('degree must be finite within0..100')
    if degree==0:return source.clone()
    return source+(endpoint-source)*(degree/100)
