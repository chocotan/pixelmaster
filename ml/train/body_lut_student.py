"""Shared4ch native body-tone latent student, independent schema5 architecture.

InputRGB+SKIN_FULL; outputs raw60 coefficients (not softmax) and12 spatial softmax
attention channels. Same weights run twice. No editmask/degree enters predictor;
fixed native basis, two-stage LUT kernel and outeredit blend belong to the bundle.
"""
import torch
from torch import nn
import torch.nn.functional as F

ARCHITECTURE='BodyLUTStudent-RGBFull4-Coeff60-Attention12-v1'


def block(cin,cout):
 return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.GELU(),nn.Conv2d(cout,cout,3,padding=1),nn.GELU())


class BodyLUTStudent(nn.Module):
 def __init__(self,base=16,coefficient_mean=None,coefficient_std=None,attention_prior=None):
  super().__init__()
  if not isinstance(base,int) or base<1:raise ValueError('positive integer base required')
  self.base=base;c1,c2,c3,c4=base,2*base,4*base,8*base
  self.e1=block(4,c1);self.e2=block(c1,c2);self.e3=block(c2,c3);self.e4=block(c3,c4)
  self.bot=block(c4,c4);self.d4=block(2*c4,c4);self.d3=block(c4+c3,c3);self.d2=block(c3+c2,c2);self.d1=block(c2+c1,c1)
  self.coefficient_head=nn.Sequential(nn.Linear(c4,128),nn.GELU(),nn.Linear(128,60))
  self.attention_head=nn.Conv2d(c1,12,3,padding=1)
  mean=torch.zeros(60) if coefficient_mean is None else torch.as_tensor(coefficient_mean,dtype=torch.float32).clone()
  std=torch.ones(60) if coefficient_std is None else torch.as_tensor(coefficient_std,dtype=torch.float32).clone()
  prior=torch.full((12,),1/12) if attention_prior is None else torch.as_tensor(attention_prior,dtype=torch.float32).clone()
  if mean.shape!=(60,) or std.shape!=(60,) or prior.shape!=(12,) or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std<=0).any():
   raise ValueError('finite mean/std60 with positive std required')
  if not torch.isfinite(prior).all() or (prior<0).any() or float(prior.sum())<=0:raise ValueError('nonnegative finite attention prior required')
  prior=prior.clamp_min(1e-8);prior=prior/prior.sum()
  self.register_buffer('coefficient_mean',mean);self.register_buffer('coefficient_std',std)
  nn.init.zeros_(self.coefficient_head[-1].weight);nn.init.zeros_(self.coefficient_head[-1].bias)
  nn.init.zeros_(self.attention_head.weight)
  with torch.no_grad():self.attention_head.bias.copy_(prior.log())

 def config(self):
  return dict(name=ARCHITECTURE,in_ch=4,coefficient_channels=60,attention_channels=12,base=self.base,
              coefficients='absolute native coefficients, arbitrary signed; whitened with train-only statistics for loss',
              attentions='spatial softmax over12 channels at input spatial extent',shared_two_stage=True)

 def forward(self,x):
  s1=self.e1(x);s2=self.e2(F.avg_pool2d(s1,2));s3=self.e3(F.avg_pool2d(s2,2));s4=self.e4(F.avg_pool2d(s3,2))
  b=self.bot(F.avg_pool2d(s4,2));z=self.coefficient_head(b.mean((2,3)))
  coefficients=self.coefficient_mean[None]+self.coefficient_std[None]*z
  def up(t,shape):return F.interpolate(t,size=shape,mode='bilinear',align_corners=False)
  d4=self.d4(torch.cat([up(b,s4.shape[-2:]),s4],1));d3=self.d3(torch.cat([up(d4,s3.shape[-2:]),s3],1))
  d2=self.d2(torch.cat([up(d3,s2.shape[-2:]),s2],1));d1=self.d1(torch.cat([up(d2,s1.shape[-2:]),s1],1))
  attention=F.softmax(self.attention_head(d1),dim=1)
  return coefficients,attention


def validate_input(x):
 if x.ndim!=4 or x.shape[1]!=4 or min(x.shape[-2:])<16 or any(n%16 for n in x.shape[-2:]):raise ValueError('finite N4HW with dimensions divisible16 required')
 if not x.is_floating_point() or not torch.isfinite(x).all() or x.min()<0 or x.max()>1:raise ValueError('input must be floating pointRGB+SKIN_FULL0..1')


def latent_losses(coefficients,attention,target_coefficients,target_attention,coefficient_std):
 if coefficients.shape!=target_coefficients.shape or coefficients.ndim!=2 or coefficients.shape[1]!=60:raise ValueError('matchingN60 coefficient tensors required')
 if attention.shape!=target_attention.shape or attention.ndim!=4 or attention.shape[1]!=12:raise ValueError('matchingN12HW attention required')
 mse=((coefficients-target_coefficients)/coefficient_std[None]).square().mean()
 teacher=target_attention.float()
 kl=(teacher*(teacher.clamp_min(1e-8).log()-attention.float().clamp_min(1e-8).log())).sum(dim=1).mean()
 return mse,kl
