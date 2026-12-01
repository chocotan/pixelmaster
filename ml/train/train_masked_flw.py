#!/usr/bin/env python3
"""Independent head-ROI RGB+facemask FLW training with verified parent crop lineage.

CUDA_VISIBLE_DEVICES=0 python train/train_masked_flw.py --pairs <head-flw> \
 --source-checkpoint <oldflw/ckpt/best.pt> --out <newrun> --expected-gpu 'RTX 5090' \
 --epochs 40 --batch 16 --crop 256 --workers 4 --lr 1e-4

FP32 default. This is engineering masked-flw research with frozen head-region source photos,
not production coverage. Encoder clears mask-zero RGB internally; original RGB
bypasses to the exact-zero output region. Stored source/teacher PNGs are unchanged.
Old split IDs and active three-channel training runs are never mutated.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from masked_body_unet import MaskedBodyUNet
from evaluate_feature import degree_endpoint
from train_unet import PairDataset,list_pairs,file_sha,contract_sha,teacher_identity,select_device,ssim_loss,weighted_retouch_l1
from export_unet import validate_checkpoint
from evaluate_blemish import image_metrics,summarize,contact_sheet,select_examples

ARCHITECTURE='MaskedFaceUNet-RGBMask4-RGB3-v1'
ROI_ADAPTER='face_skin_bbox_head_context1p4_resize512'


class MaskedFaceUNet(MaskedBodyUNet):
    """Exclude mask-zero RGB from encoder, preserve original RGB on output bypass.

    Soft positive mask values condition the encoder without scaling image colors.
    """
    def forward(self,x):
        rgb,mask=x[:,:3],x[:,3:4]
        isolated=torch.cat([torch.where(mask>0,rgb,torch.zeros_like(rgb)),mask],1)
        repaired=super().forward(isolated)
        return torch.where(mask>0,repaired,rgb)


def endpoint_at_degree(source,endpoint,mask,degree):
    return degree_endpoint(source,endpoint,degree,'flw',mask)



def _reference(value,label):
    if not isinstance(value,dict) or set(value)!={'path','sha256'}:
        raise ValueError(label+' must contain exact path/SHA identity')
    path=Path(value['path']).resolve()
    if not path.is_file() or file_sha(path)!=value['sha256']:raise ValueError(label+' hash mismatch')
    return path


def prepare_source(checkpoint_path,pairs,out,crop):
    checkpoint_path,pairs,out=Path(checkpoint_path).resolve(),Path(pairs).resolve(),Path(out).resolve()
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    identity=validate_checkpoint(checkpoint);old=checkpoint['contract']
    if identity['preset']!='flw':raise ValueError('source checkpoint must be validated RGB FLW')
    if out.exists() and any(out.iterdir()):raise ValueError('new empty output directory required')
    if out==checkpoint_path.parent.parent:raise ValueError('cannot overwrite source run')
    manifest=json.loads((pairs/'manifest.json').read_text())
    entry=manifest.get('teachers',{}).get('flw',{});payload=entry.get('contract',{})
    from export_unet import validate_teacher_policy
    if manifest.get('schema')!=2 or payload.get('schema')!=2 or payload.get('preset')!='flw' or contract_sha(payload)!=entry.get('signature'):
        raise ValueError('head teacher signature/schema mismatch')
    validate_teacher_policy(payload,'flw')
    parent_ref=manifest.get('parent_manifest',payload.get('parent_manifest'))
    parent_path=_reference(parent_ref,'parent manifest')
    if manifest.get('roi_adaptername',payload.get('roi_adaptername'))!=ROI_ADAPTER:
        raise ValueError('unapproved head ROI adapter')
    if {'manifest':str(parent_path),'sha256':parent_ref['sha256']}!=old['teacher']:
        raise ValueError('head teacher parent must match source checkpoint teacher exactly')
    parent_manifest=json.loads(parent_path.read_text())
    parent_payload=parent_manifest.get('teachers',{}).get('flw',{}).get('contract',{})
    if payload['source_sha256']!=parent_payload.get('source_sha256') or payload['models']!=parent_payload.get('models') or payload['params']!=parent_payload.get('params'):
        raise ValueError('head adapter cannot change parent teacher models/source/parameters')
    groups={};verified=set(list_pairs(pairs,'flw',source_groups=groups))
    parent_groups={};parent_verified=set(list_pairs(parent_path.parent,'flw',source_groups=parent_groups))
    ids=old['train']+old['val']
    if not set(ids).issubset(verified&parent_verified):raise ValueError('original split IDs missing committed head/parent data')
    if {groups[k] for k in old['train']}&{groups[k] for k in old['val']}:raise ValueError('head source group leakage')
    commits={};parent_commits={}
    import cv2
    for key in ids:
        cp=pairs/'commits'/f'{key}.json';record=json.loads(cp.read_text())
        pp=_reference(record.get('parent_commit'),'parent commit')
        if pp!=(parent_path.parent/'commits'/f'{key}.json').resolve():raise ValueError('head parent commit ID/path mismatch')
        parent=json.loads(pp.read_text())
        if (record.get('source_sha256')!=parent.get('source_sha256') or groups[key]!=parent_groups[key] or
            (old.get('source_groups') and old['source_groups'].get(key)!=groups[key])):
            raise ValueError('head source hash/group differs from parent')
        roi=record.get('parent_crop_xywh',record.get('crop_native_xywh'))
        if not isinstance(roi,list) or len(roi)!=4 or any(isinstance(v,bool) or not isinstance(v,int) for v in roi):
            raise ValueError('head commit must record integer parent_crop_xywh')
        x,y,w,h=roi
        if min(x,y)<0 or min(w,h)<1 or x+w>512 or y+h>512:raise ValueError('head parent crop outside512')
        for rel in (f'flw/input/{key}.png',f'flw/target/{key}.png',f'masks/{key}.png'):
            original=cv2.imread(str(parent_path.parent/rel),cv2.IMREAD_UNCHANGED)
            current=cv2.imread(str(pairs/rel),cv2.IMREAD_UNCHANGED)
            expected=cv2.resize(original[y:y+h,x:x+w],(512,512),interpolation=cv2.INTER_AREA)
            if current is None or not np.array_equal(current,expected):raise ValueError('head artifact not exact approved parent crop/resize')
        commits[key]=file_sha(cp);parent_commits[key]={'path':str(pp),'sha256':file_sha(pp)}
    contract=dict(schema_version=1,architecture=ARCHITECTURE,input_channels=4,output_channels=3,preset='flw',
        degree_endpoint=100,pairs=str(pairs),crop=crop,train=old['train'],val=old['val'],
        teacher=teacher_identity(pairs/'manifest.json'),teacher_signature=entry['signature'],
        parent_manifest=parent_ref,parent_commit_sha256=parent_commits,roi_adaptername=ROI_ADAPTER,
        source_groups={key:groups[key] for key in sorted(ids)},commit_sha256=commits,
        source_checkpoint=str(checkpoint_path),source_checkpoint_sha256=file_sha(checkpoint_path),
        source_contract_sha256=checkpoint['contract_sha256'],
        mask_semantics='encoder zeroes excluded RGB before convolution; original RGB bypass; fourth channel conditioning; exact-zero output gate; positive soft mask never multiplies RGB/residual again')
    contract['source_groups_sha256']=contract_sha(contract['source_groups'])
    return checkpoint,contract


def load_image(pairs,key,kind,size=512):
    import cv2
    rel=f'masks/{key}.png' if kind=='mask' else f'flw/{kind}/{key}.png'
    image=cv2.imread(str(pairs/rel),cv2.IMREAD_GRAYSCALE if kind=='mask' else cv2.IMREAD_COLOR)
    expected=(size,size) if kind=='mask' else (size,size,3)
    if image is None or image.shape!=expected:raise ValueError('invalid full512 image/mask '+rel)
    if kind!='mask':image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    return image.astype(np.float32)/255


def assert_sources(contract):
    pairs=Path(contract['pairs'])
    if teacher_identity(pairs/'manifest.json')!=contract['teacher']:raise ValueError('teacher version changed during run')
    if file_sha(Path(contract['source_checkpoint']))!=contract['source_checkpoint_sha256']:
        raise ValueError('source checkpoint changed during run')
    _reference(contract['parent_manifest'],'parent manifest')
    for ref in contract['parent_commit_sha256'].values():_reference(ref,'parent commit')
    for key,expected in contract['commit_sha256'].items():
        if file_sha(pairs/'commits'/f'{key}.json')!=expected:raise ValueError('committed pair metadata changed')


def _tensor(image):return torch.from_numpy(np.ascontiguousarray(image.transpose(2,0,1)[None])).float()


@torch.no_grad()
def evaluate_predictor(predict,contract,out=None):
    pairs=Path(contract['pairs']);rows=[]
    for key in contract['val']:
        src=load_image(pairs,key,'input');teacher=load_image(pairs,key,'target');mask=load_image(pairs,key,'mask')
        inp=np.concatenate([src,mask[...,None]],2)
        pred=np.asarray(predict(inp))
        if pred.shape!=src.shape or not np.isfinite(pred).all():raise ValueError('invalid masked student RGB prediction')
        if not np.array_equal(pred[mask==0],src[mask==0]):raise ValueError('mask-zero RGB not exactly preserved')
        pred=pred.clip(0,1)
        row=dict(id=key,zero_mask_pixels=int((mask==0).sum()),zero_mask_max_abs=0.0,
                 **image_metrics(src,teacher,pred,mask))
        row['degrees']={}
        for degree in (0,25,50,75,100):
            mixed=endpoint_at_degree(src,pred,mask,degree)
            if degree==0 and not np.array_equal(mixed,src):raise ValueError('degree0 must preserve exact RGB')
            expected=endpoint_at_degree(src,teacher,mask,degree)
            row['degrees'][str(degree)]={'teacher_mae':float(np.abs(mixed-expected).mean())}
        rows.append(row)
    metrics=summarize(rows)
    metrics['zero_mask_max_abs']=0.0
    metrics['zero_mask_pixels']=sum(r['zero_mask_pixels'] for r in rows)
    if out is not None:
        examples=[]
        for key in select_examples(rows)[:8]:
            src=load_image(pairs,key,'input');teacher=load_image(pairs,key,'target');mask=load_image(pairs,key,'mask')
            examples.append((key,src,teacher,np.asarray(predict(np.concatenate([src,mask[...,None]],2))).clip(0,1)))
        contact_sheet(Path(out)/'contact.jpg',examples)
    return dict(summary=metrics,rows=rows,degree_control='ordinary source-to-FLW100 linear interpolation; no ZXH double alpha',
                scope='full512 frozen teacher agreement; exact dataset-mask-zero protection; not human GT')


def export_masked(checkpoint_path,output):
    """Distinct schema3: explicit 4-input architecture, never masquerades as old RGB3 export."""
    import onnx
    import onnxruntime as ort
    ck=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    contract=ck['contract']
    if (ck.get('contract_sha256')!=contract_sha(contract) or contract.get('architecture')!=ARCHITECTURE
        or ck.get('epoch',0)<1 or ck.get('step',0)<1):raise ValueError('unqualified masked checkpoint')
    assert_sources(contract)
    args=ck['args'];model=MaskedFaceUNet(base=args['base'],residual_scale=args['residual_scale'])
    model.load_state_dict(ck['model'],strict=True);model.eval()
    if any(not torch.isfinite(v).all() for v in model.state_dict().values()):raise ValueError('nonfinite model')
    output=Path(output)
    if output.exists():raise ValueError('masked export destination exists')
    tmp=output.with_suffix('.pending.onnx')
    try:
        with torch.inference_mode():
            torch.onnx.export(model,torch.zeros(1,4,256,256),str(tmp),dynamo=False,opset_version=18,
                input_names=['rgb_mask'],output_names=['rgb'],dynamic_axes={
                    'rgb_mask':{0:'batch',2:'height',3:'width'},'rgb':{0:'batch',2:'height',3:'width'}})
        onnx.checker.check_model(str(tmp))
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        session=ort.InferenceSession(str(tmp),options,providers=['CPUExecutionProvider'])
        rng=np.random.default_rng(44);probes=[]
        for h,w in ((256,256),(320,384)):
            for mask_value in (0.0,.25,1.0):
                x=rng.random((1,4,h,w),dtype=np.float32);x[:,3]=mask_value
                with torch.inference_mode():expected=model(torch.from_numpy(x)).numpy()
                actual=session.run(['rgb'],{'rgb_mask':x})[0]
                if actual.shape!=(1,3,h,w) or not np.isfinite(actual).all():raise ValueError('masked ONNX shape/finite failure')
                diff=float(np.abs(expected-actual).max())
                if diff>1e-4:raise ValueError('masked ONNX fidelity exceeds1e-4')
                if mask_value==0 and not np.array_equal(actual,x[:,:3]):raise ValueError('ONNX background not exact')
                probes.append(dict(input_shape=list(x.shape),mask=mask_value,max_abs=diff))
        assert_sources(contract)
        tmp.replace(output)
        report=dict(schema_version=3,feature='flw',architecture=ARCHITECTURE,status='passed',
            onnx=str(output.resolve()),onnx_sha256=file_sha(output),checkpoint=str(Path(checkpoint_path).resolve()),
            checkpoint_sha256=file_sha(Path(checkpoint_path)),contract=contract,contract_sha256=contract_sha(contract),
            tensor_contract={'input':'float32 NCHW RGB[0,1]+facemask[0,1], 4 channels','output':'3-channel RGB raw endpoint',
                'spatial_multiple':16,'zero_mask':'torch.where exact RGB copy','soft_mask':'condition only, no second multiply',
                'encoder':'mask-zero RGB cleared before convolution; original RGB output bypass'},
            numerical_validation={'provider':'CPUExecutionProvider','max_abs_tolerance':1e-4,'probes':probes})
        output.with_suffix('.onnx.export.json').write_text(json.dumps(report,indent=2))
        return report
    finally:
        if tmp.exists():tmp.unlink()


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pairs',type=Path,required=True);ap.add_argument('--source-checkpoint',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--epochs',type=int,default=40)
    ap.add_argument('--batch',type=int,default=16);ap.add_argument('--crop',type=int,default=256)
    ap.add_argument('--workers',type=int,default=4);ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--device',default='cuda');ap.add_argument('--expected-gpu',default='RTX 5090')
    ap.add_argument('--w-ssim',type=float,default=.02);
    ap.add_argument('--effect-weight',type=float,default=16);ap.add_argument('--effect-crop-prob',type=float,default=.8)
    ap.add_argument('--eval-every',type=int,default=2);ap.add_argument('--val-count',type=int,default=500,help='diagnostic only: original frozen source val IDs are retained')
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--amp',action=argparse.BooleanOptionalAction,default=False)
    ap.add_argument('--no-export',action='store_true');ap.add_argument('--no-evaluate',action='store_true')
    a=ap.parse_args(argv)
    if (a.crop<16 or a.batch<1 or a.epochs<1 or a.workers<0 or not math.isfinite(a.lr) or a.lr<=0
        or a.eval_every<1 or not math.isfinite(a.effect_weight) or a.effect_weight<0
        or not math.isfinite(a.effect_crop_prob) or not 0<=a.effect_crop_prob<=1):
        ap.error('invalid training budget/geometry')
    torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    device,record=select_device(a.device,a.expected_gpu)
    old,contract=prepare_source(a.source_checkpoint,a.pairs,a.out,a.crop)
    a.base=old['args']['base'];a.residual_scale=old['args']['residual_scale']
    a.out.mkdir(parents=True,exist_ok=True);(a.out/'ckpt').mkdir()
    (a.out/'masked-contract.json').write_text(json.dumps(contract,indent=2))
    model=MaskedFaceUNet(a.base,a.residual_scale).to(device);model.init_rgb_weights(old['model'])
    train=PairDataset(a.pairs,'flw',contract['train'],a.crop,train=True,effect_crop_prob=a.effect_crop_prob)
    loader=DataLoader(train,batch_size=a.batch,shuffle=True,num_workers=a.workers,pin_memory=device.type=='cuda')
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    enabled=a.amp and device.type=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=enabled)
    step=0;best=None
    print(f'{ARCHITECTURE} train={len(train)} fullval={len(contract["val"])} device={record} FP32={not enabled}',flush=True)
    def save(path,epoch,metrics):
        torch.save(dict(model=model.state_dict(),opt=optimizer.state_dict(),epoch=epoch,step=step,args=vars(a),
            contract=contract,contract_sha256=contract_sha(contract),device=record,metrics=metrics,
            selection_metric='full512_effect_mae'),path)
    for epoch in range(a.epochs):
        assert_sources(contract);model.train();losses=[]
        for x,y,mask in loader:
            x,y,mask=x.to(device),y.to(device),mask.to(device)
            with torch.autocast(device_type=device.type,enabled=enabled):
                pred=model(torch.cat([x,mask],1));loss=weighted_retouch_l1(pred,y,x,mask,a.effect_weight)+a.w_ssim*ssim_loss(pred,y)
            optimizer.zero_grad(set_to_none=True);scaler.scale(loss).backward();scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1);scaler.step(optimizer);scaler.update()
            step+=1;losses.append(float(loss.detach()))
        model.eval()
        def predict(inp):
            with torch.inference_mode():return model(_tensor(inp).to(device)).float().cpu().numpy()[0].transpose(1,2,0)
        if (epoch+1)%a.eval_every and epoch+1!=a.epochs:
            save(a.out/'ckpt/last.pt',epoch+1,{})
            continue
        metrics=evaluate_predictor(predict,contract)
        print(f'epoch {epoch+1}/{a.epochs} loss={np.mean(losses):.6f} full512={metrics["summary"]}',flush=True)
        score=metrics['summary']['effect_mae']
        if score is None:raise ValueError('FLW effect selection requires changed validation pixels')
        if best is None or score<best:
            best=score;save(a.out/'ckpt/best.pt',epoch+1,metrics)
        save(a.out/'ckpt/last.pt',epoch+1,metrics)
        (a.out/'validation.json').write_text(json.dumps(metrics,indent=2))
    if not a.no_export:export_masked(a.out/'ckpt/best.pt',a.out/'masked-flw.onnx')
    if not a.no_evaluate:
        ck=torch.load(a.out/'ckpt/best.pt',map_location=device,weights_only=False);model.load_state_dict(ck['model']);model.eval()
        metrics=evaluate_predictor(predict,contract,a.out)
        (a.out/'evaluation.json').write_text(json.dumps(metrics,indent=2))
    return 0


if __name__=='__main__':sys.exit(main())
