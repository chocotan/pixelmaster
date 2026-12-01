#!/usr/bin/env python3
"""Independent RGB+bodymask student training/export/full frozen-val evaluation.

CUDA_VISIBLE_DEVICES=1 python train/train_masked_body.py --pairs <body229> \
 --source-checkpoint <oldbody/ckpt/best.pt> --out <newrun> --expected-gpu 'RTX 3080' \
 --epochs 40 --batch 8 --crop 512 --workers 4 --lr 1e-4

FP32 default. This is engineering masked-body research with ~229 source photos,
not production coverage. RGB is never blacked out or made transparent. Old teacher,
source PNGs, split IDs, and active three-channel training runs are never mutated.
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
from masked_body_unet import MaskedBodyUNet,endpoint_at_degree
from train_unet import PairDataset,list_pairs,file_sha,contract_sha,teacher_identity,select_device,ssim_loss,weighted_retouch_l1
from export_unet import validate_checkpoint
from evaluate_blemish import image_metrics,summarize,contact_sheet,select_examples

ARCHITECTURE='MaskedBodyUNet-RGBMask4-RGB3-v1'


def prepare_source(checkpoint_path,pairs,out,crop):
    checkpoint_path,pairs,out=Path(checkpoint_path).resolve(),Path(pairs).resolve(),Path(out).resolve()
    source_hash=file_sha(checkpoint_path)
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    identity=validate_checkpoint(checkpoint)
    if identity['preset']!='body_neutral_gray':raise ValueError('only body_neutral_gray source checkpoints accepted')
    old=checkpoint['contract']
    if Path(old['pairs']).resolve()!=pairs:raise ValueError('source pair version/path changed')
    if out.exists() and any(out.iterdir()):raise ValueError('new empty output directory required')
    if checkpoint_path.parent.name=='ckpt' and out==checkpoint_path.parent.parent:
        raise ValueError('output must not be source run')
    manifest=json.loads((pairs/'manifest.json').read_text())
    payload=manifest['teachers']['body_neutral_gray']['contract']
    if payload['params'].get('neutral_gray')!=100 or payload['size']!=512:
        raise ValueError('body source requires full-size degree100 targets')
    groups={}
    verified=set(list_pairs(pairs,'body_neutral_gray',source_groups=groups))
    if not set(old['train']+old['val']).issubset(verified):raise ValueError('source split lacks verified pairs')
    train_groups={groups[k] for k in old['train']};val_groups={groups[k] for k in old['val']}
    if train_groups&val_groups:raise ValueError('source group leakage in source split')
    if old.get('source_groups') and any(old['source_groups'].get(k)!=groups[k] for k in old['train']+old['val']):
        raise ValueError('source group mapping changed')
    # Require immutable input provenance including masks, not merely filename presence.
    commits={key:file_sha(pairs/'commits'/f'{key}.json') for key in old['train']+old['val']}
    contract=dict(schema_version=1,architecture=ARCHITECTURE,input_channels=4,output_channels=3,
        preset='body_neutral_gray',degree_endpoint=100,pairs=str(pairs),crop=crop,
        train=old['train'],val=old['val'],teacher=old['teacher'],
        source_groups={key:groups[key] for key in sorted(old['train']+old['val'])},
        commit_sha256=commits,source_checkpoint=str(checkpoint_path),source_checkpoint_sha256=source_hash,
        source_contract_sha256=checkpoint['contract_sha256'],teacher_signature=identity['teacher_signature'],
        mask_semantics='fourth input conditioning plus exact-zero hard gate; no repeated soft-mask multiplication')
    contract['source_groups_sha256']=contract_sha(contract['source_groups'])
    return checkpoint,contract


def load_image(pairs,key,kind,size=512):
    import cv2
    rel=f'masks/{key}.png' if kind=='mask' else f'body_neutral_gray/{kind}/{key}.png'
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
    return dict(summary=metrics,rows=rows,degree_control='cached sat(2*m*d/100)/sat(2*m), same stored PNG m (quantized float approximation)',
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
    args=ck['args'];model=MaskedBodyUNet(base=args['base'],residual_scale=args['residual_scale'])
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
        report=dict(schema_version=3,feature='body_neutral_gray',architecture=ARCHITECTURE,status='passed',
            onnx=str(output.resolve()),onnx_sha256=file_sha(output),checkpoint=str(Path(checkpoint_path).resolve()),
            checkpoint_sha256=file_sha(Path(checkpoint_path)),contract=contract,contract_sha256=contract_sha(contract),
            tensor_contract={'input':'float32 NCHW RGB[0,1]+bodymask[0,1], 4 channels','output':'3-channel RGB raw endpoint',
                'spatial_multiple':16,'zero_mask':'torch.where exact RGB copy','soft_mask':'condition only, no second multiply'},
            numerical_validation={'provider':'CPUExecutionProvider','max_abs_tolerance':1e-4,'probes':probes})
        output.with_suffix('.onnx.export.json').write_text(json.dumps(report,indent=2))
        return report
    finally:
        if tmp.exists():tmp.unlink()


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pairs',type=Path,required=True);ap.add_argument('--source-checkpoint',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--epochs',type=int,default=40)
    ap.add_argument('--batch',type=int,default=8);ap.add_argument('--crop',type=int,default=512)
    ap.add_argument('--workers',type=int,default=4);ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--device',default='cuda');ap.add_argument('--expected-gpu',default='RTX 3080')
    ap.add_argument('--w-ssim',type=float,default=.05);ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--amp',action=argparse.BooleanOptionalAction,default=False)
    ap.add_argument('--no-export',action='store_true');ap.add_argument('--no-evaluate',action='store_true')
    a=ap.parse_args(argv)
    if a.crop<16 or a.batch<1 or a.epochs<1 or a.workers<0 or not math.isfinite(a.lr) or a.lr<=0:
        ap.error('invalid training budget/geometry')
    torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    device,record=select_device(a.device,a.expected_gpu)
    old,contract=prepare_source(a.source_checkpoint,a.pairs,a.out,a.crop)
    a.base=old['args']['base'];a.residual_scale=old['args']['residual_scale']
    a.out.mkdir(parents=True,exist_ok=True);(a.out/'ckpt').mkdir()
    (a.out/'masked-contract.json').write_text(json.dumps(contract,indent=2))
    model=MaskedBodyUNet(a.base,a.residual_scale).to(device);model.init_rgb_weights(old['model'])
    train=PairDataset(a.pairs,'body_neutral_gray',contract['train'],a.crop,train=True)
    loader=DataLoader(train,batch_size=a.batch,shuffle=True,num_workers=a.workers,pin_memory=device.type=='cuda')
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    enabled=a.amp and device.type=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=enabled)
    step=0;best=None
    print(f'{ARCHITECTURE} train={len(train)} fullval={len(contract["val"])} device={record} FP32={not enabled}',flush=True)
    def save(path,epoch,metrics):
        torch.save(dict(model=model.state_dict(),opt=optimizer.state_dict(),epoch=epoch,step=step,args=vars(a),
            contract=contract,contract_sha256=contract_sha(contract),device=record,metrics=metrics,
            selection_metric='full512_psnr'),path)
    for epoch in range(a.epochs):
        assert_sources(contract);model.train();losses=[]
        for x,y,mask in loader:
            x,y,mask=x.to(device),y.to(device),mask.to(device)
            with torch.autocast(device_type=device.type,enabled=enabled):
                pred=model(torch.cat([x,mask],1));loss=weighted_retouch_l1(pred,y,x,mask,0)+a.w_ssim*ssim_loss(pred,y)
            optimizer.zero_grad(set_to_none=True);scaler.scale(loss).backward();scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1);scaler.step(optimizer);scaler.update()
            step+=1;losses.append(float(loss.detach()))
        model.eval()
        def predict(inp):
            with torch.inference_mode():return model(_tensor(inp).to(device)).float().cpu().numpy()[0].transpose(1,2,0)
        metrics=evaluate_predictor(predict,contract)
        print(f'epoch {epoch+1}/{a.epochs} loss={np.mean(losses):.6f} full512={metrics["summary"]}',flush=True)
        if best is None or metrics['summary']['psnr']>best:
            best=metrics['summary']['psnr'];save(a.out/'ckpt/best.pt',epoch+1,metrics)
        save(a.out/'ckpt/last.pt',epoch+1,metrics)
        (a.out/'validation.json').write_text(json.dumps(metrics,indent=2))
    if not a.no_export:export_masked(a.out/'ckpt/best.pt',a.out/'masked-body.onnx')
    if not a.no_evaluate:
        ck=torch.load(a.out/'ckpt/best.pt',map_location=device,weights_only=False);model.load_state_dict(ck['model']);model.eval()
        metrics=evaluate_predictor(predict,contract,a.out)
        (a.out/'evaluation.json').write_text(json.dumps(metrics,indent=2))
    return 0


if __name__=='__main__':sys.exit(main())
