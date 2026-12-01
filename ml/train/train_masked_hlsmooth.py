#!/usr/bin/env python3
"""Train a distinct RGB+mask body HLSmooth student from verified original-kernel pairs.

CUDA_VISIBLE_DEVICES=1 python train/train_masked_hlsmooth.py --pairs <hlsmooth229> \
 --source-checkpoint runs-v10-body-neutral100-rgb-mask4-3080/ckpt/best.pt \
 --out <newrun> --expected-gpu 'RTX 3080' --epochs 40 --batch 4 --crop 512 \
 --workers 4 --lr 1e-4 --effect-weight 16 --w-ssim .02

No degree input. New task resets the optimizer and preserves the source split IDs.
Sampling/intermediate precision and body mask are explicit engineering adaptations;
this module never calls the kernel reference to fabricate missing targets.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT))
from masked_body_unet import MaskedBodyUNet
from train_unet import PairDataset,list_pairs,file_sha,contract_sha,teacher_identity,select_device,ssim_loss,weighted_retouch_l1
from evaluate_blemish import image_metrics,summarize,contact_sheet,select_examples
from turing_sdk.body_hlsmooth import BODY_HLSMOOTH_CONTRACT

FEATURE='body_hlsmooth'
ARCHITECTURE='MaskedHLSmoothUNet-RGBMask4-RGB3-v1'
PARENT_ARCHITECTURE='MaskedBodyUNet-RGBMask4-RGB3-v1'
PARENT_FEATURE='body_neutral_gray'
DEGREE_CONTROL='ordinary source+(endpoint100-source)*degree/100; no ZXH double alpha; no second mask'


class MaskedHLSmoothUNet(MaskedBodyUNet):
    """Zero excluded RGB before all convolution; original RGB is exact output bypass.

    Positive soft mask values condition the network without scaling RGB/residual.
    Existing RGB+mask4 weights can load exactly, but isolated encoder behavior is new.
    """
    def forward(self,x):
        rgb,mask=x[:,:3],x[:,3:4]
        isolated=torch.cat([torch.where(mask>0,rgb,torch.zeros_like(rgb)),mask],1)
        prediction=super().forward(isolated)
        return torch.where(mask>0,prediction,rgb)


def endpoint_at_degree(source,endpoint,degree):
    if isinstance(degree,(bool,np.bool_)) or not np.isscalar(degree):
        raise ValueError('degree must be finite in[0,100]')
    try:degree=float(degree)
    except (TypeError,ValueError):raise ValueError('degree must be finite in[0,100]') from None
    if not math.isfinite(degree) or not 0<=degree<=100:raise ValueError('degree must be finite in[0,100]')
    if degree==0:return source.copy()
    if degree==100:return endpoint.copy()
    return source+(endpoint-source)*(degree/100.)


def _reference(value,label):
    if not isinstance(value,dict) or set(value)!={'path','sha256'}:
        raise ValueError(label+' must contain exact path/SHA identity')
    path=Path(value['path']).resolve()
    if not path.is_file() or file_sha(path)!=value['sha256']:raise ValueError(label+' hash mismatch')
    return path


def _split(contract):
    train,val=contract.get('train'),contract.get('val')
    if not isinstance(train,list) or not isinstance(val,list) or not train or not val:
        raise ValueError('source must have nonempty frozen train/val')
    if any(not isinstance(k,str) or not k for k in train+val):raise ValueError('invalid split ID')
    if len(set(train))!=len(train) or len(set(val))!=len(val) or set(train)&set(val):
        raise ValueError('source train/val overlap or duplicate IDs')
    return train,val


def validate_teacher(pairs):
    pairs=Path(pairs).resolve();manifest=json.loads((pairs/'manifest.json').read_text())
    entry=manifest.get('teachers',{}).get(FEATURE,{})
    payload=entry.get('contract',{})
    if (manifest.get('schema')!=2 or payload.get('schema')!=2 or payload.get('preset')!=FEATURE or
        contract_sha(payload)!=entry.get('signature')):
        raise ValueError('HLSmooth teacher signature/schema mismatch')
    if payload.get('models')!={}:
        raise ValueError('HLSmooth numerical-kernel teacher models must be empty, not neural body145')
    if payload.get('size')!=512 or payload.get('params')!={'degree':100,'body_hlsmooth':100,'high_ui':30,'low_ui':40}:
        raise ValueError('HLSmooth requires fixed512 degree100 high30 low40 teacher')
    if payload.get('kernel_contract')!=BODY_HLSMOOTH_CONTRACT:
        raise ValueError('missing/different recovered kernel contract')
    hashes=payload.get('source_sha256',{})
    if set(hashes)!={'body_hlsmooth','runtime'}:
        raise ValueError('HLSmooth source hashes incomplete')
    for name,expected in hashes.items():
        if file_sha(ROOT/'turing_sdk'/(name+'.py'))!=expected:
            raise ValueError('teacher source changed: '+name)
    generator=ROOT/'tools/gen_body_hlsmooth_pairs.py'
    if not isinstance(payload.get('generator_sha256'),str) or file_sha(generator)!=payload['generator_sha256']:
        raise ValueError('HLSmooth generator source changed')
    if not isinstance(payload.get('qualification'),str) or not payload['qualification'].strip():
        raise ValueError('teacher adaptation/qualification missing')
    parent=_reference(payload.get('parent_body_pairs_manifest'),'parent body manifest')
    return entry,payload,parent


def _source_checkpoint(checkpoint):
    old=checkpoint.get('contract',{})
    if checkpoint.get('contract_sha256')!=contract_sha(old):raise ValueError('source checkpoint contract SHA mismatch')
    if (old.get('schema_version')!=1 or old.get('architecture')!=PARENT_ARCHITECTURE or
        old.get('preset')!=PARENT_FEATURE or old.get('input_channels')!=4 or old.get('output_channels')!=3 or
        old.get('degree_endpoint')!=100 or old.get('crop')!=512 or checkpoint.get('epoch',0)<1 or checkpoint.get('step',0)<1):
        raise ValueError('source must be completed masked4 body-neutral degree100 checkpoint')
    _split(old)
    args=checkpoint.get('args',{})
    if not isinstance(args.get('base'),int) or not isinstance(args.get('residual_scale'),(float,int)):
        raise ValueError('source architecture args missing')
    weight=checkpoint.get('model',{}).get('e1.0.weight')
    if not isinstance(weight,torch.Tensor) or weight.ndim!=4 or weight.shape[1]!=4:
        raise ValueError('warm start requires existing four-channel first convolution')
    if any(not isinstance(v,torch.Tensor) or not torch.isfinite(v).all() for v in checkpoint['model'].values()):
        raise ValueError('nonfinite source model weights')
    return old


def prepare_source(checkpoint_path,pairs,out,crop):
    checkpoint_path,pairs,out=Path(checkpoint_path).resolve(),Path(pairs).resolve(),Path(out).resolve()
    if crop!=512:raise ValueError('HLSmooth training/validation must retain full512 kernel scale')
    if out.exists() and any(out.iterdir()):raise ValueError('new empty output directory required')
    if out==checkpoint_path.parent.parent:raise ValueError('cannot overwrite source run')
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    old=_source_checkpoint(checkpoint);train,val=_split(old);ids=train+val
    entry,payload,parent_path=validate_teacher(pairs)
    if parent_path!=(Path(old['pairs']).resolve()/'manifest.json'):
        raise ValueError('parent body pair path differs from source checkpoint')
    if teacher_identity(parent_path)!=old['teacher']:
        raise ValueError('parent body manifest must match warm-start teacher path/SHA exactly')
    parent_manifest=json.loads(parent_path.read_text());parent_entry=parent_manifest.get('teachers',{}).get(PARENT_FEATURE,{})
    if parent_entry.get('signature')!=old.get('teacher_signature'):
        raise ValueError('parent teacher signature differs from warm start')
    groups={};parent_groups={}
    verified=set(list_pairs(pairs,FEATURE,source_groups=groups))
    parent_verified=set(list_pairs(parent_path.parent,PARENT_FEATURE,source_groups=parent_groups))
    if verified!=set(ids) or not set(ids).issubset(parent_verified):
        raise ValueError('all and only frozen source IDs must have complete HLSmooth/parent pairs')
    commits={};parent_commits={}
    import cv2
    for key in ids:
        cp=pairs/'commits'/f'{key}.json';record=json.loads(cp.read_text())
        pp=_reference(record.get('parent_commit'),'parent commit')
        if pp!=(parent_path.parent/'commits'/f'{key}.json').resolve():
            raise ValueError('parent commit ID/path mismatch')
        parent=json.loads(pp.read_text());source_sha=parent.get('source_sha256')
        if (record.get('source')!=parent.get('source') or record.get('source_sha256')!=source_sha or
            groups[key]!='source-sha256--'+source_sha):
            raise ValueError('HLSmooth raw-source hash/path/canonical group differs from parent')
        if old.get('source_groups',{}).get(key)!=parent_groups[key]:
            raise ValueError('warm-start source group differs from original parent')
        # New canonical groups intentionally differ from legacy stem groups; both are
        # tied to the same raw source SHA above, never compared by a filename guess.
        for kind in ['input','mask']:
            child_rel=f'masks/{key}.png' if kind=='mask' else f'{FEATURE}/input/{key}.png'
            parent_rel=f'masks/{key}.png' if kind=='mask' else f'{PARENT_FEATURE}/input/{key}.png'
            if record['artifacts'][child_rel]!=parent['artifacts'][parent_rel]:
                raise ValueError('HLSmooth input/mask must equal immutable parent artifact')
        source=load_image(pairs,key,'input');target=load_image(pairs,key,'target');mask=load_image(pairs,key,'mask')
        if not np.array_equal(source[mask==0],target[mask==0]):raise ValueError('teacher changed mask-zero source')
        commits[key]=file_sha(cp);parent_commits[key]={'path':str(pp),'sha256':file_sha(pp)}
    if {groups[k] for k in train}&{groups[k] for k in val}:raise ValueError('canonical source group train/val leakage')
    contract=dict(schema_version=1,architecture=ARCHITECTURE,input_channels=4,output_channels=3,
        preset=FEATURE,degree_endpoint=100,degree_control=DEGREE_CONTROL,pairs=str(pairs),crop=512,
        train=train,val=val,teacher=teacher_identity(pairs/'manifest.json'),teacher_signature=entry['signature'],
        parent_body_pairs_manifest=payload['parent_body_pairs_manifest'],parent_commit_sha256=parent_commits,
        source_groups={k:groups[k] for k in sorted(ids)},commit_sha256=commits,
        source_checkpoint=str(checkpoint_path),source_checkpoint_sha256=file_sha(checkpoint_path),
        source_contract_sha256=checkpoint['contract_sha256'],kernel_contract=payload['kernel_contract'],
        warm_start='all four-input weights copied exactly; new optimizer; new encoder excludes mask-zero RGB',
        mask_semantics='fourth input condition; zero-mask encoder RGB cleared; exact original-RGB output bypass; no extra soft mask multiplication',
        qualification='original-kernel float32/sampler/bodymask engineering distillation; no original GUI certification')
    contract['source_groups_sha256']=contract_sha(contract['source_groups'])
    return checkpoint,contract


def load_image(pairs,key,kind,size=512):
    import cv2
    rel=f'masks/{key}.png' if kind=='mask' else f'{FEATURE}/{kind}/{key}.png'
    image=cv2.imread(str(Path(pairs)/rel),cv2.IMREAD_GRAYSCALE if kind=='mask' else cv2.IMREAD_COLOR)
    expected=(size,size) if kind=='mask' else (size,size,3)
    if image is None or image.shape!=expected:raise ValueError('invalid full512 image/mask '+rel)
    if kind!='mask':image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    return image.astype(np.float32)/255


def assert_sources(contract,full_artifacts=False):
    pairs=Path(contract['pairs'])
    if teacher_identity(pairs/'manifest.json')!=contract['teacher']:raise ValueError('HLSmooth teacher changed during run')
    _,payload,parent=validate_teacher(pairs)
    if payload['parent_body_pairs_manifest']!=contract['parent_body_pairs_manifest']:
        raise ValueError('parent manifest reference changed')
    if file_sha(Path(contract['source_checkpoint']))!=contract['source_checkpoint_sha256']:
        raise ValueError('source checkpoint changed during run')
    for ref in contract['parent_commit_sha256'].values():_reference(ref,'parent commit')
    for key,expected in contract['commit_sha256'].items():
        if file_sha(pairs/'commits'/f'{key}.json')!=expected:raise ValueError('committed metadata changed')
    if full_artifacts:
        if set(list_pairs(pairs,FEATURE))!=set(contract['train']+contract['val']):raise ValueError('HLSmooth artifacts changed')
        parent_ids=set(list_pairs(parent.parent,PARENT_FEATURE))
        if not set(contract['train']+contract['val']).issubset(parent_ids):raise ValueError('parent artifacts changed')


def _tensor(image):return torch.from_numpy(np.ascontiguousarray(image.transpose(2,0,1)[None])).float()


@torch.no_grad()
def evaluate_predictor(predict,contract,out=None):
    pairs=Path(contract['pairs']);rows=[]
    for key in contract['val']:
        source=load_image(pairs,key,'input');target=load_image(pairs,key,'target');mask=load_image(pairs,key,'mask')
        pred=np.asarray(predict(np.concatenate([source,mask[...,None]],2)))
        if pred.shape!=source.shape or not np.isfinite(pred).all():raise ValueError('invalid HLSmooth student output')
        if not np.array_equal(pred[mask==0],source[mask==0]):raise ValueError('mask-zero output not exact RGB')
        pred=pred.clip(0,1)
        row=dict(id=key,zero_mask_pixels=int((mask==0).sum()),zero_mask_max_abs=0.,**image_metrics(source,target,pred,mask))
        row['degrees']={}
        for degree in (0,25,50,75,100):
            mixed=endpoint_at_degree(source,pred,degree);expected=endpoint_at_degree(source,target,degree)
            if degree==0 and not np.array_equal(mixed,source):raise ValueError('degree0 identity failed')
            row['degrees'][str(degree)]={'teacher_mae':float(np.abs(mixed-expected).mean())}
        rows.append(row)
    metrics=summarize(rows);metrics['zero_mask_max_abs']=0.;metrics['zero_mask_pixels']=sum(r['zero_mask_pixels'] for r in rows)
    if out is not None:
        dest=Path(out);dest.mkdir(parents=True,exist_ok=True);examples=[]
        for key in select_examples(rows)[:8]:
            source=load_image(pairs,key,'input');target=load_image(pairs,key,'target');mask=load_image(pairs,key,'mask')
            pred=np.asarray(predict(np.concatenate([source,mask[...,None]],2))).clip(0,1)
            examples.append((key,source,target,pred))
        contact_sheet(dest/'contact.jpg',examples)
    return dict(schema_version=3,feature=FEATURE,architecture=ARCHITECTURE,summary=metrics,rows=rows,
                degree_control=DEGREE_CONTROL,scope='full512 frozen source groups, engineering kernel teacher agreement; not human GT/GUI parity')


def export_masked(checkpoint_path,output):
    """Schema3 identity is distinct from both RGB3 and body-neutral RGB+mask4."""
    import onnx
    import onnxruntime as ort
    checkpoint_path=Path(checkpoint_path);ck=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    contract=ck.get('contract',{})
    if (ck.get('contract_sha256')!=contract_sha(contract) or contract.get('architecture')!=ARCHITECTURE or
        contract.get('preset')!=FEATURE or contract.get('degree_control')!=DEGREE_CONTROL or
        contract.get('kernel_contract')!=BODY_HLSMOOTH_CONTRACT or ck.get('epoch',0)<1 or ck.get('step',0)<1):
        raise ValueError('unqualified HLSmooth masked checkpoint')
    if ck.get('selection_metric')!='full512_effect_mae':raise ValueError('wrong HLSmooth checkpoint selector')
    assert_sources(contract,full_artifacts=True)
    args=ck['args'];model=MaskedHLSmoothUNet(args['base'],args['residual_scale'])
    model.load_state_dict(ck['model'],strict=True);model.eval()
    if any(not torch.isfinite(v).all() for v in model.state_dict().values()):raise ValueError('nonfinite export weights')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);tmp=output.with_suffix('.pending.onnx')
    if output.exists() or tmp.exists():raise ValueError('new export destination required')
    try:
        with torch.inference_mode():
            torch.onnx.export(model,torch.zeros(1,4,256,256),str(tmp),dynamo=False,opset_version=18,
                input_names=['rgb_mask'],output_names=['rgb'],dynamic_axes={'rgb_mask':{0:'batch',2:'height',3:'width'},'rgb':{0:'batch',2:'height',3:'width'}})
        onnx.checker.check_model(str(tmp))
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        session=ort.InferenceSession(str(tmp),options,providers=['CPUExecutionProvider'])
        rng=np.random.default_rng(554);probes=[]
        for h,w in ((256,256),(320,384)):
            for value in (0.,.25,1.):
                x=rng.random((1,4,h,w),dtype=np.float32);x[:,3]=value
                with torch.inference_mode():expected=model(torch.from_numpy(x)).numpy()
                actual=session.run(['rgb'],{'rgb_mask':x})[0]
                if actual.shape!=(1,3,h,w) or not np.isfinite(actual).all():raise ValueError('ONNX finite/shape failure')
                difference=float(np.abs(expected-actual).max())
                if difference>1e-4:raise ValueError('ONNX numerical fidelity exceeds1e-4')
                exact=bool(np.array_equal(actual,x[:,:3])) if value==0 else None
                if value==0 and not exact:raise ValueError('ONNX zero-mask output differs from RGB')
                probes.append(dict(input_shape=list(x.shape),mask=value,max_abs=difference,zero_exact=exact))
        assert_sources(contract,full_artifacts=True)
        if tmp.resolve().parent!=output.resolve().parent:raise ValueError('unexpected export target directory')
        tmp.replace(output)
        report=dict(schema_version=3,feature=FEATURE,architecture=ARCHITECTURE,status='passed',
            onnx=str(output.resolve()),onnx_sha256=file_sha(output),onnx_bytes=output.stat().st_size,
            checkpoint=str(checkpoint_path.resolve()),checkpoint_sha256=file_sha(checkpoint_path),
            contract=contract,contract_sha256=contract_sha(contract),epoch=ck['epoch'],step=ck['step'],
            selection_metric=ck['selection_metric'],degree_control=DEGREE_CONTROL,
            tensor_contract={'input':'float32 NCHW RGB[0,1]+bodymask[0,1],4channels','output':'RGB raw100 endpoint,3channels',
                             'spatial_multiple':16,'encoder':'zero mask-zero RGB before first convolution',
                             'zero_mask':'where exact original RGB bypass','soft_mask':'condition only; no second residual scale'},
            numerical_validation={'provider':'CPUExecutionProvider','max_abs_tolerance':1e-4,'probes':probes})
        output.with_suffix('.onnx.export.json').write_text(json.dumps(report,indent=2));return report
    finally:
        if tmp.exists():
            assert tmp.resolve().parent==output.resolve().parent and tmp.name==output.stem+'.pending.onnx'
            tmp.unlink()


def _nonnegative(value):
    value=float(value)
    if not math.isfinite(value) or value<0:raise argparse.ArgumentTypeError('finite nonnegative value required')
    return value


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs',type=Path,required=True);parser.add_argument('--source-checkpoint',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--batch',type=int,default=4);parser.add_argument('--crop',type=int,default=512)
    parser.add_argument('--workers',type=int,default=4);parser.add_argument('--lr',type=float,default=1e-4)
    parser.add_argument('--effect-weight',type=_nonnegative,default=16.);parser.add_argument('--w-ssim',type=_nonnegative,default=.02)
    parser.add_argument('--device',default='cuda');parser.add_argument('--expected-gpu',default='RTX 3080')
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--amp',action=argparse.BooleanOptionalAction,default=False)
    parser.add_argument('--no-export',action='store_true');parser.add_argument('--no-evaluate',action='store_true')
    a=parser.parse_args(argv)
    if a.crop!=512 or min(a.batch,a.epochs)<1 or a.workers<0 or not math.isfinite(a.lr) or a.lr<=0:
        parser.error('fixed512 crop and positive finite training budget required')
    torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    device,record=select_device(a.device,a.expected_gpu)
    old,contract=prepare_source(a.source_checkpoint,a.pairs,a.out,a.crop)
    a.base=old['args']['base'];a.residual_scale=old['args']['residual_scale']
    a.out.mkdir(parents=True,exist_ok=True);(a.out/'ckpt').mkdir()
    (a.out/'masked-hlsmooth-contract.json').write_text(json.dumps(contract,indent=2))
    model=MaskedHLSmoothUNet(a.base,a.residual_scale).to(device);model.load_state_dict(old['model'],strict=True)
    train=PairDataset(a.pairs,FEATURE,contract['train'],512,train=True)
    loader=DataLoader(train,batch_size=a.batch,shuffle=True,num_workers=a.workers,pin_memory=device.type=='cuda')
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    amp=a.amp and device.type=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=amp)
    step=0;best=None;best_epoch=None
    print(f'{ARCHITECTURE}: copied4channel warm weights, NEW optimizer, encoder background isolated',flush=True)
    print(f'train={len(train)} fullval={len(contract["val"])} device={record} FP32={not amp} degree=external ordinary lerp',flush=True)
    def predict(inp):
        with torch.inference_mode():return model(_tensor(inp).to(device)).float().cpu().numpy()[0].transpose(1,2,0)
    def save(path,epoch,metrics):
        torch.save(dict(model=model.state_dict(),opt=optimizer.state_dict(),epoch=epoch,step=step,args=vars(a),
            contract=contract,contract_sha256=contract_sha(contract),device=record,metrics=metrics,
            selection_metric='full512_effect_mae',best_score=best),path)
    for epoch in range(a.epochs):
        assert_sources(contract);model.train();losses=[]
        for x,y,mask in loader:
            x,y,mask=x.to(device),y.to(device),mask.to(device)
            with torch.autocast(device_type=device.type,enabled=amp):
                pred=model(torch.cat([x,mask],1))
                loss=weighted_retouch_l1(pred,y,x,mask,a.effect_weight)+a.w_ssim*ssim_loss(pred,y)
            optimizer.zero_grad(set_to_none=True);scaler.scale(loss).backward();scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1);scaler.step(optimizer);scaler.update()
            step+=1;losses.append(float(loss.detach()))
        model.eval();metrics=evaluate_predictor(predict,contract);score=metrics['summary']['effect_mae']
        if score is None or not math.isfinite(score):raise ValueError('no finite changed-region validation pixels; cannot select model')
        if metrics['summary']['zero_mask_max_abs']!=0:raise ValueError('zero-mask validation failed')
        print(f'epoch {epoch+1}/{a.epochs} loss={np.mean(losses):.6f} full512={metrics["summary"]}',flush=True)
        if best is None or score<best:
            best=float(score);best_epoch=epoch+1;save(a.out/'ckpt/best.pt',epoch+1,metrics)
        save(a.out/'ckpt/last.pt',epoch+1,metrics)
        (a.out/'validation.json').write_text(json.dumps(metrics,indent=2))
    assert_sources(contract,full_artifacts=True)
    if not a.no_export:export_masked(a.out/'ckpt/best.pt',a.out/'masked-hlsmooth.onnx')
    if not a.no_evaluate:
        ck=torch.load(a.out/'ckpt/best.pt',map_location=device,weights_only=False);model.load_state_dict(ck['model']);model.eval()
        metrics=evaluate_predictor(predict,contract,a.out);(a.out/'evaluation.json').write_text(json.dumps(metrics,indent=2))
    (a.out/'train_summary.json').write_text(json.dumps(dict(feature=FEATURE,architecture=ARCHITECTURE,args=vars(a),
        train_n=len(contract['train']),val_n=len(contract['val']),selection_metric='full512_effect_mae',best_score=best,best_epoch=best_epoch,
        contract_sha256=contract_sha(contract),degree_control=DEGREE_CONTROL,device=record),indent=2,default=str))
    print('Body HLSmooth independent task trained/exported/evaluated; qualification remains engineering research.',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
