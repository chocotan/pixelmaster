#!/usr/bin/env python3
"""Independent 5ch body-tone student: train, export and full frozen-val evaluation.

No old weights/optimizer are loaded: source-checkpoint supplies only original
mutually exclusive source groups and exact teacher lineage. New schema4 records
all four input/target/mask/conditioning artifact hashes and new architecture.
Research output only, not compatible with the legacy3ch StudentEndpointModel.

CUDA_VISIBLE_DEVICES=1 python train/train_masked_body_tone.py --pairs DATA \
 --source-checkpoint OLD/ckpt/best.pt --out NEW --expected-gpu 'RTX 3080'
"""
import argparse,json,math,os,random,sys,time
from pathlib import Path
import cv2,numpy as np,torch
from torch.utils.data import Dataset,DataLoader
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))
from masked_color_unet import MaskedColorUNet,ARCHITECTURE,validate_input,blend_degree
from train_unet import list_pairs,file_sha,contract_sha,select_device,weighted_retouch_l1,ssim_loss,ssim_per_image,psnr,finite_nonnegative
from export_unet import validate_checkpoint,validate_group_split

SCHEMA=4
PRESET='body_skin_unify'


def atomic_json(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)


def frozen_data(pairs,old_contract):
    """Validate all selected commits, including conditioning absent from old3ch input."""
    pairs=Path(pairs).resolve();manifest=pairs/'manifest.json'
    if (Path(old_contract['pairs']).resolve()!=pairs or old_contract['preset']!=PRESET or
        old_contract['teacher']['sha256']!=file_sha(manifest) or Path(old_contract['teacher']['manifest']).resolve()!=manifest):
        raise ValueError('source split teacher/pairs/preset mismatch')
    validate_group_split(old_contract)
    if 'source_groups' not in old_contract:raise ValueError('original grouped split required')
    groups={};ids=set(list_pairs(pairs,PRESET,source_groups=groups));selected=old_contract['train']+old_contract['val']
    if not set(selected).issubset(ids):raise ValueError('source split references missing committed pair')
    records={}
    root=pairs.resolve()
    for key in selected:
        recordpath=pairs/'commits'/(key+'.json');record=json.loads(recordpath.read_text())
        if groups[key]!=old_contract['source_groups'][key]:raise ValueError('source group changed: '+key)
        expected={}
        for rel in [f'{PRESET}/input/{key}.png',f'{PRESET}/target/{key}.png',f'masks/{key}.png',f'conditioning/{key}.png']:
            p=pairs/rel;signature=record.get('artifacts',{}).get(rel)
            if (root not in p.resolve().parents or p.is_symlink() or not p.is_file() or not signature or file_sha(p)!=signature):
                raise ValueError('artifact missing/changed (including conditioning): '+rel)
            expected[rel]=signature
        records[key]=dict(commit_sha256=file_sha(recordpath),source_group_id=groups[key],
                          source_sha256=record['source_sha256'],artifacts=expected)
    return dict(teacher=old_contract['teacher'],teacher_entry=json.loads(manifest.read_text())['teachers'][PRESET],records=records)


def make_contract(pairs,source_checkpoint,model_config):
    source_checkpoint=Path(source_checkpoint).resolve()
    old=torch.load(source_checkpoint,map_location='cpu',weights_only=False)
    identity=validate_checkpoint(old);oldc=identity['split_contract']
    if oldc.get('crop')!=512:raise ValueError('source split must use complete512 images')
    data=frozen_data(pairs,oldc)
    return dict(schema_version=SCHEMA,preset=PRESET,architecture=model_config,pairs=str(Path(pairs).resolve()),
                teacher=data['teacher'],teacher_entry=data['teacher_entry'],data_records=data['records'],
                train=oldc['train'],val=oldc['val'],source_groups=oldc['source_groups'],
                source_groups_sha256=oldc['source_groups_sha256'],
                lineage=dict(source_checkpoint=str(source_checkpoint),sha256=file_sha(source_checkpoint),
                             source_split_contract_sha256=old['contract_sha256'],purpose='IDs/groups/teacher only; new weights and optimizer'),
                tensor_contract=dict(input='float32 N5HW RGB0..1, SKIN_FULL0..1, editmask0..1',
                                     output='float32 N3HW finished strength100 endpoint, clip rawD then one alpha=clip(3*editmask)',
                                     degree='external source+(endpoint-source)*degree/100, no second mask or LinearLight',
                                     spatial='multiple16, no resize within model; training full512'),
                deadzone='teacher target contains shader deadzone; student training has no hard residual threshold')


def verify_contract(contract):
    if contract.get('schema_version')!=SCHEMA or contract.get('architecture',{}).get('name')!=ARCHITECTURE:
        raise ValueError('wrong masked-color schema/architecture')
    validate_group_split(contract)
    if set(contract['train'])&set(contract['val']) or not contract['train'] or not contract['val']:
        raise ValueError('invalid/overlapping split')
    lineage=contract['lineage'];cp=Path(lineage['source_checkpoint'])
    if not cp.is_file() or file_sha(cp)!=lineage['sha256']:raise ValueError('source checkpoint changed')
    old=torch.load(cp,map_location='cpu',weights_only=False);validate_checkpoint(old)
    if old['contract_sha256']!=lineage['source_split_contract_sha256']:raise ValueError('source split changed')
    data=frozen_data(Path(contract['pairs']),old['contract'])
    if data['records']!=contract['data_records'] or data['teacher']!=contract['teacher'] or data['teacher_entry']!=contract['teacher_entry']:
        raise ValueError('frozen conditioning/core/teacher contract changed')
    if (contract['train']!=old['contract']['train'] or contract['val']!=old['contract']['val'] or
        contract['source_groups']!=old['contract']['source_groups']):raise ValueError('inherited split/group membership changed')


class MaskedDataset(Dataset):
    def __init__(self,pairs,ids,train=False):self.pairs=Path(pairs);self.ids=list(ids);self.train=train
    def __len__(self):return len(self.ids)
    def __getitem__(self,index):
        key=self.ids[index]
        def read_rgb(rel):
            a=cv2.imread(str(self.pairs/rel),cv2.IMREAD_COLOR)
            if a is None:raise ValueError('unreadable '+rel)
            return cv2.cvtColor(a,cv2.COLOR_BGR2RGB)
        def read_mask(rel):
            a=cv2.imread(str(self.pairs/rel),cv2.IMREAD_GRAYSCALE)
            if a is None:raise ValueError('unreadable '+rel)
            return a
        source=read_rgb(f'{PRESET}/input/{key}.png');target=read_rgb(f'{PRESET}/target/{key}.png')
        full=read_mask(f'conditioning/{key}.png');edit=read_mask(f'masks/{key}.png')
        if source.shape!=(512,512,3) or target.shape!=source.shape or full.shape!=(512,512) or edit.shape!=full.shape:
            raise ValueError('requires original complete512 pair and aligned masks')
        inp=np.concatenate([source,full[...,None],edit[...,None]],axis=2)
        if self.train and random.random()<.5:inp=inp[:,::-1];target=target[:,::-1]
        return (torch.from_numpy(np.ascontiguousarray(inp.transpose(2,0,1))).float()/255,
                torch.from_numpy(np.ascontiguousarray(target.transpose(2,0,1))).float()/255,key)


def metric_row(source,target,pred,edit):
    delta=np.abs(pred-target);changed=np.max(np.abs(target-source),axis=2)>1/255;background=edit==0
    return dict(psnr=psnr(pred,target),identity_psnr=psnr(source,target),mae_u8=float(delta.mean()*255),
                effect_pixels=int(changed.sum()),effect_abs_sum=float(delta[changed].sum()),
                identity_effect_abs_sum=float(np.abs(source-target)[changed].sum()),
                background_pixels=int(background.sum()),background_abs_sum=float(np.abs(pred-source)[background].sum()),
                background_max_u8=float(np.abs(pred-source)[background].max()*255) if background.any() else 0,
                teacher_change_sum=float(np.abs(target-source).sum()))


def summarize(rows):
    effect=sum(r['effect_pixels'] for r in rows);background=sum(r['background_pixels'] for r in rows)
    return dict(images=len(rows),psnr=float(np.mean([r['psnr'] for r in rows])),identity_psnr=float(np.mean([r['identity_psnr'] for r in rows])),
                mae_u8=float(np.mean([r['mae_u8'] for r in rows])),effect_pixels=effect,
                effect_mae_u8=sum(r['effect_abs_sum'] for r in rows)*255/(3*effect) if effect else None,
                identity_effect_mae_u8=sum(r['identity_effect_abs_sum'] for r in rows)*255/(3*effect) if effect else None,
                background_mae_u8=sum(r['background_abs_sum'] for r in rows)*255/(3*background) if background else None,
                background_max_u8=max(r['background_max_u8'] for r in rows))


@torch.no_grad()
def evaluate(model,loader,device,save_dir=None):
    model.eval();rows=[];examples=[];ssims=[]
    for inp,target,ids in loader:
        validate_input(inp)
        inp=inp.to(device);target=target.to(device);pred=model(inp)
        if pred.shape!=target.shape or not torch.isfinite(pred).all():raise RuntimeError('invalid model output')
        ssims.extend(ssim_per_image(pred,target).cpu().tolist())
        for i,key in enumerate(ids):
            s=inp[i,:3].cpu().numpy().transpose(1,2,0);t=target[i].cpu().numpy().transpose(1,2,0)
            p=pred[i].cpu().numpy().transpose(1,2,0);m=inp[i,4].cpu().numpy()
            row=metric_row(s,t,p,m);row['id']=key;rows.append(row)
            if save_dir is not None:examples.append((row['teacher_change_sum'],key,s,t,p))
    result=summarize(rows);result['ssim']=float(np.mean(ssims))
    if save_dir is not None:
        save_dir=Path(save_dir);save_dir.mkdir(parents=True,exist_ok=True)
        degree0=True
        for _,_,s,_,p in examples:
            st=torch.from_numpy(s);ep=torch.from_numpy(p)
            degree0=degree0 and torch.equal(blend_degree(st,ep,0),st)
        atomic_json(save_dir/'evaluation.json',dict(schema_version=SCHEMA,scope='full512 fixed40group validation; engineering teacher, not human GT',
                                                   metrics=result,rows=rows,degree0_exact_identity=degree0,
                                                   degree='source->finished endpoint outside graph, no second mask/LL'))
        from PIL import Image,ImageDraw,ImageFont
        font=ImageFont.truetype('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',18)
        selected=sorted(examples,key=lambda x:x[0],reverse=True)[:8]
        sheet=Image.new('RGB',(1536,292*len(selected)),(20,24,30))
        for j,(_,key,s,t,p) in enumerate(selected):
            for k,(a,label) in enumerate([(s,'source'),(t,'teacher100'),(p,'masked5ch student100'),(np.clip(.5+(p-t)*8,0,1),'signed error x8')]):
                im=Image.fromarray(np.rint(a*255).astype(np.uint8)).resize((384,256),Image.Resampling.LANCZOS)
                sheet.paste(im,(k*384,j*292+36));ImageDraw.Draw(sheet).text((k*384+8,j*292+5),label,font=font,fill=(245,247,250))
        sheet.save(save_dir/'contact.jpg',quality=94)
    return result


def model_from_config(c):
    return MaskedColorUNet(base=c['base'],local_scale=c['local_scale'],gain_scale=c['gain_scale'],bias_scale=c['bias_scale'])


def onnx_checks(model,path):
    import onnxruntime as ort
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.log_severity_level=3
    session=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
    rows=[];rng=np.random.default_rng(44)
    for height,width in [(256,256),(320,384)]:
        for masklevel in [0.,.25,1.]:
            inp=rng.random((1,5,height,width),dtype=np.float32);inp[:,3:]=masklevel
            with torch.no_grad():expected=model(torch.from_numpy(inp)).numpy()
            actual=session.run(['endpoint'],{'rgb_full_edit':inp})[0]
            if actual.shape!=(1,3,height,width) or not np.isfinite(actual).all():raise ValueError('ONNX shape/finiteness failure')
            err=float(np.max(np.abs(actual-expected)))
            if err>1e-4:raise ValueError('ONNX fidelity exceeds1e-4')
            zero_exact=bool(np.array_equal(actual,inp[:,:3])) if masklevel==0 else None
            if masklevel==0 and not zero_exact:raise ValueError('ONNX background-zero is not exact identity')
            rows.append(dict(input_shape=list(inp.shape),mask_level=masklevel,max_abs=err,edit0_exact_identity=zero_exact))
    return rows


def export_model(checkpoint_path,contract,out):
    verify_contract(contract)
    ck=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    if ck.get('schema_version')!=SCHEMA or ck['contract_sha256']!=contract_sha(contract):raise ValueError('masked checkpoint contract mismatch')
    if ck['architecture']['name']!=ARCHITECTURE or ck.get('epoch',0)<1:raise ValueError('untrained/wrong masked architecture')
    net=model_from_config(ck['architecture']).cpu().float().eval();net.load_state_dict(ck['model'],strict=True)
    if any(not torch.isfinite(t).all() for t in net.state_dict().values()):raise ValueError('nonfinite checkpoint weights')
    path=out/'model.onnx';tmp=out/'model.onnx.tmp'
    sample=torch.rand(1,5,256,256)
    torch.onnx.export(net,sample,str(tmp),input_names=['rgb_full_edit'],output_names=['endpoint'],opset_version=18,
                      dynamic_axes={'rgb_full_edit':{0:'batch',2:'height',3:'width'},'endpoint':{0:'batch',2:'height',3:'width'}},dynamo=False)
    import onnx
    onnx.checker.check_model(onnx.load(str(tmp)))
    probes=onnx_checks(net,tmp);os.replace(tmp,path)
    atomic_json(out/'model.onnx.export.json',dict(schema_version=SCHEMA,status='passed',preset=PRESET,architecture=ck['architecture'],
        checkpoint=str(checkpoint_path.resolve()),checkpoint_sha256=file_sha(checkpoint_path),epoch=ck['epoch'],
        onnx=str(path.resolve()),onnx_sha256=file_sha(path),onnx_bytes=path.stat().st_size,
        contract=contract,contract_sha256=contract_sha(contract),tensor_contract=contract['tensor_contract'],
        numerical_validation=dict(provider='CPUExecutionProvider',tolerance=1e-4,probes=probes),
        scope='five-channel body-tone research endpoint; not legacy3ch schema or production quality approval'))
    return net,path


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pairs',required=True,type=Path);ap.add_argument('--source-checkpoint',required=True,type=Path);ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--expected-gpu',default='RTX 3080');ap.add_argument('--device',default='cuda')
    ap.add_argument('--epochs',type=int,default=100);ap.add_argument('--batch',type=int,default=4);ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--lr',type=finite_nonnegative,default=3e-4);ap.add_argument('--effect-weight',type=finite_nonnegative,default=16)
    ap.add_argument('--w-ssim',type=finite_nonnegative,default=.02);ap.add_argument('--base',type=int,default=16);ap.add_argument('--seed',type=int,default=0)
    a=ap.parse_args(argv)
    if min(a.epochs,a.batch,a.base)<1 or a.workers<0 or a.lr<=0:ap.error('positive epochs,batch,base,lr and nonnegative workers required')
    torch.set_num_threads(4);cv2.setNumThreads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    dev,device=select_device(a.device,a.expected_gpu)
    model=MaskedColorUNet(base=a.base);contract=make_contract(a.pairs,a.source_checkpoint,model.config())
    if a.out.exists() and any(a.out.iterdir()):raise ValueError('new versioned output directory required; no implicit overwrite/resume')
    a.out.mkdir(parents=True,exist_ok=True);(a.out/'ckpt').mkdir()
    atomic_json(a.out/'contract.json',contract)
    train=DataLoader(MaskedDataset(a.pairs,contract['train'],True),batch_size=a.batch,shuffle=True,num_workers=a.workers,
                     persistent_workers=a.workers>0,pin_memory=dev.type=='cuda')
    val=DataLoader(MaskedDataset(a.pairs,contract['val']),batch_size=a.batch,shuffle=False,num_workers=2,pin_memory=dev.type=='cuda')
    model=model.to(dev);optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=a.epochs,eta_min=a.lr*.05)
    print('architecture',json.dumps(model.config()),'params',sum(p.numel() for p in model.parameters()),'FP32',flush=True)
    print('train',len(train.dataset),'val',len(val.dataset),'device',json.dumps(device),'contract',contract_sha(contract),flush=True)
    print('source checkpoint supplies lineage only; no old model or optimizer weights loaded',flush=True)
    baseline=evaluate(model,val,dev);print('identity initialization',json.dumps(baseline),flush=True)
    best=None;best_epoch=0;history=[];start=time.monotonic()
    def save(path,epoch,metrics):
        torch.save(dict(schema_version=SCHEMA,architecture=model.config(),model=model.state_dict(),optimizer=optimizer.state_dict(),
                        epoch=epoch,args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},device=device,
                        contract=contract,contract_sha256=contract_sha(contract),selection_metric='effect_mae_u8',best_score=best,metrics=metrics),path)
    for epoch in range(1,a.epochs+1):
        model.train();losses=[]
        for inp,target,_ in train:
            validate_input(inp);inp=inp.to(dev);target=target.to(dev);pred=model(inp)
            loss=weighted_retouch_l1(pred,target,inp[:,:3],inp[:,4:5],a.effect_weight)+a.w_ssim*ssim_loss(pred,target)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite training loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();losses.append(float(loss.detach()))
        schedule.step();metrics=evaluate(model,val,dev);score=metrics['effect_mae_u8']
        if score is None or not math.isfinite(score):raise ValueError('no usable changed validation pixels')
        improved=best is None or score<best
        if improved:best=score;best_epoch=epoch;save(a.out/'ckpt/best.pt',epoch,metrics)
        if epoch%10==0 or epoch==a.epochs:save(a.out/'ckpt/last.pt',epoch,metrics)
        row=dict(epoch=epoch,train_loss=float(np.mean(losses)),metrics=metrics,best_effect_mae_u8=best,minutes=(time.monotonic()-start)/60)
        history.append(row);atomic_json(a.out/'training_progress.json',dict(status='training',latest=row,history=history))
        print(f'epoch{epoch}/{a.epochs} effect={score:.4f}/255 identity={metrics["identity_effect_mae_u8"]:.4f} PSNR={metrics["psnr"]:.3f} bgmax={metrics["background_max_u8"]:.2g} best={best:.4f} [{row["minutes"]:.1f}min]',flush=True)
    verify_contract(contract)
    atomic_json(a.out/'train_summary.json',dict(schema_version=SCHEMA,status='training_complete',train_n=len(train.dataset),val_n=len(val.dataset),
                best_effect_mae_u8=best,best_epoch=best_epoch,contract_sha256=contract_sha(contract),architecture=model.config(),device=device,history=history))
    # Release GPU tensors before CPU export/serialization tests.
    del optimizer,model
    if dev.type=='cuda':torch.cuda.empty_cache()
    exported,onnx_path=export_model(a.out/'ckpt/best.pt',contract,a.out)
    final=evaluate(exported,val,torch.device('cpu'),a.out/'evaluation')
    verify_contract(contract)
    atomic_json(a.out/'completion.json',dict(schema_version=SCHEMA,status='trained_exported_evaluated',research_only=True,
                                           model=str(onnx_path.resolve()),model_sha256=file_sha(onnx_path),metrics=final))
    print('masked5 body-tone completed',json.dumps(final),flush=True)


if __name__=='__main__':main()
