"""CPU fixtures for5ch body-tone student. No real teacher weights, dataset or GPU."""
import hashlib,json,sys
from pathlib import Path
import cv2,numpy as np,pytest,torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'train'))
from masked_color_unet import MaskedColorUNet,weighted_color_stats,compose_raw_color,validate_input,blend_degree,ARCHITECTURE
from train_masked_body_tone import make_contract,verify_contract,contract_sha,MaskedDataset,metric_row,summarize,export_model


@pytest.fixture(autouse=True)
def threads():
    before=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_init_identity_shape5_to3_finite_and_owned_composition():
    net=MaskedColorUNet(base=1)
    x=torch.rand(2,5,32,48)
    validate_input(x)
    out=net(x)
    assert out.shape==(2,3,32,48)
    assert torch.equal(out,x[:,:3])
    assert net.config()['name']==ARCHITECTURE


def test_edit_zero_is_exact_identity_with_nonzero_model_and_global_parameters():
    net=MaskedColorUNet(base=1)
    with torch.no_grad():
        net.local_head.bias.fill_(.37);net.global_mlp[-1].bias.fill_(.5)
    x=torch.rand(1,5,32,32);x[:,4]=0
    assert torch.equal(net(x),x[:,:3])


def test_single_alpha_quarter_does_not_repeat_endpoint_masking():
    source=torch.full((1,3,16,16),.2);raw=torch.full_like(source,.6)
    edit=torch.full((1,1,16,16),1/12)
    endpoint=compose_raw_color(source,raw,edit)
    torch.testing.assert_close(endpoint,torch.full_like(endpoint,.3))
    assert not torch.allclose(endpoint,torch.full_like(endpoint,.225))
    torch.testing.assert_close(blend_degree(source,endpoint,50),torch.full_like(endpoint,.25))
    assert torch.equal(blend_degree(source,endpoint,0),source)


def test_full_condition_perturbation_changes_nonidentity_global_prediction():
    net=MaskedColorUNet(base=1)
    with torch.no_grad():
        for parameter in net.global_mlp.parameters():parameter.zero_()
        net.global_mlp[0].weight[0,0]=1
        net.global_mlp[-1].weight[3,0]=1
    x=torch.full((1,5,32,32),.5)
    x[:,0]=torch.linspace(.1,.9,32)[None,None,:];x[:,4]=1
    x[:,3]=0;x[:,3,:,:16]=1
    y=x.clone();y[:,3]=0;y[:,3,:,16:]=1
    assert (net(x)-net(y)).abs().max()>.01


def test_empty_support_stats_finite_and_gradients_finite():
    x=torch.full((1,3,16,16),.5,requires_grad=True)
    stats=weighted_color_stats(x,torch.zeros(1,1,16,16))
    assert torch.equal(stats,torch.zeros_like(stats))
    stats.sum().backward();assert torch.isfinite(x.grad).all()
    x.grad.zero_();weighted_color_stats(x,torch.ones(1,1,16,16)).sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize('case',['channels','small','multiple','nan','range'])
def test_invalid_input_rejected(case):
    x=torch.rand(1,5,32,32)
    if case=='channels':x=x[:,:3]
    if case=='small':x=x[:,:,:8]
    if case=='multiple':x=x[:,:,:31]
    if case=='nan':x[0,0,0,0]=float('nan')
    if case=='range':x[0,0,0,0]=2
    with pytest.raises(ValueError):validate_input(x)


def fixture(tmp_path):
    pairs=tmp_path/'pairs';pairs.mkdir()
    def savej(path,obj):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj))
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    payload=dict(schema=2,preset='body_skin_unify',size=512,params=dict(body_skin_unify=100,degree=100,twice_alpha=1),
                 source_sha256={'body_tone':'1'*64,'runtime':'2'*64},models={'native_body_skin_unify_v17':'3'*64,'skin_full_seg':'4'*64},
                 channel_order='RGBengineering',mask_adaptation='SKIN_FULL SDK32 fixture, body/full intersector stored mask',
                 source_pairs_manifest_sha256='5'*64,generator_sha256='6'*64,mathematics='two native LUT stages; fixture')
    signature=contract_sha(payload)
    manifest=dict(schema=2,teachers={'body_skin_unify':dict(contract=payload,signature=signature)})
    savej(pairs/'manifest.json',manifest)
    for key,group in [('a','personA'),('b','personB')]:
        artifacts={}
        for rel,arr in [(f'body_skin_unify/input/{key}.png',np.full((512,512,3),128,np.uint8)),
                        (f'body_skin_unify/target/{key}.png',np.full((512,512,3),138,np.uint8)),
                        (f'masks/{key}.png',np.full((512,512),64,np.uint8)),
                        (f'conditioning/{key}.png',np.full((512,512),160,np.uint8))]:
            p=pairs/rel;p.parent.mkdir(parents=True,exist_ok=True);assert cv2.imwrite(str(p),arr);artifacts[rel]=sha(p)
        savej(pairs/'commits'/(key+'.json'),dict(schema=2,status='complete',source_group_id=group,source_sha256='7'*64,
                    teacher_signatures={'body_skin_unify':signature},artifacts=artifacts))
    groups={'a':'personA','b':'personB'}
    oldc=dict(schema_version=1,preset='body_skin_unify',pairs=str(pairs.resolve()),crop=512,
              teacher=dict(manifest=str((pairs/'manifest.json').resolve()),sha256=sha(pairs/'manifest.json')),
              train=['a'],val=['b'],source_groups=groups,source_groups_sha256=contract_sha(groups))
    old=dict(model={'fixture':torch.ones(1)},args=dict(base=1,residual_scale=.1,preset='body_skin_unify',crop=512),
             epoch=1,step=1,contract=oldc,contract_sha256=contract_sha(oldc))
    checkpoint=tmp_path/'old.pt';torch.save(old,checkpoint)
    return pairs,checkpoint


def test_contract_preserves_split_groups_teacher_and_conditioning(tmp_path):
    pairs,old=fixture(tmp_path);model=MaskedColorUNet(base=1)
    contract=make_contract(pairs,old,model.config())
    assert contract['schema_version']==4 and contract['train']==['a'] and contract['val']==['b']
    assert 'conditioning/a.png' in contract['data_records']['a']['artifacts']
    assert 'IDs/groups/teacher only' in contract['lineage']['purpose']
    verify_contract(contract)
    x,y,key=MaskedDataset(pairs,['a'])[0]
    assert x.shape==(5,512,512) and y.shape==(3,512,512) and key=='a'
    torch.testing.assert_close(x[3],torch.full((512,512),160/255))
    torch.testing.assert_close(x[4],torch.full((512,512),64/255))


@pytest.mark.parametrize('kind',['conditioning','target','group','teacher','split'])
def test_changed_artifacts_or_group_or_split_rejected(tmp_path,kind):
    pairs,old=fixture(tmp_path);contract=make_contract(pairs,old,MaskedColorUNet(base=1).config())
    if kind=='conditioning':(pairs/'conditioning/a.png').write_bytes(b'changed')
    elif kind=='target':(pairs/'body_skin_unify/target/a.png').write_bytes(b'changed')
    elif kind=='group':
        p=pairs/'commits/a.json';d=json.loads(p.read_text());d['source_group_id']='personB';p.write_text(json.dumps(d))
    elif kind=='teacher':(pairs/'manifest.json').write_text('{}')
    else:contract['val']=['a']
    with pytest.raises(ValueError):verify_contract(contract)


def test_effect_metrics_distinguish_constant_identity_and_background_leak():
    source=np.full((16,16,3),.2,np.float32);target=source.copy();target[4:8,4:8]=.4
    edit=np.zeros((16,16),np.float32);edit[4:8,4:8]=1
    unchanged=metric_row(source,target,source,edit);correct=metric_row(source,target,target,edit)
    s=summarize([correct]);assert s['effect_mae_u8']==0 and s['identity_effect_mae_u8']>0 and s['background_max_u8']==0
    assert summarize([unchanged])['effect_mae_u8']==pytest.approx(s['identity_effect_mae_u8'])
    bad=target.copy();bad[0,0]=1
    assert metric_row(source,target,bad,edit)['background_max_u8']>0


def test_actual_cpu_onnx_fidelity_six_dynamic_mask_probes(tmp_path):
    pytest.importorskip('onnx');pytest.importorskip('onnxruntime')
    pairs,old=fixture(tmp_path);model=MaskedColorUNet(base=1)
    with torch.no_grad():model.global_mlp[-1].bias.fill_(.11);model.local_head.bias.fill_(.03)
    contract=make_contract(pairs,old,model.config());checkpoint=tmp_path/'masked.pt'
    torch.save(dict(schema_version=4,architecture=model.config(),model=model.state_dict(),epoch=1,
                    contract=contract,contract_sha256=contract_sha(contract)),checkpoint)
    out=tmp_path/'export';out.mkdir();_,path=export_model(checkpoint,contract,out)
    assert path.exists()
    report=json.loads((out/'model.onnx.export.json').read_text())
    probes=report['numerical_validation']['probes']
    assert len(probes)==6 and report['schema_version']==4
    assert report['architecture']['in_ch']==5
    assert max(p['max_abs'] for p in probes)<=1e-4
    assert all(p['edit0_exact_identity'] for p in probes if p['mask_level']==0)
