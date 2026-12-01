#!/usr/bin/env python3
"""Index completed new-feature research candidates; never label failed tone runs accepted.

This local index points to original immutable artifacts and required sidecars. It is
not a self-contained redistributable bundle; runtime lineage checks still apply.
"""
from pathlib import Path
import hashlib,json

ROOT=Path(__file__).resolve().parent.parent
ITEMS=[
 ('face_skin_unify','exports/face-skin-unify-v7-strength100-ffhq10k.onnx','evaluations/v7-face-skin-unify100-ffhq10k/evaluation.json','evaluations/v7-face-skin-unify100-ffhq10k/REVIEW.md',3,'StudentEndpointModel, preset=face_skin_unify','ordinary external lerp'),
 ('eye_hxs','exports/eye-hxs-v8-strength100-ffhq3k.onnx','evaluations/v8-eye-hxs100-ffhq3k/sdk_protection_evaluation.json','evaluations/v8-eye-hxs100-ffhq3k/REVIEW.md',3,'StudentEndpointModel.prepare_masked, explicit allowance/iris','ordinary external lerp after exact-zero protection'),
 ('body_neutral_gray','runs-v10-body-neutral100-rgb-mask4-3080/masked-body.onnx','runs-v10-body-neutral100-rgb-mask4-3080/evaluation.json','runs-v10-body-neutral100-rgb-mask4-3080/REVIEW.md',4,'MaskedBodyStudent, RGB+body m','sat(2*m*d/100)/sat(2*m), same cached m'),
 ('body_hlsmooth','runs-v13-body-hlsmooth-mask4-3080/masked-hlsmooth.onnx','runs-v13-body-hlsmooth-mask4-3080/evaluation.json','runs-v13-body-hlsmooth-mask4-3080/REVIEW.md',4,'MaskedHLSmoothStudent, RGB+bodymask, fixed512','ordinary external lerp'),
 ('flw','runs-v12-flw100-head-roi-mask4-5090/masked-flw.onnx','runs-v12-flw100-head-roi-mask4-5090/evaluation.json','runs-v12-flw100-head-roi-mask4-5090/REVIEW.md',4,'MaskedFaceStudent, head RGB+facemask; encoder excludes mask0 RGB','ordinary external lerp'),
]


def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()


def build():
 rows=[]
 for role,path,ev,review,channels,consumer,degree in ITEMS:
  model=ROOT/path;receipt=Path(str(model)+'.export.json');rp=json.loads(receipt.read_text())
  if rp['status']!='passed' or sha(model)!=rp['onnx_sha256']:raise ValueError('Export identity mismatch '+role)
  evaluation=json.loads((ROOT/ev).read_text());s=evaluation['summary']
  improvement=1-s['effect_mae']/s['identity_effect_mae']
  if improvement<.2:raise ValueError('Research effect check failed '+role)
  if not (ROOT/review).is_file():raise ValueError('Missing visual review '+role)
  if channels==4 and s.get('zero_mask_max_abs')!=0:raise ValueError('Mask0 is not exact '+role)
  if role=='eye_hxs' and (evaluation['iris_max_abs']!=0 or evaluation['allow_zero_max_abs']!=0):raise ValueError('Eye protection not exact')
  schema=rp['schema_version'];tc=rp['tensor_contract'];contract=rp.get('contract',rp.get('split_contract'))
  rows.append(dict(preset=role,status='finite_research_candidate',model=path,model_sha256=sha(model),model_bytes=model.stat().st_size,
    input_channels=channels,output_channels=3,export_schema=schema,export_report={'path':str(receipt.relative_to(ROOT)),'sha256':sha(receipt)},
    degree_endpoint=100,degree_control=degree,consumer=consumer,tensor_contract=tc,
    train_images=len(contract['train']),validation_images=len(contract['val']),
    full_evaluation={'path':ev,'sha256':sha(ROOT/ev),'effect_improvement':improvement,'mae_u8':s['l1']*255,'psnr':s['psnr'],'identity_psnr':s['identity_psnr']},
    visual_review={'path':review,'sha256':sha(ROOT/review)}))
 return dict(schema_version=1,status='five_completed_feature_candidates_body_tone_not_accepted',purpose='local SDK/PixelMaster R&D evaluation',
             models=rows,incomplete={'body_skin_unify':'3ch,5ch and229-source latent pilot failed endpoint quality; expanding supervision while retaining fixed source holdout'},
             caveats=['No original GUI pixel-equivalence or universal production qualification',
                      'Explicit matching ROI and masks are required; protection holds for supplied zero-mask pixels',
                      'BodyHLSmooth is a recovered-kernel numerical reference with declared sampler/format adaptations',
                      'Local provenance references remain required; this index is not a portable redistribution package',
                      'Teacher and dataset source restrictions are not removed by distillation'])


def main():
 data=build();path=ROOT/'exports/feature-students-strength100-index.json'
 text=json.dumps(data,indent=2,ensure_ascii=False)+'\n'
 if path.exists():
  old=json.loads(path.read_text())
  if old!=data:raise ValueError('Existing feature index differs; review before replacing')
 else:
  with path.open('x') as f:f.write(text)
 print('Verified',len(data['models']),'completed feature candidates; body-skin-unify stays incomplete')
 print(path)


if __name__=='__main__':main()
