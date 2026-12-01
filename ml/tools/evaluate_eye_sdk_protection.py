#!/usr/bin/env python3
"""Actual SDK iris/allow-zero preservation on frozen eye holdout; no soft double mask."""
from pathlib import Path
import json,sys
import cv2,numpy as np,onnxruntime as ort
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'train'))
from turing_sdk.student import StudentEndpointModel
from evaluate_blemish import image_metrics,summarize,contact_sheet


def main():
    pairs=ROOT/'data/pairs-v8-eye-hxs100-ffhq3k';out=ROOT/'evaluations/v8-eye-hxs100-ffhq3k'
    model=ROOT/'exports/eye-hxs-v8-strength100-ffhq3k.onnx'
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.log_severity_level=3
    student=StudentEndpointModel(model,preset='eye_hxs',session_factory=lambda p,providers:ort.InferenceSession(p,options,providers=providers))
    ids=student.report['split_contract']['val'];rows=[];iris_total=0;outside_total=0;examples=[]
    selected=set(json.loads((out/'evaluation.json').read_text())['contact_ids'][:8])
    for i,key in enumerate(ids,1):
        source=cv2.cvtColor(cv2.imread(str(pairs/f'eye_hxs/input/{key}.png')),cv2.COLOR_BGR2RGB).astype(np.float32)/255
        target=cv2.cvtColor(cv2.imread(str(pairs/f'eye_hxs/target/{key}.png')),cv2.COLOR_BGR2RGB).astype(np.float32)/255
        mask=cv2.imread(str(pairs/f'masks/{key}.png'),0).astype(np.float32)/255
        iris=cv2.imread(str(pairs/f'iris_masks/{key}.png'),0)>0
        prepared=student.prepare_masked(source,mask[...,None],preserved_mask=iris[...,None].astype(np.float32))
        endpoint=prepared.at(100)
        assert np.array_equal(endpoint[iris],source[iris])
        assert np.array_equal(endpoint[mask==0],source[mask==0])
        assert np.array_equal(prepared.at(0),source)
        iris_total+=int(iris.sum());outside_total+=int((mask==0).sum())
        row=image_metrics(source,target,endpoint,mask);row['id']=key;rows.append(row)
        if key in selected:examples.append((key,source,target,endpoint))
        if i%100==0:print(i,'/',len(ids),'SDK protected-eye evaluations',flush=True)
    report={'scope':'actual StudentEndpointModel.prepare_masked, same399 frozen eye val; endpoint already maskbaked, only exact-zero/explicitiris gate, no soft mask multiplied twice','summary':summarize(rows),'iris_pixels_exact_source':iris_total,'allow_zero_pixels_exact_source':outside_total,'iris_max_abs':0,'allow_zero_max_abs':0,'degree0_exact':True,'same_model_sha256':student.report['onnx_sha256'],'model_only_previous':'evaluation.json','rows':rows}
    (out/'sdk_protection_evaluation.json').write_text(json.dumps(report,indent=2))
    contact_sheet(out/'sdk_protected_contact.jpg',examples)
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2),flush=True)

if __name__=='__main__':main()
