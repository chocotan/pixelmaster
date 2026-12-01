"""Model registry.

Two sources of models exist in this repository:

* **native ONNX** (`models/native/`): embedded in `SugoiNativeSDK.dll`, decoded by the
  previous reverse-engineering pass (47 models, see `_re/美颜算法提取报告.md`). These are the
  exact files the native ORT backend loads.
* **converted Sentis** (`models/onnx/`): the 94 `uni_sdk/raw_data/<GUID>` TextAssets from
  `data.unity3d`, XOR-decoded and then rebuilt into ONNX by `tools/sentis2onnx.py`. These are what
  the Unity/Sentis backend (`UniSDK_Enabled=true`) loads, and they are the *only* source for the
  48 "DeepRetouch" networks (SDK types 100–148) that have no native ONNX counterpart.

Role → model mapping follows `_re/tl/ui_binding/sdk_resource_bindings.md` (GetResourceKey
selector evidence). Each entry records its provenance so downstream users can audit it.
"""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / 'models' / 'native'
SENTIS = ROOT / 'models' / 'onnx'


@dataclass(frozen=True)
class ModelSpec:
    key: str                 # canonical SDK key, e.g. 'zxh', 'blemish', 'textured_skin_smoothing'
    path: Path
    provider: str            # 'native-ort' | 'unity-sentis'
    sdk_type: int            # Uni_SDK enum value (see sdk_resource_bindings.md)
    inputs: tuple
    outputs: tuple
    note: str = ''
    guid: str = ''

    def exists(self) -> bool:
        return self.path.exists()


# --- Unity Sentis DeepRetouch networks (SDK types 100..148) -------------------------------
# All 48 share a small U-Net: input0 [1,3,H,W] → output [1,3,H,W] (Sigmoid) or [1,1,H,W].
_D = SENTIS

DEEP_RETOUCH = {
    'blemish':                 ModelSpec('blemish', _D / '24c318d3c6be475a9bfc0de5e8bbb498.onnx', 'unity-sentis', 100, (('input0', 3),), (('output', 1),), 'DeepRetouch_Blemish 祛瑕疵 (face+body)', '24c318d3c6be475a9bfc0de5e8bbb498'),
    'body_color':              ModelSpec('body_color', _D / '54d7eba55b5f415cbb7f3cb921bf392f.onnx', 'unity-sentis', 101, (('input0', 3),), (('output', 3),), 'DeepRetouch_Body_Color', '54d7eba55b5f415cbb7f3cb921bf392f'),
    'clothes':                 ModelSpec('clothes', _D / 'ad7bf54215db46b7aefd74b2b7c765e8.onnx', 'unity-sentis', 102, (('input0', 3),), (('output', 3),), 'DeepRetouch_Clothes (Dodge/Burn)', 'ad7bf54215db46b7aefd74b2b7c765e8'),
    'clothes_coarse':          ModelSpec('clothes_coarse', _D / '946e44596e6644578188984ee9727fd9.onnx', 'unity-sentis', 103, (('input0', 3),), (('output', 3),), 'DeepRetouch_Clothes_Coarse', '946e44596e6644578188984ee9727fd9'),
    'clothes_detail':          ModelSpec('clothes_detail', _D / '19a29e73da464e27aae4fdc468c40e0f.onnx', 'unity-sentis', 104, (('input0', 3),), (('output', 3),), 'DeepRetouch_Clothes_Detail', '19a29e73da464e27aae4fdc468c40e0f'),
    'color':                   ModelSpec('color', _D / 'f81e57d26a6249fa95f67e482f566928.onnx', 'unity-sentis', 105, (('input0', 3),), (('output', 3),), 'DeepRetouch_Color', 'f81e57d26a6249fa95f67e482f566928'),
    'cw':                      ModelSpec('cw', _D / '62fadc739629452ea2f29841801e9cec.onnx', 'unity-sentis', 106, (('input0', 3),), (('output', 3),), 'DeepRetouch_CW', '62fadc739629452ea2f29841801e9cec'),
    'cwxz':                    ModelSpec('cwxz', _D / 'da668670aac54c7d8083720457e5ca81.onnx', 'unity-sentis', 107, (('input0', 3),), (('output', 3),), 'DeepRetouch_CWXZ', 'da668670aac54c7d8083720457e5ca81'),
    'czw':                     ModelSpec('czw', _D / '59e0325852274a339cb64a11fa642caa.onnx', 'unity-sentis', 108, (('input0', 3),), (('output', 3),), 'DeepRetouch_CZW', '59e0325852274a339cb64a11fa642caa'),
    'enhance_hair_shine':      ModelSpec('enhance_hair_shine', _D / '6758e075c5874909bff19c8ab432deba.onnx', 'unity-sentis', 109, (('input0', 3),), (('output', 3),), 'DeepRetouch_Enhance_Hair_Shine', '6758e075c5874909bff19c8ab432deba'),
    'face_color':              ModelSpec('face_color', _D / '83c25405407c4af58b5b2c60b8d2a639.onnx', 'unity-sentis', 110, (('input0', 3),), (('output', 3),), 'DeepRetouch_Face_Color', '83c25405407c4af58b5b2c60b8d2a639'),
    'fill_hair_parting':       ModelSpec('fill_hair_parting', _D / 'c472e28c2aef43d790aaf9e12f951625.onnx', 'unity-sentis', 111, (('input0', 3),), (('output', 3),), 'DeepRetouch_Fill_Hair_Parting', 'c472e28c2aef43d790aaf9e12f951625'),
    'fix_hair_strand':         ModelSpec('fix_hair_strand', _D / '70bd594338e84d7f95a2985e9f462dd1.onnx', 'unity-sentis', 112, (('input0', 3),), (('output', 3),), 'DeepRetouch_Fix_Hair_Strand', '70bd594338e84d7f95a2985e9f462dd1'),
    'flw':                     ModelSpec('flw', _D / '1da1b780377f4a55ae05d55100d7f67c.onnx', 'unity-sentis', 113, (('input0', 3),), (('output', 3),), 'DeepRetouch_FLW 祛法令纹', '1da1b780377f4a55ae05d55100d7f67c'),
    'hand_neutral_gray':       ModelSpec('hand_neutral_gray', _D / '6dccde77c2a5438ca9b6b7c22960b370.onnx', 'unity-sentis', 114, (('input0', 3),), (('output', 3),), 'DeepRetouch_Hand_Neutral_Gray 手部中性灰', '6dccde77c2a5438ca9b6b7c22960b370'),
    'hxs':                     ModelSpec('hxs', _D / 'f33755df6ad74a149c7928ea656e3aab.onnx', 'unity-sentis', 115, (('input0', 3),), (('output', 3),), 'DeepRetouch_HXS', 'f33755df6ad74a149c7928ea656e3aab'),
    'hyq':                     ModelSpec('hyq', _D / '5fef0ad68b1a466d8d2e2e0ac437b474.onnx', 'unity-sentis', 116, (('input0', 3),), (('output', 3),), 'DeepRetouch_HYQ 黑眼圈', '5fef0ad68b1a466d8d2e2e0ac437b474'),
    'jw':                      ModelSpec('jw', _D / '046e88266c0646469fce3d57fac5d46d.onnx', 'unity-sentis', 117, (('input0', 3),), (('output', 3),), 'DeepRetouch_JW 颈纹', '046e88266c0646469fce3d57fac5d46d'),
    'lk':                      ModelSpec('lk', _D / 'e57ee7d75df94313b15701ee8844bc11.onnx', 'unity-sentis', 118, (('input0', 3),), (('output', 3),), 'DeepRetouch_LK 泪沟', 'e57ee7d75df94313b15701ee8844bc11'),
    'mow':                     ModelSpec('mow', _D / '86d34fc4803442c182f9d7ab1e684119.onnx', 'unity-sentis', 119, (('input0', 3),), (('output', 3),), 'DeepRetouch_MOW', '86d34fc4803442c182f9d7ab1e684119'),
    'pz':                      ModelSpec('pz', _D / '78f884ac0fba4490ac6d63423961d781.onnx', 'unity-sentis', 120, (('input0', 3),), (('output', 3),), 'DeepRetouch_PZ', '78f884ac0fba4490ac6d63423961d781'),
    'qhq':                     ModelSpec('qhq', _D / '17dd46bc03b34063844512427a1ee0f7.onnx', 'unity-sentis', 121, (('input0', 3),), (('output', 3),), 'DeepRetouch_QHQ 祛黑痣', '17dd46bc03b34063844512427a1ee0f7'),
    'qhz':                     ModelSpec('qhz', _D / '4fb9330c4d974f6aa772cae5d331edc5.onnx', 'unity-sentis', 122, (('input0', 3),), (('output', 3),), 'DeepRetouch_QHZ', '4fb9330c4d974f6aa772cae5d331edc5'),
    'qsf':                     ModelSpec('qsf', _D / '653e4bfa8bf447cb919a49edec5d3564.onnx', 'unity-sentis', 123, (('input0', 3),), (('output', 3),), 'DeepRetouch_QSF 祛碎发', '653e4bfa8bf447cb919a49edec5d3564'),
    'qwc':                     ModelSpec('qwc', _D / '07058e0822e34043bb6ef1d9024d35d3.onnx', 'unity-sentis', 124, (('input0', 3),), (('output', 3),), 'DeepRetouch_QWC 卧蚕', '07058e0822e34043bb6ef1d9024d35d3'),
    'qxc':                     ModelSpec('qxc', _D / '9c621f56a7dd4ea8bb93895beea029cc.onnx', 'unity-sentis', 125, (('input0', 3),), (('output', 3),), 'DeepRetouch_QXC 去瑕疵', '9c621f56a7dd4ea8bb93895beea029cc'),
    'qyd':                     ModelSpec('qyd', _D / '090e3260daf64eb8b81d545b4add212b.onnx', 'unity-sentis', 126, (('input0', 3),), (('output', 3),), 'DeepRetouch_QYD', '090e3260daf64eb8b81d545b4add212b'),
    'qyg':                     ModelSpec('qyg', _D / 'e9919f9cb54d44dc997d9b115b14f655.onnx', 'unity-sentis', 127, (('input0', 3),), (('output', 3),), 'DeepRetouch_QYG', 'e9919f9cb54d44dc997d9b115b14f655'),
    'rcw':                     ModelSpec('rcw', _D / '1b3cf0058ad8427da5de2684a92fc57a.onnx', 'unity-sentis', 128, (('input0', 3),), (('output', 3),), 'DeepRetouch_RCW', '1b3cf0058ad8427da5de2684a92fc57a'),
    'remove_gray_hair':        ModelSpec('remove_gray_hair', _D / '1eed1d39839441ffb9ec615b04451edd.onnx', 'unity-sentis', 129, (('input0', 3),), (('output', 3),), 'DeepRetouch_Remove_Gray_Hair', '1eed1d39839441ffb9ec615b04451edd'),
    'remove_hand_veins':       ModelSpec('remove_hand_veins', _D / '0a5d40e1138c46efafaf01e9b0b0c4ee.onnx', 'unity-sentis', 130, (('input0', 3),), (('output', 3),), 'DeepRetouch_Remove_Hand_Veins', '0a5d40e1138c46efafaf01e9b0b0c4ee'),
    'scar':                    ModelSpec('scar', _D / 'a97a829e9d14467fb8bfd01201558954.onnx', 'unity-sentis', 131, (('input0', 3),), (('output', 3),), 'DeepRetouch_Scar 祛疤痕', 'a97a829e9d14467fb8bfd01201558954'),
    'smooth_hair':             ModelSpec('smooth_hair', _D / 'b9a7d833e0a94231a64d7a008dca4546.onnx', 'unity-sentis', 132, (('input0', 3),), (('output', 3),), 'DeepRetouch_Smooth_Hair', 'b9a7d833e0a94231a64d7a008dca4546'),
    'sxb':                     ModelSpec('sxb', _D / '1aee5c01ecfc41fc8116d349a8aa4f89.onnx', 'unity-sentis', 133, (('input0', 3),), (('output', 3),), 'DeepRetouch_SXB', '1aee5c01ecfc41fc8116d349a8aa4f89'),
    'sypt':                    ModelSpec('sypt', _D / '05a190d9120f4f3eb271080f74f2318d.onnx', 'unity-sentis', 134, (('input0', 3),), (('output', 3),), 'DeepRetouch_SYPT 水肿', '05a190d9120f4f3eb271080f74f2318d'),
    'textured_skin_smoothing': ModelSpec('textured_skin_smoothing', _D / '34f39b90647c428ba3f1deb1acf9f4d3.onnx', 'unity-sentis', 135, (('input0', 3),), (('output', 3),), 'DeepRetouch_Textured_Skin_Smoothing 质感磨皮', '34f39b90647c428ba3f1deb1acf9f4d3'),
    'ttw':                     ModelSpec('ttw', _D / '212dad360b16452ea62ddce8cdbedd40.onnx', 'unity-sentis', 136, (('input0', 3),), (('output', 3),), 'DeepRetouch_TTW 抬头纹', '212dad360b16452ea62ddce8cdbedd40'),
    'uniform_hair_color_neg':  ModelSpec('uniform_hair_color_neg', _D / '069a86831cac40679f866d1d5651d1c8.onnx', 'unity-sentis', 137, (('input0', 3),), (('output', 3),), 'DeepRetouch_Uniform_Hair_Color_Neg', '069a86831cac40679f866d1d5651d1c8'),
    'uniform_hair_color_pos':  ModelSpec('uniform_hair_color_pos', _D / 'eddf91f76eda4207bfcf3c47698dfdff.onnx', 'unity-sentis', 138, (('input0', 3),), (('output', 3),), 'DeepRetouch_Uniform_Hair_Color_Pos', 'eddf91f76eda4207bfcf3c47698dfdff'),
    'uniform_skin_tone':       ModelSpec('uniform_skin_tone', _D / '7f6cd4eddf0b4671ab5400822894ad2b.onnx', 'unity-sentis', 139, (('input0', 3),), (('output', 3),), 'DeepRetouch_Uniform_Skin_Tone 均肤', '7f6cd4eddf0b4671ab5400822894ad2b'),
    'wg':                      ModelSpec('wg', _D / 'ae6220918a7a40c3817a3a205912cbf6.onnx', 'unity-sentis', 140, (('input0', 3),), (('output', 3),), 'DeepRetouch_WG', 'ae6220918a7a40c3817a3a205912cbf6'),
    'ycby':                    ModelSpec('ycby', _D / '4d95b2d0444a4fb5966ee5e38a996c88.onnx', 'unity-sentis', 141, (('input0', 3),), (('output', 3),), 'DeepRetouch_YCBY', '4d95b2d0444a4fb5966ee5e38a996c88'),
    'ycxc':                    ModelSpec('ycxc', _D / 'ed4498549a8041718e59a3aa326a796f.onnx', 'unity-sentis', 142, (('input0', 3),), (('output', 3),), 'DeepRetouch_YCXC 眼周祛瑕疵', 'ed4498549a8041718e59a3aa326a796f'),
    'yjfg':                    ModelSpec('yjfg', _D / 'fb573dffbab74219a90af044b4e2cc3b.onnx', 'unity-sentis', 143, (('input0', 3),), (('output', 3),), 'DeepRetouch_YJFG', 'fb573dffbab74219a90af044b4e2cc3b'),
    'yzw':                     ModelSpec('yzw', _D / 'df4d4bac4132451280ca1678930c303b.onnx', 'unity-sentis', 144, (('input0', 3),), (('output', 3),), 'DeepRetouch_YZW 眼周纹', 'df4d4bac4132451280ca1678930c303b'),
    'zxh':                     ModelSpec('zxh', _D / 'd263418255384466b0a793e1b9a0b5fa.onnx', 'unity-sentis', 145, (('input0', 3),), (('output', 3),), 'DeepRetouch_ZXH 中性灰 (face 18 / body 19 share this GUID)', 'd263418255384466b0a793e1b9a0b5fa'),
    'bbw':                     ModelSpec('bbw', _D / '2c095be8977f4e7080de970750ad396f.onnx', 'unity-sentis', 146, (('input0', 3),), (('output', 3),), 'DeepRetouch_BBW 鼻背纹', '2c095be8977f4e7080de970750ad396f'),
    'ljw':                     ModelSpec('ljw', _D / 'e08282883cfa444da2b7ec8fe4c847fe.onnx', 'unity-sentis', 147, (('input0', 3),), (('output', 3),), 'DeepRetouch_LJW 脸颊纹', 'e08282883cfa444da2b7ec8fe4c847fe'),
    'zzw':                     ModelSpec('zzw', _D / 'c36ed8cb25674e54a2c31de5ca7c387b.onnx', 'unity-sentis', 148, (('input0', 3),), (('output', 3),), 'DeepRetouch_ZZW 嘴周纹', 'c36ed8cb25674e54a2c31de5ca7c387b'),
}

# --- Segmentation / matting (SDK 300..302 and 0..38) -------------------------------------
SEGMENT = {
    'skin_face_seg':  ModelSpec('skin_face_seg', _D / 'b75675e8362047dea1b1f0abff76da11.onnx', 'unity-sentis', 24, (('input0', 3),), (('output', 1),), 'Uni_SDK_Matting_Skin_Face 面部皮肤', 'b75675e8362047dea1b1f0abff76da11'),
    'skin_full_seg':  ModelSpec('skin_full_seg', _D / 'a1d2c60c01b54dbbb0e8ed04652e6511.onnx', 'unity-sentis', 32, (('input0', 3),), (('output', 1),), 'Uni_SDK_Matting_Skin_Full 全身皮肤', 'a1d2c60c01b54dbbb0e8ed04652e6511'),
    'skin_body_seg':  ModelSpec('skin_body_seg', _D / '0d36eb0244f14fa789ef0dec278dd528.onnx', 'unity-sentis', 30, (('input0', 3),), (('output', 1),), 'Uni_SDK_Matting_Skin_Body', '0d36eb0244f14fa789ef0dec278dd528'),
    'skin_neck_seg':  ModelSpec('skin_neck_seg', _D / '55a715b90c3141e8b13e4153bed8c8ac.onnx', 'unity-sentis', 27, (('input0', 3),), (('output', 1),), 'Uni_SDK_Matting_Skin_Neck', '55a715b90c3141e8b13e4153bed8c8ac'),
    'face_seg':       ModelSpec('face_seg', _D / '9bf617349c32467aa8d1b951ab1aec11.onnx', 'unity-sentis', 22, (('input0', 3),), (('output', 1),), 'Uni_SDK_Matting_Face', '9bf617349c32467aa8d1b951ab1aec11'),
    'face_seg_384':   ModelSpec('face_seg_384', _D / 'c55ac167b44c4284894d909153e73c8e.onnx', 'unity-sentis', 23, (('input0', 3),), (('output', 1),), 'Uni_SDK_Matting_Face_384', 'c55ac167b44c4284894d909153e73c8e'),
    'skin_seg_native': ModelSpec('skin_seg_native', NATIVE / 'emb_0x1ba6e60.onnx', 'native-ort', 302, (('x.1', 3),), (('939', 1),), 'XTSkinSegment RegSeg 608² (native, validated)', ''),
    'clothes_seg_native': ModelSpec('clothes_seg_native', NATIVE / 'emb_0x25b738c0.onnx', 'native-ort', 301, (('input_name', 3),), (('output_name', 1),), 'XTClothesSegment RegSeg 512² (native)', ''),
    'bg_seg_native':  ModelSpec('bg_seg_native', NATIVE / 'emb_0x2657b5e0.onnx', 'native-ort', 300, (('images', 3),), (('output0', 1),), 'XTBackgroundSeg RegSeg 608² (native)', ''),
}

# --- Detection / inpaint (native ONNX only) --------------------------------------------------
DETECT = {
    'mole_box':   ModelSpec('mole_box', NATIVE / 'emb_0x6c5b29d.onnx', 'native-ort', 0, (('images', 3),), (('output0', 5),), 'MoleDetector YOLO12n 768² single-class (mole)', ''),
    'mole_cls':   ModelSpec('mole_cls', NATIVE / 'emb_0x1db70879.onnx', 'native-ort', 0, (('images', 3),), (('output', 32),), 'MoleDetector region classifier 1024²→32²', ''),
    'lama_inpaint': ModelSpec('lama_inpaint', NATIVE / 'emb_0x3e586c0.onnx', 'native-ort', 0, (('input', 4),), (('output', 3),), 'AIInpaint LaMa/FFC (RGB+mask → RGB)', ''),
    'body_detector': ModelSpec('body_detector', NATIVE / 'emb_0x626a9fe.onnx', 'native-ort', 0, (('images', 3),), (('output0', 9),), 'BodyboxDetector YOLO', ''),
    'face_detector': ModelSpec('face_detector', NATIVE / '1.encrypted.onnx', 'native-ort', 0, (('input.1', 3),), (('448', 1),), 'FaceRecognizer/retinaface det_10g (buffalo_l identity)', ''),
}

ALL = {**DEEP_RETOUCH, **SEGMENT, **DETECT}


def get(key: str) -> ModelSpec:
    if key not in ALL:
        raise KeyError(f'unknown model key {key!r}; known: {sorted(ALL)}')
    spec = ALL[key]
    if not spec.exists():
        raise FileNotFoundError(f'model file missing for {key!r}: {spec.path}')
    return spec
