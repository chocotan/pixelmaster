import type { PortraitControlDef } from "../portraitSchema";

export const FACE_RESHAPE_TABS: Array<{
  id: 'face' | 'eyes' | 'nose' | 'mouth' | 'eyebrow';
  label: string;
  controls: PortraitControlDef[];
}> = [
  {
    id: 'face',
    label: '脸型',
    controls: [
      { kind: 'slider', key: 'faceFluency', label: 'AI 面部流畅', isAi: true, min: 0, max: 100 },
      { kind: 'slider', key: 'faceSmall', label: '小脸', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'shortFace', label: '短脸', isAi: true, min: -100, max: 100 },
      {
        kind: 'slider',
        key: 'faceSlim',
        label: '瘦脸',
        isAi: true,
        min: -100,
        max: 100,
        subKey: 'faceSlimSplit',
        children: [
          { kind: 'slider', key: 'faceSlimLeft', label: '瘦脸-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'faceSlimRight', label: '瘦脸-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider',
        key: 'vFace',
        label: 'V 脸',
        isAi: true,
        min: -100,
        max: 100,
        subKey: 'vFaceSplit',
        children: [
          { kind: 'slider', key: 'vFaceLeft', label: 'V 脸-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'vFaceRight', label: 'V 脸-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider',
        key: 'temple',
        label: '丰太阳穴',
        isAi: true,
        min: -100,
        max: 100,
        subKey: 'templeSplit',
        children: [
          { kind: 'slider', key: 'templeLeft', label: '太阳穴-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'templeRight', label: '太阳穴-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider',
        key: 'faceWidth',
        label: '脸宽',
        isAi: true,
        min: -100,
        max: 100,
        subKey: 'faceWidthSplit',
        children: [
          { kind: 'slider', key: 'faceWidthLeft', label: '脸宽-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'faceWidthRight', label: '脸宽-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider',
        key: 'quangu',
        label: '颧骨',
        isAi: true,
        min: -100,
        max: 100,
        subKey: 'quanguSplit',
        children: [
          { kind: 'slider', key: 'quanguLeft', label: '颧骨-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'quanguRight', label: '颧骨-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider',
        key: 'hegu',
        label: '下颌',
        isAi: true,
        min: -100,
        max: 100,
        subKey: 'heguSplit',
        children: [
          { kind: 'slider', key: 'heguLeft', label: '下颌-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'heguRight', label: '下颌-右', isAi: true, min: -100, max: 100 },
        ],
      },
      { kind: 'slider', key: 'chinTuck', label: '收下巴', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'chinLen', label: '下巴长短', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'dianxiaba', label: '垫下巴', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'shouxiaba', label: '瘦下巴', isAi: true, min: -100, max: 100 },
      {
        kind: 'slider',
        key: 'chinSharp',
        label: '下巴尖度',
        isAi: true,
        min: -100,
        max: 100,
        subKey: 'chinSharpSplit',
        children: [
          { kind: 'slider', key: 'chinSharpLeft', label: '下巴尖度-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'chinSharpRight', label: '下巴尖度-右', isAi: true, min: -100, max: 100 },
        ],
      },
      { kind: 'slider', key: 'philtrum', label: '人中', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'midFace', label: '中庭', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'lowerFace', label: '下庭', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'hairline', label: '发际线', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'foreheadWidth', label: '额宽', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'foreheadHeight', label: '额高', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'face3dPitch', label: '3D 塑颜-上下', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'face3dYaw', label: '3D 塑颜-左右', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'face3dRoll', label: '3D 塑颜-倾斜', isAi: true, min: -100, max: 100 },
    ],
  },
  {
    id: 'eyes',
    label: '眼睛',
    controls: [
      {
        kind: 'slider', key: 'eyeSize', label: '整体大小', isAi: true, min: -100, max: 100, subKey: 'eyeSizeSplit',
        children: [
          { kind: 'slider', key: 'eyeSizeLeft', label: '整体大小-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'eyeSizeRight', label: '整体大小-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'pupilSize', label: '放大瞳孔', isAi: true, min: 0, max: 100, subKey: 'pupilSizeSplit',
        children: [
          { kind: 'slider', key: 'pupilSizeLeft', label: '放大瞳孔-左', isAi: true, min: 0, max: 100 },
          { kind: 'slider', key: 'pupilSizeRight', label: '放大瞳孔-右', isAi: true, min: 0, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'eyeHeight', label: '眼高', isAi: true, min: -100, max: 100, subKey: 'eyeHeightSplit',
        children: [
          { kind: 'slider', key: 'eyeHeightLeft', label: '眼高-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'eyeHeightRight', label: '眼高-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'eyeWidth', label: '眼宽', isAi: true, min: -100, max: 100, subKey: 'eyeWidthSplit',
        children: [
          { kind: 'slider', key: 'eyeWidthLeft', label: '眼宽-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'eyeWidthRight', label: '眼宽-右', isAi: true, min: -100, max: 100 },
        ],
      },
      { kind: 'slider', key: 'eyeDist', label: '眼距', isAi: true, min: -100, max: 100 },
      {
        kind: 'slider', key: 'eyePos', label: '眼高低', isAi: true, min: -100, max: 100, subKey: 'eyePosSplit',
        children: [
          { kind: 'slider', key: 'eyePosLeft', label: '眼高低-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'eyePosRight', label: '眼高低-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'eyeCornerIn', label: '内眼角', isAi: true, min: -100, max: 100, subKey: 'eyeCornerInSplit',
        children: [
          { kind: 'slider', key: 'eyeCornerInLeft', label: '内眼角-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'eyeCornerInRight', label: '内眼角-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'eyeCornerOut', label: '外眼角', isAi: true, min: -100, max: 100, subKey: 'eyeCornerOutSplit',
        children: [
          { kind: 'slider', key: 'eyeCornerOutLeft', label: '外眼角-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'eyeCornerOutRight', label: '外眼角-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'eyeLidDown', label: '眼睑下至', isAi: true, min: -100, max: 100, subKey: 'eyeLidDownSplit',
        children: [
          { kind: 'slider', key: 'eyeLidDownLeft', label: '眼睑下至-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'eyeLidDownRight', label: '眼睑下至-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'eyeTilt', label: '倾斜', isAi: true, min: -100, max: 100, subKey: 'eyeTiltSplit',
        children: [
          { kind: 'slider', key: 'eyeTiltLeft', label: '倾斜-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'eyeTiltRight', label: '倾斜-右', isAi: true, min: -100, max: 100 },
        ],
      },
    ],
  },
  {
    id: 'nose',
    label: '鼻子',
    controls: [
      { kind: 'slider', key: 'noseSize', label: '大小', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseLen', label: '鼻高', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseWing', label: '鼻翼', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseBridge', label: '鼻梁', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseRoot', label: '瘦山根', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseTip', label: '鼻尖', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseShift', label: '鼻子偏移', isAi: true, min: -100, max: 100 },
    ],
  },
  {
    id: 'mouth',
    label: '嘴巴',
    controls: [
      { kind: 'slider', key: 'mouthSize', label: '大小', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'mouthWidth', label: '嘴宽', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'mouthPos', label: '上下', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'mouthShift', label: '嘴部偏移', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'upperLip', label: '丰上唇', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'lowerLip', label: '丰下唇', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'mouthM', label: 'M 唇', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'mouthTilt', label: '嘴部倾斜', isAi: true, min: -100, max: 100 },
      {
        kind: 'slider',
        key: 'gumReduce',
        label: '露龈调整',
        isAi: true,
        min: 0,
        max: 100,
        subKey: 'gumReduceSplit',
        children: [
          { kind: 'slider', key: 'gumReduceLeft', label: '露龈调整-左', isAi: true, min: 0, max: 100 },
          { kind: 'slider', key: 'gumReduceRight', label: '露龈调整-右', isAi: true, min: 0, max: 100 },
        ],
      },
    ],
  },
  {
    id: 'eyebrow',
    label: '眉毛',
    controls: [
      {
        kind: 'slider', key: 'browThick', label: '粗细', isAi: true, min: -100, max: 100, subKey: 'browThickSplit',
        children: [
          { kind: 'slider', key: 'browThickLeft', label: '粗细-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'browThickRight', label: '粗细-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'browTilt', label: '倾斜', isAi: true, min: -100, max: 100, subKey: 'browTiltSplit',
        children: [
          { kind: 'slider', key: 'browTiltLeft', label: '倾斜-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'browTiltRight', label: '倾斜-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'browHeight', label: '位置', isAi: true, min: -100, max: 100, subKey: 'browHeightSplit',
        children: [
          { kind: 'slider', key: 'browHeightLeft', label: '位置-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'browHeightRight', label: '位置-右', isAi: true, min: -100, max: 100 },
        ],
      },
      { kind: 'slider', key: 'browDist', label: '眉间距', isAi: true, min: -100, max: 100 },
      {
        kind: 'slider', key: 'browShape', label: '眉型', isAi: true, min: -100, max: 100, subKey: 'browShapeSplit',
        children: [
          { kind: 'slider', key: 'browShapeLeft', label: '眉型-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'browShapeRight', label: '眉型-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'browLen', label: '眉头长短', isAi: true, min: -100, max: 100, subKey: 'browLenSplit',
        children: [
          { kind: 'slider', key: 'browLenLeft', label: '眉头长短-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'browLenRight', label: '眉头长短-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'browTail', label: '眉尾长短', isAi: true, min: -100, max: 100, subKey: 'browTailSplit',
        children: [
          { kind: 'slider', key: 'browTailLeft', label: '眉尾长短-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'browTailRight', label: '眉尾长短-右', isAi: true, min: -100, max: 100 },
        ],
      },
    ],
  },
];
