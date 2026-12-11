import React from 'react';
import type { BodyFeatureSupport } from '../../types/editor';

function supportReason(feature: BodyFeatureSupport): string {
  const { reason, featureKey } = feature;
  if (/pregnant protection/i.test(reason)) return '已开启孕肚保护。';
  if (/increment requires base/i.test(reason)) return '请先将「AI 塑形」调至 100，再使用正向增强。';
  if (/zero parent disables/i.test(reason)) return '请先调整「长腿」整体强度。';
  if (/active face|active selected|excessive owner/i.test(reason)) return '当前选择的人物不可用，请重新选择人物。';
  if (/feedback fields/i.test(reason)) return '缺少当前人物组合的增强分析结果。';
  if (/new-model|ordinary route/i.test(reason)) return '缺少当前人物的塑形分析结果。';
  if (/orientations differ|directions are opposite/i.test(reason)) return '人物姿态方向不一致。';
  if (/margin/i.test(reason)) return '画面边缘空间不足。';
  if (/cropped|crown/i.test(reason)) return '头顶被裁切或人物边界不清晰。';
  if (/protect|face bbox|hand\/head/i.test(reason)) return '调整区域与面部或手部保护区域重叠。';
  if (/limb protrusion|silhouette is too close to an arm/i.test(reason)) return '手臂与躯干轮廓重叠，无法可靠调整该部位。';
  if (/cross-section misses the anatomical axis|no closed, unambiguous mask cross-section/i.test(reason)) {
    return /neck/i.test(featureKey)
      ? '可见颈部轮廓不足以与头颈位置对应。'
      : '可见轮廓不足以与该部位的姿态位置对应。';
  }
  if (/pose|bone|hip|knee|ankle|calf|segment/i.test(reason)) return '未能可靠识别所需的人体姿态。';
  if (/neck|shoulder|Face106|face landmark|visible head/i.test(reason)) return '未能可靠识别头颈或肩部位置。';
  if (/mask|contour|silhouette|semantics|WholePerson|boundary/i.test(reason)) return '未能可靠识别该部位的轮廓。';
  return '当前姿态或部位的识别信息不足，无法可靠完成此项调整。';
}

export function BodySupportHint({ feature }: { feature?: BodyFeatureSupport }) {
  if (!feature || feature.requestedValue === 0) return null;
  if (feature.status === 'notApplicable') {
    return (
      <p role="status" className="pb-1 text-xs leading-relaxed text-pm-text-2">
        当前照片无法应用：{supportReason(feature)}
      </p>
    );
  }
  if (feature.status === 'inactive' && /zero effective long-leg displacement/i.test(feature.reason)) {
    return (
      <p role="status" className="pb-1 text-xs leading-relaxed text-pm-text-2">
        当前长腿组合的有效强度为 0，请检查「拉大腿」和「拉小腿」的设置。
      </p>
    );
  }
  if (feature.status === 'applied' && /cap|clamp|limit/i.test(feature.reason)) {
    return (
      <p role="status" className="pb-1 text-xs leading-relaxed text-pm-text-2">
        已受限生效：已按安全形变上限限制当前调整幅度。
      </p>
    );
  }
  return null;
}
