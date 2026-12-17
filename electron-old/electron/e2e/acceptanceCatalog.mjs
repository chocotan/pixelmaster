import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

export const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
export const acceptanceRoot = path.join(projectRoot, 'ml/qa/ui_preview_performance/20261210_slider_latency_v1/native-v8/acceptance');
const require = createRequire(import.meta.url);
const ts = require('../node_modules/typescript');
export const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
export const acceptanceCatalogSourceSHA = sha256(fs.readFileSync(fileURLToPath(import.meta.url)));
export const featureId = ({ tab, parent, featureKey }) => `${tab}/${parent}/${featureKey}`;
export const pendingStates = () => ({ function: 'pending', visual: 'pending', performance: 'pending' });
const schemaFiles = ['controls', 'portraitSchema', 'facialPresets', 'portrait/shape', 'portrait/skin']
  .map((name) => `electron/src/schema/${name}.ts`);
const uiFiles = [
  'ResetSlider', 'HslGrid', 'CurveEditor', 'CameraProfilePanel', 'inspector/InspectorCommon',
  'inspector/PortraitTab', 'inspector/AdjustTab', 'inspector/AdjustDetailAndEffects',
  'inspector/LocalMaskAdjustPanel', 'inspector/ClothesAndBgTabs',
].map((name) => `electron/src/components/${name}.tsx`);
export function fileIdentity(relative) {
  const bytes = fs.readFileSync(path.join(projectRoot, relative));
  return { path: relative, bytes: bytes.length, sha256: sha256(bytes) };
}
function sourceIdentity(files) {
  const sources = files.map(fileIdentity);
  return { sha256: sha256(JSON.stringify(sources)), sources };
}
function loadSchema(relative) {
  const filename = path.join(projectRoot, relative);
  const js = ts.transpileModule(fs.readFileSync(filename, 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 }, fileName: filename,
  }).outputText;
  const context = { exports: {} };
  vm.runInNewContext(js, context, { filename, timeout: 2000 });
  return context.exports;
}
function literal(attr) {
  if (!attr?.initializer) return undefined;
  const node = ts.isJsxExpression(attr.initializer) ? attr.initializer.expression : attr.initializer;
  if (!node) return undefined;
  if (ts.isStringLiteral(node)) return node.text;
  if (ts.isNumericLiteral(node)) return Number(node.text);
  if (ts.isPrefixUnaryExpression(node) && ts.isNumericLiteral(node.operand)) return -Number(node.operand.text);
  return undefined;
}
function attrs(node) { return new Map(node.attributes.properties.filter(ts.isJsxAttribute).map((a) => [a.name.text, a])); }
function enclosingSection(node) {
  for (let p = node.parent; p; p = p.parent) {
    if (ts.isJsxElement(p) && p.openingElement.tagName.getText() === 'AccordionSection') {
      return literal(attrs(p.openingElement).get('title'));
    }
  }
  return undefined;
}
function jsxSliders(relative, tab, fallbackByKey) {
  const text = fs.readFileSync(path.join(projectRoot, relative), 'utf8');
  const source = ts.createSourceFile(relative, text, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const out = [];
  function visit(node) {
    if ((ts.isJsxSelfClosingElement(node) || ts.isJsxOpeningElement(node)) && ['ResetSlider', 'EditorSwitch'].includes(node.tagName.getText())) {
      const props = attrs(node);
      const featureKey = literal(props.get('field'));
      if (featureKey) {
        const fallback = fallbackByKey.get(featureKey) ?? {};
        out.push({ tab, parent: enclosingSection(node) ?? 'root', featureKey,
          label: literal(props.get('label')) ?? fallback.label ?? featureKey,
          kind: node.tagName.getText() === 'EditorSwitch' ? 'switch' : 'slider',
          min: literal(props.get('min')) ?? fallback.min ?? 0,
          max: literal(props.get('max')) ?? fallback.max ?? 100,
          step: literal(props.get('step')) ?? fallback.step ?? 1,
          defaultValue: literal(props.get('defaultValue')) ?? fallback.defaultValue ?? null,
          source: { path: relative, line: source.getLineAndCharacterOfPosition(node.getStart()).line + 1 },
          defaultExpression: props.get('defaultValue')?.initializer?.getText(),
          prerequisites: [], presence: 'ui_declared_unverified',
        });
      }
    }
    ts.forEachChild(node, visit);
  }
  visit(source);
  return out;
}

export function buildCatalog() {
  const c = loadSchema(schemaFiles[0]);
  const p = { ...loadSchema(schemaFiles[1]), ...loadSchema(schemaFiles[3]), ...loadSchema(schemaFiles[4]) };
  const facial = loadSchema(schemaFiles[2]);
  const entries = [];
  const add = (item) => {
    const entry = { ...item, id: featureId(item), state: pendingStates(), realSampleCount: 0,
      applicability: { status: 'pending', reviewedSamples: [], reason: null, positivePlan: 'Review one suitable local sample and target/protected ROIs before replay.' } };
    assert.ok(!entries.some((existing) => existing.id === entry.id), `Duplicate catalog identity: ${entry.id}`);
    entries.push(entry);
    return entry;
  };
  const presets = { skinPreset: p.SKIN_TONE_PRESETS, hairColorPreset: p.HAIR_COLOR_PRESETS, eyelightPreset: p.EYELIGHT_PRESETS };
  function portrait(controls, section, parent, prerequisites = [], faceTab = null, sourcePath = schemaFiles[1]) {
    for (const ctrl of controls) {
      const isPreset = Boolean(presets[ctrl.kind] || ctrl.kind === 'makeupSwatch');
      const entry = add({ tab: 'portrait', parent, section, faceTab, featureKey: ctrl.key,
        label: ctrl.kind === 'skinPicker' ? '吸管肤色统一' : ctrl.label,
        schemaKind: ctrl.kind, kind: isPreset ? 'preset' : ctrl.kind === 'switch' ? 'switch' : 'slider',
        min: ctrl.min ?? 0, max: ctrl.max ?? 100, step: ctrl.step ?? 1, defaultValue: ctrl.defaultValue ?? 0,
        choices: isPreset ? Array.from(ctrl.swatches ?? presets[ctrl.kind], ({ id, label }) => ({ value: id, label })) : undefined,
        prerequisites, presence: 'ui_declared_unverified', source: { path: sourcePath },
      });
      if (ctrl.children) {
        const activation = { featureKey: ctrl.key, parent, kind: entry.kind, value: isPreset ? 1 : 50 };
        portrait(ctrl.children, section, ctrl.key, [...prerequisites, activation], faceTab, sourcePath);
      }
    }
  }
  for (const section of [...p.PORTRAIT_SECTIONS_TOP, ...p.PORTRAIT_SECTIONS_BOTTOM]) {
    const sourcePath = p.PORTRAIT_SECTIONS_TOP.includes(section) ? schemaFiles[4] : schemaFiles[1];
    for (const group of section.subGroups) portrait(group.controls, section.title, section.id, [], null, sourcePath);
  }
  for (const tab of p.FACE_RESHAPE_TABS) portrait(tab.controls, '面部重塑', `reshape:${tab.id}`, [], tab.id, schemaFiles[3]);
  add({ tab: 'portrait', parent: 'reshape', section: '面部重塑', featureKey: 'facialPreset', label: '脸型预设', kind: 'preset',
    choices: Array.from(facial.FACIAL_PRESETS, ({ id, label }) => ({ value: id, label })), prerequisites: [], presence: 'ui_declared_unverified' });
  add({ tab: 'portrait', parent: 'reshape', section: '面部重塑', featureKey: 'facialPresetStrength', label: '预设程度', kind: 'slider',
    min: 0, max: 100, step: 1, defaultValue: 100,
    prerequisites: [{ featureKey: 'facialPreset', parent: 'reshape', kind: 'preset', value: 1 }], presence: 'ui_declared_unverified' });
  add({ tab: 'portrait', parent: '面部重塑', section: '面部重塑', featureKey: 'symLiquify', label: '对称液化', kind: 'switch',
    min: 0, max: 100, prerequisites: [], presence: 'ui_declared_unverified' });
  const fallback = new Map([...c.ADJUSTMENT_GROUPS.flatMap((g) => g.controls), ...c.LOCAL_CONTROLS].map((ctrl) => [ctrl.id, ctrl]));
  for (const [file, tab] of [
    ['inspector/AdjustTab', 'adjust'], ['inspector/AdjustDetailAndEffects', 'adjust'], ['CameraProfilePanel', 'adjust'], ['inspector/ClothesAndBgTabs', 'clothes'],
  ]) for (const item of jsxSliders(`electron/src/components/${file}.tsx`, tab, fallback)) add({ ...item,
      parent: item.featureKey === 'profileAmount' ? '相机配置文件' : item.parent,
      section: item.featureKey === 'profileAmount' ? '相机配置文件' : item.parent });
  for (const ctrl of c.LOCAL_CONTROLS) add({ tab: 'local', parent: ['ltVibrance', 'ltSaturation'].includes(ctrl.id) ? '颜色' : '影调',
    section: ['ltVibrance', 'ltSaturation'].includes(ctrl.id) ? '颜色' : '影调',
    featureKey: ctrl.id, label: ctrl.label, kind: 'slider', min: ctrl.min, max: ctrl.max, step: ctrl.step,
    defaultValue: ctrl.defaultValue, prerequisites: [], presence: 'ui_declared_unverified' });
  for (const tab of ['adjust', 'local']) {
    for (const sector of c.HSL_SECTORS) for (const [axis, label] of ['色相', '饱和度', '明亮度'].entries()) add({
      tab, parent: 'hsl', section: 'HSL', featureKey: `hsl.${sector.id}.${axis}`, label: `${sector.label}色 · ${label}`,
      kind: 'slider', min: -100, max: 100, step: 1, defaultValue: 0, hslAxis: axis, prerequisites: [], presence: 'ui_declared_unverified',
    });
    for (const [channel, label] of ['RGB', 'R', 'G', 'B'].entries()) add({ tab, parent: 'curves', section: '曲线',
      featureKey: `curves.${channel}`, label: `${label} 曲线黑/白端点及内部点`, kind: 'curve', channel,
      curveCases: ['black_endpoint', 'white_endpoint', 'interior_positive', 'interior_negative'], prerequisites: [], presence: 'ui_declared_unverified' });
  }
  for (const [index, label] of ['阴影', '暗调', '亮调', '高光'].entries()) add({ tab: 'adjust', parent: '曲线', section: '曲线',
    featureKey: `parametricRegions.${index}`, label, kind: 'slider', min: -100, max: 100, step: 1, defaultValue: 0,
    curveTab: 'param', prerequisites: [], presence: 'ui_declared_unverified' });
  // These conditions describe activation, never sample suitability or actual UI availability.
  const activate = (key, prerequisite) => { for (const entry of entries.filter((e) => e.featureKey === key && e.presence !== 'schema_only')) entry.prerequisites.push(prerequisite); };
  for (const [key, preset, parent] of [
    ['skinTonePresetAmount', 'skinTonePreset', 'skin'], ['hairColorAmount', 'hairColorPreset', 'hair'],
    ['makeupThemeAmount', 'makeupTheme', 'makeup'], ['makeupLipAmount', 'makeupLipColor', 'makeup'],
    ['makeupBlushAmount', 'makeupBlushColor', 'makeup'], ['makeupContactAmount', 'makeupContactPreset', 'makeup'],
  ]) activate(key, { featureKey: preset, parent, kind: 'preset', value: 1 });
  for (const [key, master, value, parent] of [
    ['sharpenRadius', 'sharpen', 50, '细节'], ['sharpenDetail', 'sharpen', 50, '细节'], ['sharpenMasking', 'sharpen', 50, '细节'],
    ['grainSize', 'grainAmount', 50, '颗粒'], ['grainRoughness', 'grainAmount', 50, '颗粒'],
    ...['vignetteMid', 'vignetteFeather', 'vignetteRoundness', 'vignetteHighlights'].map((key) => [key, 'vignette', 50, '暗角']),
  ]) activate(key, { featureKey: master, parent, kind: 'slider', value });
  activate('hdrMaxEv', { featureKey: 'hdrEnabled', parent: '影调', kind: 'switch', value: 100 });
  for (const entry of entries) {
    if (['kelvin', 'aiDenoiseAmount'].includes(entry.featureKey)) entry.sampleCondition = 'RAW metadata / native RAW readiness required; record non-RAW absence and positive RAW plan.';
    if (entry.featureKey === 'temperature') entry.sampleCondition = 'Visible when no RAW as-shot white balance and kelvin=0; review non-RAW sample.';
  }
  const liveKeys = new Set(entries.map((e) => e.featureKey));
  for (const [tab, groups] of [['adjust', c.ADJUSTMENT_GROUPS], ['portrait', c.PORTRAIT_GROUPS]]) {
    for (const group of groups) for (const ctrl of group.controls) if (!liveKeys.has(ctrl.id)) {
      add({ tab, parent: `schema:${group.id}`, section: group.title, featureKey: ctrl.id, label: ctrl.label, kind: 'slider',
        min: ctrl.min, max: ctrl.max, step: ctrl.step, defaultValue: ctrl.defaultValue, prerequisites: [], presence: 'schema_only',
        note: 'Schema entry; runtime discovery must establish visibility. This does not decide implementation capability.' });
      liveKeys.add(ctrl.id);
    }
  }
  return { formatVersion: 1, schemaIdentity: sourceIdentity(schemaFiles), uiSourceIdentity: sourceIdentity(uiFiles),
    artifactIdentity: null, generatedAt: new Date().toISOString(), realSampleCount: 0,
    states: pendingStates(), contract: { nonModelNativeMs: { operator: '<', value: 5 },
      modelNonInferenceMs: { operator: '<', value: 10, intent: '尽量 / target, report violations separately' },
      samplePolicy: 'One reviewed applicable sample per control and signed value first; extra samples for key algorithms. No invented image/repeat quota.',
      performance: 'Independent replay, fresh process cold observation then labelled warm repetitions. Missing ORT/non-ORT/UI/queue/transfer/presentation metrics stay pending.',
      visual: 'Manual inspection only; pixel changes cannot pass visual acceptance.' }, entries };
}

export function plannedCases(entry) {
  if (entry.kind === 'curve') return entry.curveCases.map((name) => ({ name, value: name }));
  if (entry.kind === 'preset') return entry.choices.map((choice) => ({ name: `preset-${choice.value}`, value: choice.value }));
  if (entry.kind === 'switch') return [{ name: 'off', value: 0 }, { name: 'on', value: 100 }];
  const values = entry.min < 0 ? [-Math.min(50, Math.abs(entry.min)), entry.min, 0, Math.min(50, entry.max), entry.max]
    : [entry.min, entry.min + (entry.max - entry.min) / 2, entry.max];
  return [...new Set(values.map((v) => Number((Math.round(v / entry.step) * entry.step).toFixed(8))))]
    .map((value) => ({ name: `value-${value}`, value }));
}

// scopeIds: optional Set of entry ids under test. Unscoped controls are not required to render, but every
// rendered control must still be a known catalog entry, and every scoped control must render.
export function validateDiscovery(catalog, observations, absent = {}, scopeIds = null) {
  const expected = new Map(catalog.entries.filter((e) => e.presence !== 'schema_only' && (!scopeIds || scopeIds.has(e.id))).map((e) => [e.id, e]));
  const observed = new Set(observations.map(featureId));
  const unknown = [...observed].filter((id) => !catalog.entries.some((e) => e.id === id));
  const missing = [...expected.keys()].filter((id) => !observed.has(id));
  const unjustifiedMissing = missing.filter((id) => !absent[id]?.reason || !absent[id]?.positivePlan);
  const result = { observed: observed.size, expected: expected.size, scoped: Boolean(scopeIds), missing, unknown, unjustifiedMissing,
    schemaOnly: catalog.entries.filter((e) => e.presence === 'schema_only').map((e) => e.id), absent };
  assert.equal(unknown.length, 0, `Rendered controls absent from catalog: ${unknown.join(', ')}`);
  assert.equal(unjustifiedMissing.length, 0, `Catalog controls never rendered (reason + positivePlan required): ${unjustifiedMissing.join(', ')}`);
  return result;
}
export function catalogMarkdown(catalog) {
  const counts = {};
  for (const e of catalog.entries) { const key = `${e.tab}/${e.presence}`; counts[key] = (counts[key] ?? 0) + 1; }
  return `# 逐控件验收目录\n\nSchema SHA-256: \`${catalog.schemaIdentity.sha256}\`\n\n待测 artifactIdentity: ${catalog.artifactIdentity ? '已记录在 JSON' : 'pending（与 schema 身份分开；在启动前冻结构建与模型配置身份）'}。真实适用样本：${catalog.realSampleCount}。\n\n功能 / 视觉 / 性能均为 pending。UI 声明不是实际呈现证据；schema_only 不代表功能不存在。数据只能使用已存在本地材料，来源与授权未由此脚本验证。\n\n${Object.entries(counts).map(([key, count]) => `- ${key}: ${count}`).join('\n')}\n\n性能合同：非模型 Native <5ms；模型路径 non-inference 尽量 <10ms；独立统计 cold/warm、ORT/non-ORT、UI、排队、传输、呈现及 P50/P95/max/count，缺测不能记零或判通过。首次先验证一个经审图适用样本的每个正负值，再按算法需要加样本。\n\n| ID（tab / parent / featureKey） | 控件 | 类型 | 测试值 / 案例 | 条件 | 功能 | 视觉 | 性能 |\n| --- | --- | --- | --- | --- | --- | --- | --- |\n${catalog.entries.map((e) => `| ${e.id} | ${e.label} | ${e.kind}${e.presence === 'schema_only' ? ' (schema_only)' : ''} | ${plannedCases(e).map((c) => c.value).join(', ')} | ${(e.prerequisites ?? []).map((p) => `${p.featureKey}=${p.value}`).join('; ')} | pending | pending | pending |`).join('\n')}\n`;
}
export function writeCatalog(outputDir = acceptanceRoot) {
  fs.mkdirSync(outputDir, { recursive: true });
  const catalog = buildCatalog();
  fs.writeFileSync(path.join(outputDir, 'catalog.json'), JSON.stringify(catalog, null, 2) + '\n');
  fs.writeFileSync(path.join(outputDir, 'catalog.md'), catalogMarkdown(catalog));
  return catalog;
}
