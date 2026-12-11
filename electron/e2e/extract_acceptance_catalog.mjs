import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { acceptanceRoot, buildCatalog, catalogMarkdown, plannedCases, projectRoot, sha256 } from './acceptanceCatalog.mjs';
import { runAcceptanceAsyncChecks, runAcceptanceSelfChecks } from './acceptanceProfile.selftest.mjs';

const args = process.argv.slice(2);
assert.ok(args.every((arg) => ['--check', '--self-test'].includes(arg)), 'Usage: node electron/e2e/extract_acceptance_catalog.mjs [--check] [--self-test]');
if (args.includes('--self-test')) {
  const result = runAcceptanceSelfChecks(); await runAcceptanceAsyncChecks(); console.log(JSON.stringify(result, null, 2));
}
const catalog = buildCatalog();
fs.mkdirSync(acceptanceRoot, { recursive: true });
const filename = path.join(acceptanceRoot, 'catalog.json');
if (args.includes('--check')) {
  const saved = JSON.parse(fs.readFileSync(filename, 'utf8'));
  const stable = ({ generatedAt, ...value }) => value;
  assert.deepEqual(stable(saved), stable(JSON.parse(JSON.stringify(catalog))), 'Saved acceptance catalog is stale; regenerate from current schema/UI declarations');
  console.log(JSON.stringify({ ok: true, schemaSha256: catalog.schemaIdentity.sha256, entries: catalog.entries.length, realSampleCount: 0 }));
} else {
  fs.writeFileSync(filename, JSON.stringify(catalog, null, 2) + '\n');
  fs.writeFileSync(path.join(acceptanceRoot, 'catalog.md'), catalogMarkdown(catalog));
  const templatePath = path.join(acceptanceRoot, 'sample-review.template.json');
  if (!fs.existsSync(templatePath)) {
    const nativeRoot = path.dirname(acceptanceRoot);
    const preparedPath = path.join(nativeRoot, 'prepared-inputs.json');
    const prepared = fs.existsSync(preparedPath) ? JSON.parse(fs.readFileSync(preparedPath, 'utf8')) : { photos: [] };
    const candidates = prepared.photos.map((photo) => ({ path: path.relative(projectRoot, path.join(nativeRoot, 'fixtures', photo.name)),
      declaredSha256: photo.sha256, suitability: 'pending_manual_image_review', source: 'Existing local QA fixture; permission/source authenticity not verified by this extractor' }));
    const manifest = { formatVersion: 1, schemaSha256: catalog.schemaIdentity.sha256,
      note: 'Copy this template to sample-review.json and review real images. Candidates are NOT applicable samples. ROIs use committed viewport RGBA pixels; expected recipe paths and bounded semantic assertions must be filled per value. Never publish private fixture manifests.',
      realSampleCount: 0, candidates, samples: [], absent: {}, features: Object.fromEntries(catalog.entries.filter((entry) => entry.presence !== 'schema_only').map((entry) => [entry.id, {
        applicable: null, sampleId: null, targetRoi: null, protectedRois: [], protectionReason: null, roiZoom: 4,
        reason: null, positivePlan: 'Manually inspect a suitable existing local image; review target/protected regions and expected behavior for each signed value.',
        assertions: Object.fromEntries(plannedCases(entry).map((test) => [test.name, { semanticExpectation: null, recipe: null,
          minTargetMean: null, maxTargetMean: null, maxProtectedMean: null, maxProtectedPixel: null, maxAlphaChange: 0 }])),
      }])) };
    fs.writeFileSync(templatePath, JSON.stringify(manifest, null, 2) + '\n');
  }
  console.log(JSON.stringify({ ok: true, directory: acceptanceRoot, entries: catalog.entries.length, schemaSha256: catalog.schemaIdentity.sha256,
    catalogSha256: sha256(fs.readFileSync(filename)), realSampleCount: 0 }, null, 2));
}
