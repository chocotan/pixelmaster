const { PixelMaster } = require('..');
const path = require('node:path');
const fs = require('node:fs');
(async () => {
  const [configFile, input, output] = process.argv.slice(2);
  if (!configFile || !input || !output) throw new Error('Usage: node render.cjs SDK_CONFIG.json INPUT OUTPUT.jpg');
  const config = JSON.parse(fs.readFileSync(configFile, 'utf8'));
  for (const key of ['runtimeDir','workerPath','modelsDir','cacheDir','ortLibrary','nativeAddonPath']) {
    if (config[key]) config[key] = path.resolve(path.dirname(configFile), config[key]);
  }
  const sdk = await PixelMaster.create(config);
  try {
    const photo = await sdk.open(input);
    if (config.modelsDir) await photo.analyze();
    photo.setAdjustments({ exposure: 0.2 });
    console.log(await photo.export({ path: output, quality: 95 }));
  } finally { await sdk.close(); }
})().catch((error) => { console.error(error); process.exitCode = 1; });
