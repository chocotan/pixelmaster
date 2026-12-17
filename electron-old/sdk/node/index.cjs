'use strict';
const path = require('node:path');

class PixelMaster {
  static async create(options = {}) {
    const { nativeAddonPath, ...config } = options;
    // The native bridge inherits desktop cache defaults when this key is absent.
    config.cacheDir ??= null;
    const addon = require(nativeAddonPath ? path.resolve(nativeAddonPath) : path.join(__dirname, 'native/pm_napi.node'));
    return new PixelMaster(addon, config);
  }
  constructor(addon, config) {
    this.addon = addon;
    this.config = config;
    this.photos = new Set();
    this.closed = false;
  }
  get version() { return this.addon.sdkVersion(); }
  async capabilities() {
    this.assertOpen();
    const bridge = new this.addon.PixelMasterBridge(JSON.stringify(this.config));
    try { return JSON.parse(await bridge.capabilitiesJson()); }
    finally { await bridge.close(); }
  }
  assertOpen() { if (this.closed) throw new Error('PixelMaster SDK is closed'); }
  async open(file) {
    this.assertOpen();
    const bridge = new this.addon.PixelMasterBridge(JSON.stringify(this.config));
    try {
      const info = await bridge.loadPhoto(path.resolve(file));
      if (this.closed) throw new Error('SDK closed while opening photo');
      const photo = new Photo(this, bridge, info);
      this.photos.add(photo);
      return photo;
    } catch (error) { await bridge.close(); throw error; }
  }
  async close() {
    if (this.closed) return;
    this.closed = true;
    await Promise.all([...this.photos].map((photo) => photo.close()));
  }
}

class Photo {
  constructor(owner, bridge, info) {
    this.owner = owner;
    this.bridge = bridge;
    this.info = info;
    this.recipe = JSON.parse(owner.addon.defaultRecipeJson());
    this.closed = false;
  }
  assertOpen() { if (this.closed || this.owner.closed) throw new Error('SDK photo is closed'); }
  async capabilities() {
    this.assertOpen();
    return JSON.parse(await this.bridge.capabilitiesJson());
  }
  async revisionSnapshot() {
    this.assertOpen();
    if (typeof this.bridge.revisionSnapshotJson !== 'function') throw new Error('Revision snapshots are unsupported by this native addon');
    return JSON.parse(await this.bridge.revisionSnapshotJson());
  }
  cancellationState() {
    this.assertOpen();
    if (typeof this.bridge.cancellationState !== 'function') throw new Error('Cancellation state is unsupported by this native addon');
    return this.bridge.cancellationState();
  }
  /** Error-first native callback; replacing/clearing it retains no wrapper listener. */
  onProgress(callback) {
    this.assertOpen();
    if (callback !== null && typeof callback !== 'function') throw new TypeError('Progress callback must be a function or null');
    if (typeof this.bridge.setProgressCallback !== 'function') throw new Error('Progress callbacks are unsupported by this native addon');
    this.bridge.setProgressCallback(callback);
  }
  async analyze(options = {}) {
    this.assertOpen();
    const result = await this.bridge.analyzeCurrentPhoto(Boolean(options.force));
    this.info.aiAnalysis = result;
    return result;
  }
  setAdjustments(params) {
    this.assertOpen();
    this.recipe.params = { ...this.recipe.params, ...structuredClone(params) };
  }
  setRecipe(recipe) {
    this.assertOpen();
    // Native Session validates versions, curve bounds and parameter contracts.
    this.recipe = { ...JSON.parse(this.owner.addon.defaultRecipeJson()), ...structuredClone(recipe) };
  }
  getRecipe() { this.assertOpen(); return structuredClone(this.recipe); }
  async renderPreview(options = {}) {
    this.assertOpen();
    return this.bridge.renderRecipe(JSON.stringify(this.recipe), JSON.stringify(options));
  }
  async renderRegion({ x, y, width, height, neutralCompare = false }) {
    this.assertOpen();
    return this.bridge.renderRecipeRegion(JSON.stringify(this.recipe), x, y, width, height, neutralCompare);
  }
  async export(options) {
    this.assertOpen();
    const ext = path.extname(options.path).slice(1).toLowerCase();
    const format = options.format || ({jpg:'jpg',jpeg:'jpg',png:'png',tif:'tiff',tiff:'tiff',exr:'exr'})[ext];
    if (!format) throw new Error('Specify export format jpg, png, tiff or exr');
    return this.bridge.exportRecipe(JSON.stringify(this.recipe), JSON.stringify({path:path.resolve(options.path),format,quality:options.quality ?? 95}));
  }
  async applyCustomMasks(document, crop) {
    this.assertOpen();
    return this.bridge.applyCustomMasks(JSON.stringify(document), crop ? JSON.stringify(crop) : null);
  }
  async applyRemoveOperation(operation) {
    this.assertOpen();
    return this.bridge.applyRemoveOperation(JSON.stringify(operation));
  }
  cancel() { this.assertOpen(); this.bridge.cancel(); }
  resetCancellation() { this.assertOpen(); this.bridge.resetCancellation(); }
  async close() {
    if (this.closed) return;
    this.closed = true;
    try {
      if (typeof this.bridge.setProgressCallback === 'function') this.bridge.setProgressCallback(null);
    } finally {
      try { await this.bridge.close(); }
      finally { this.owner.photos.delete(this); }
    }
  }
}
module.exports = { PixelMaster };
