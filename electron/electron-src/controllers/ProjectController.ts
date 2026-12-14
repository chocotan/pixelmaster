import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import type { NativeAddon } from '../nativeBridge';
import type { NativeBridge, WithBridgeReset } from './ControllerPorts';

type ProjectAddon = Pick<NativeAddon,
  'ProjectFileIo' | 'listDcpProfiles' | 'listDcpProfileDirs' | 'addDcpProfileDir' | 'removeDcpProfileDir' |
  'importDcpProfileFiles' | 'listProjectsSummary' | 'createProjectFile' | 'loadProjectJson' |
  'saveProjectJson' | 'appendPhotosToProject' | 'renameProjectFile' | 'deleteProjectFile' |
  'listPresetsAll' | 'savePresetFile' | 'applyPresetFile' | 'deletePresetFile'>;
export interface ProjectControllerPorts {
  getAddon: () => ProjectAddon;
  withBridgeReset: WithBridgeReset<Pick<NativeBridge, 'setDcpProfile'>>;
}

export class ProjectController {
  private io?: InstanceType<NonNullable<ProjectAddon['ProjectFileIo']>>;

  constructor(private readonly ports: ProjectControllerPorts) {}

  private get files() {
    if (this.io) return this.io;
    const addon = this.ports.getAddon();
    if (!addon.ProjectFileIo) return addon;
    const io = new addon.ProjectFileIo();
    // app.exit() cannot wait on JS promises. The native queue completes without the JS loop.
    process.once('exit', () => io.drainWrites());
    this.io = io;
    return io;
  }

  listProfiles(cameraMake: string | null, cameraModel: string | null) {
    return this.files.listDcpProfiles(cameraMake ?? null, cameraModel ?? null);
  }

  profileDirs() { return this.files.listDcpProfileDirs(); }
  addProfileDir(dir: string) { return this.files.addDcpProfileDir(dir); }
  removeProfileDir(dir: string) { return this.files.removeDcpProfileDir(dir); }
  importProfileFiles(paths: string[]) { return this.files.importDcpProfileFiles(paths); }

  setDcp(dcpPath: string | null, amount: number) {
    return this.ports.withBridgeReset((b) => b.setDcpProfile(dcpPath ?? null, amount));
  }

  async getDcpEvidence(dcpPath: string): Promise<string | null> {
    if (!dcpPath || !dcpPath.trim()) return null;
    try {
      const [stat, content] = await Promise.all([fs.stat(dcpPath), fs.readFile(dcpPath)]);
      const digest = crypto.createHash('sha256').update(content).digest('hex');
      return `${digest}:${stat.size}:${Math.trunc(stat.mtimeMs)}`;
    } catch {
      return null;
    }
  }

  listProjects() { return this.files.listProjectsSummary(); }
  createProject(name: string) { return this.files.createProjectFile(name); }
  loadProject(p: string) { return this.files.loadProjectJson(p); }
  saveProject(p: string, json: string) { return this.files.saveProjectJson(p, json); }
  appendPhotos(p: string, photos: string[]) { return this.files.appendPhotosToProject(p, photos); }
  renameProject(p: string, name: string) { return this.files.renameProjectFile(p, name); }
  deleteProject(p: string) { return this.files.deleteProjectFile(p); }
  listPresets() { return this.files.listPresetsAll(); }
  savePreset(name: string, pJson: string, cJson: string | null) { return this.files.savePresetFile(name, pJson, cJson); }
  applyPreset(presetPath: string, currentParamsJson: string) { return this.files.applyPresetFile(presetPath, currentParamsJson); }
  deletePreset(presetPath: string) { return this.files.deletePresetFile(presetPath); }
}
