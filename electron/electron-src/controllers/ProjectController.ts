import type { NativeAddon } from '../nativeBridge';
import type { NativeBridge, WithBridgeReset } from './ControllerPorts';

type ProjectAddon = Pick<NativeAddon,
  'listDcpProfiles' | 'listDcpProfileDirs' | 'addDcpProfileDir' | 'removeDcpProfileDir' |
  'importDcpProfileFiles' | 'listProjectsSummary' | 'createProjectFile' | 'loadProjectJson' |
  'saveProjectJson' | 'appendPhotosToProject' | 'renameProjectFile' | 'deleteProjectFile' |
  'listPresetsAll' | 'savePresetFile' | 'applyPresetFile' | 'deletePresetFile'>;
export interface ProjectControllerPorts {
  getAddon: () => ProjectAddon;
  withBridgeReset: WithBridgeReset<Pick<NativeBridge, 'setDcpProfile'>>;
}

export class ProjectController {
  constructor(private readonly ports: ProjectControllerPorts) {}

  listProfiles(cameraMake: string | null, cameraModel: string | null) {
    return this.ports.getAddon().listDcpProfiles(cameraMake ?? null, cameraModel ?? null);
  }

  profileDirs() { return this.ports.getAddon().listDcpProfileDirs(); }
  addProfileDir(dir: string) { return this.ports.getAddon().addDcpProfileDir(dir); }
  removeProfileDir(dir: string) { return this.ports.getAddon().removeDcpProfileDir(dir); }
  importProfileFiles(paths: string[]) { return this.ports.getAddon().importDcpProfileFiles(paths); }

  setDcp(dcpPath: string | null, amount: number) {
    return this.ports.withBridgeReset((b) => b.setDcpProfile(dcpPath ?? null, amount));
  }

  listProjects() { return this.ports.getAddon().listProjectsSummary(); }
  createProject(name: string) { return this.ports.getAddon().createProjectFile(name); }
  loadProject(p: string) { return this.ports.getAddon().loadProjectJson(p); }
  saveProject(p: string, json: string) { return this.ports.getAddon().saveProjectJson(p, json); }
  appendPhotos(p: string, photos: string[]) { return this.ports.getAddon().appendPhotosToProject(p, photos); }
  renameProject(p: string, name: string) { return this.ports.getAddon().renameProjectFile(p, name); }
  deleteProject(p: string) { return this.ports.getAddon().deleteProjectFile(p); }
  listPresets() { return this.ports.getAddon().listPresetsAll(); }
  savePreset(name: string, pJson: string, cJson: string | null) { return this.ports.getAddon().savePresetFile(name, pJson, cJson); }
  applyPreset(presetPath: string, currentParamsJson: string) { return this.ports.getAddon().applyPresetFile(presetPath, currentParamsJson); }
  deletePreset(presetPath: string) { return this.ports.getAddon().deletePresetFile(presetPath); }
}
