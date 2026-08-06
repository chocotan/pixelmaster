import { invoke } from "@tauri-apps/api/core";
import type {
  CurvePoints,
  LoadProjectResult,
  PhotoMeta,
  ProjectSummary,
  RenderParams,
  SelectResult,
} from "../types";

/** Typed wrappers over Tauri commands — the only place invoke() is called. */

export const importFiles = (paths: string[]) => invoke<PhotoMeta[]>("import_files", { paths });

export const selectPhoto = (index: number) => invoke<SelectResult>("select_photo", { index });

/** JPEG bytes -> caller wraps in a Blob/objectURL (binary IPC, never JSON). */
export const getThumbnail = (path: string) => invoke<ArrayBuffer>("get_thumbnail", { path });

export const renderFrame = (req: RenderParams, width: number, height: number) =>
  invoke<ArrayBuffer>("render_frame", { req, width, height });

export const setCurvePoints = (channel: number, points: CurvePoints) =>
  invoke("set_curve_points", { channel, points });

export const saveProject = (path: string) => invoke("save_project", { path });

export const listProjects = () => invoke<ProjectSummary[]>("list_projects");

export const newProject = (name: string) => invoke<string>("new_project", { name });

export const expandPaths = (paths: string[]) => invoke<string[]>("expand_paths", { paths });

export const setFaceData = (faces: number[][]) => invoke("set_face_data", { faces });

export const deleteFace = (photo: number, face: number) =>
  invoke("delete_face", { photo, face });

export const removePhoto = (index: number) => invoke<LoadProjectResult>("remove_photo", { index });

export const loadProject = (path: string) => invoke<LoadProjectResult>("load_project", { path });

export const exportCurrent = (path: string, quality = 90) =>
  invoke("export_current", { path, quality });

export const startupFile = () => invoke<string | null>("startup_file");
export const startupSet = () => invoke<string | null>("startup_set");
export const startupTab = () => invoke<string | null>("startup_tab");
export const startupExport = () => invoke<string | null>("startup_export");
export const startupSave = () => invoke<string | null>("startup_save");

export const IMAGE_FILTERS = [
  {
    name: "照片",
    extensions: [
      "arw", "ARW", "cr2", "CR2", "cr3", "CR3", "nef", "NEF", "dng", "DNG",
      "orf", "ORF", "raf", "RAF", "rw2", "RW2", "pef", "PEF", "srw", "SRW",
      "jpg", "JPG", "jpeg", "JPEG", "png", "PNG",
      "tif", "TIF", "tiff", "TIFF", "webp", "WEBP",
    ],
  },
  { name: "所有文件", extensions: ["*"] },
];

export const PROJECT_FILTERS = [{ name: "PixelMaster 工程", extensions: ["pmp"] }];
