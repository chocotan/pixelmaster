import { invoke } from "@tauri-apps/api/core";
import type {
  CurvePoints,
  DeleteFaceResult,
  InpaintRequest,
  InpaintSummary,
  LoadProjectResult,
  PhotoMeta,
  ProjectSummary,
  RenderParams,
  RendererStatus,
  SourceRgbStatistics,
  SelectPhotoOutcome,
} from "../types";

/** Typed wrappers over Tauri commands — the only place invoke() is called. */

export const importFiles = (paths: string[]) => invoke<PhotoMeta[]>("import_files", { paths });

export const selectPhoto = (index: number, expectedPhotoPath: string) =>
  invoke<SelectPhotoOutcome>("select_photo", { index, expectedPhotoPath });

/** JPEG bytes -> caller wraps in a Blob/objectURL (binary IPC, never JSON). */
export const getThumbnail = (path: string) => invoke<ArrayBuffer>("get_thumbnail", { path });

export const renderFrame = (
  req: RenderParams,
  width: number,
  height: number,
  photoPath: string,
  persistParams: boolean,
  activeInstanceId: string | null,
) =>
  invoke<ArrayBuffer>("render_frame", {
    req,
    width,
    height,
    photoPath,
    persistParams,
    activeInstanceId,
  });

export const sourceRgbStatistics = (
  photoPath: string,
  sourceKey: string,
  point: { x: number; y: number } | null,
) =>
  invoke<SourceRgbStatistics>("source_rgb_statistics", {
    photoPath,
    sourceKey,
    x: point ? Math.round(point.x) : null,
    y: point ? Math.round(point.y) : null,
  });

export const rendererStatus = () => invoke<RendererStatus>("renderer_status");

export const retryRenderer = (expectedIndex: number, expectedPhotoPath: string) =>
  invoke<RendererStatus>("retry_renderer", { expectedIndex, expectedPhotoPath });

export const setCurvePoints = (channel: number, points: CurvePoints, photoPath: string) =>
  invoke("set_curve_points", { channel, points, photoPath });

export const saveProject = (
  path: string,
  currentIndex: number | null,
  photoPath: string | null,
  activeInstanceId: string | null,
  params: RenderParams | null,
  curves: CurvePoints[] | null,
) => invoke("save_project", { path, currentIndex, photoPath, activeInstanceId, params, curves });

export const listProjects = () => invoke<ProjectSummary[]>("list_projects");

export const newProject = (name: string) => invoke<string>("new_project", { name });

export const expandPaths = (paths: string[]) => invoke<string[]>("expand_paths", { paths });

export const confirmRegionAnalysisEvent = (
  index: number,
  photoPath: string,
  sourceKey: string,
  revision: number,
) =>
  invoke<boolean>("confirm_region_analysis_event", {
    index,
    photoPath,
    sourceKey,
    revision,
  });

export const deleteFace = (
  photo: number,
  face: number,
  photoPath: string,
  expectedRevision: number,
  expectedInstanceId: string | null,
) =>
  invoke<DeleteFaceResult>("delete_face", {
    photo,
    face,
    photoPath,
    expectedRevision,
    expectedInstanceId,
  });

export const removePhoto = (index: number, expectedPhotoPath: string) =>
  invoke<LoadProjectResult>("remove_photo", { index, expectedPhotoPath });

export const loadProject = (path: string) => invoke<LoadProjectResult>("load_project", { path });

export const inpaintPrepare = (request: InpaintRequest) =>
  invoke<InpaintSummary>("inpaint_prepare", { request });

export const inpaintList = (photoPath: string) =>
  invoke<InpaintSummary[]>("inpaint_list", { photoPath });

export const inpaintRemove = (photoPath: string, id: string) =>
  invoke<InpaintSummary[]>("inpaint_remove", { photoPath, id });

export const inpaintClear = (photoPath: string) => invoke("inpaint_clear", { photoPath });

export const exportCurrent = (
  path: string,
  quality: number,
  photoPath: string,
  req: RenderParams,
  activeInstanceId: string | null,
) => invoke("export_current", { path, quality, photoPath, req, activeInstanceId });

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
