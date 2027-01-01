//! User and built-in favorites, library updates, file dialogs and persistence.
use super::{
    is_en, tr, tr_str, BuiltinPreset, Desktop, EditPreset, PhotoEntry, PresetEntry, PresetGroups,
    PresetUiState,
};
use anyhow::{ensure, Result};
use pm_engine::presets;
use rfd::FileDialog;
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

impl PresetUiState {
    pub(super) fn ensure_builtin_favorites(&mut self) -> &mut BTreeSet<String> {
        self.builtin_favorites
            .get_or_insert_with(load_builtin_favorites)
    }
}

fn builtin_favorites_path() -> PathBuf {
    presets::directory().join(".builtin-favorites.json")
}

fn load_builtin_favorites() -> BTreeSet<String> {
    fs::read(builtin_favorites_path())
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

fn save_builtin_favorites(set: &BTreeSet<String>) {
    let path = builtin_favorites_path();
    let Some(parent) = path.parent() else { return };
    if fs::create_dir_all(parent).is_err() {
        return;
    }
    if let Ok(bytes) = serde_json::to_vec_pretty(set) {
        let tmp = parent.join(format!(".builtin-favorites-{}.tmp", std::process::id()));
        if fs::write(&tmp, &bytes).is_ok() {
            let _ = fs::rename(&tmp, &path);
        }
    }
}

impl Desktop {
    pub(in crate::app) fn reload_presets(&mut self) {
        self.workspace.delete_preset = None;
        self.workspace.presets = None;
        if self.photo().is_none() {
            return;
        }
        match presets::list_with_diagnostics() {
            Ok((list, _skipped)) => self.workspace.presets = Some(list),
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Failed to load presets · {err:#}")
                } else {
                    format!("读取预设失败 · {err:#}")
                });
            }
        }
    }

    pub(super) fn reload_presets_with_ctx(&mut self, ctx: &egui::Context) {
        self.workspace.delete_preset = None;
        self.workspace.presets = None;
        if self.photo().is_none() {
            return;
        }
        let handle = PresetUiState::handle(ctx);
        match presets::list_with_diagnostics() {
            Ok((list, skipped)) => {
                self.workspace.presets = Some(list);
                if let Ok(mut st) = handle.lock() {
                    st.skipped_corrupt = skipped;
                }
            }
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Failed to load presets · {err:#}")
                } else {
                    format!("读取预设失败 · {err:#}")
                });
            }
        }
    }

    pub(super) fn toggle_favorite(&mut self, ctx: &egui::Context, entry: PresetEntry) {
        let handle = PresetUiState::handle(ctx);
        match entry {
            PresetEntry::Builtin(b) => {
                if let Ok(mut st) = handle.lock() {
                    let favs = st.ensure_builtin_favorites();
                    if !favs.remove(b.id) {
                        favs.insert(b.id.to_owned());
                    }
                    save_builtin_favorites(favs);
                }
            }
            PresetEntry::User { path, mut preset } => {
                preset.favorite = !preset.favorite;
                match preset.save(&path) {
                    Ok(()) => self.reload_presets_with_ctx(ctx),
                    Err(err) => {
                        self.error = Some(if is_en() {
                            format!("Failed to update favorite · {err:#}")
                        } else {
                            format!("更新收藏状态失败 · {err:#}")
                        });
                    }
                }
            }
        }
    }

    pub(super) fn update_user_preset_from_current(
        &mut self,
        ctx: &egui::Context,
        path: &Path,
        existing: &EditPreset,
    ) {
        self.restore_hover_preview_if_needed(ctx, true);
        let Some(photo) = self.photo().cloned() else {
            return;
        };
        let groups = {
            let g = existing.groups();
            if g.is_empty() {
                PresetGroups::DEFAULT_COLOR
            } else {
                g
            }
        };
        match EditPreset::capture_modular(
            existing.name.clone(),
            existing.category.clone(),
            photo.params,
            photo.curves.clone(),
            groups,
        ) {
            Ok(updated) => {
                let mut updated = updated.for_source(self.photo_is_raw());
                updated.favorite = existing.favorite;
                match updated.save(path) {
                    Ok(()) => {
                        self.notify(if is_en() {
                            format!("Updated preset \"{}\" from current photo", updated.name)
                        } else {
                            format!("已用当前参数更新预设「{}」", updated.name)
                        });
                        self.reload_presets_with_ctx(ctx);
                    }
                    Err(err) => {
                        self.error = Some(if is_en() {
                            format!("Failed to update preset · {err:#}")
                        } else {
                            format!("更新预设失败 · {err:#}")
                        });
                    }
                }
            }
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Failed to capture current settings · {err:#}")
                } else {
                    format!("捕获当前参数失败 · {err:#}")
                });
            }
        }
    }

    pub(super) fn import_presets_dialog(&mut self, ctx: &egui::Context) {
        self.restore_hover_preview_if_needed(ctx, true);
        let Some(paths) = FileDialog::new()
            .set_title(tr("导入预设文件"))
            .add_filter(
                tr("预设文件 (.pmpreset / Lightroom .xmp)"),
                &["pmpreset", "xmp"],
            )
            .pick_files()
        else {
            return;
        };
        let mut imported = 0usize;
        let mut warn_count = 0usize;
        let mut first_warn: Option<String> = None;
        let mut failed = Vec::new();
        for src in paths {
            match presets::import_file_with_warnings(&src) {
                Ok((_, _, warnings)) => {
                    imported += 1;
                    if !warnings.is_empty() {
                        warn_count += warnings.len();
                        if first_warn.is_none() {
                            first_warn = warnings.into_iter().next();
                        }
                    }
                }
                Err(err) => failed.push(format!(
                    "{}: {err:#}",
                    src.file_name().unwrap_or_default().to_string_lossy()
                )),
            }
        }
        if imported > 0 {
            self.reload_presets_with_ctx(ctx);
            self.notify(if is_en() {
                if warn_count > 0 {
                    format!(
                        "Imported {imported} preset(s) · {warn_count} XMP compatibility note(s)"
                    )
                } else {
                    format!("Imported {imported} preset(s)")
                }
            } else if warn_count > 0 {
                format!(
                    "已导入 {imported} 个预设 · {warn_count} 条 XMP 兼容提示{}",
                    first_warn
                        .as_deref()
                        .map(|w| format!("（{w}）"))
                        .unwrap_or_default()
                )
            } else {
                format!("已导入 {imported} 个预设")
            });
        }
        if !failed.is_empty() {
            self.error = Some(if is_en() {
                format!(
                    "Failed to import {} preset(s) · {}",
                    failed.len(),
                    failed[0]
                )
            } else {
                format!("部分预设导入失败（{} 个）· {}", failed.len(), failed[0])
            });
        }
    }

    pub(super) fn export_preset_dialog(&mut self, preset: &EditPreset) {
        let default_name = format!("{}.pmpreset", preset.name.trim());
        let Some(mut dst) = FileDialog::new()
            .set_title(tr("导出预设文件"))
            .set_file_name(&default_name)
            .add_filter(tr("PixelMaster 预设"), &["pmpreset"])
            .save_file()
        else {
            return;
        };
        if dst.extension().is_none() {
            dst.set_extension("pmpreset");
        }
        match presets::export_file(preset, &dst) {
            Ok(()) => self.notify(if is_en() {
                format!("Exported preset \"{}\"", tr_str(&preset.name))
            } else {
                format!("已导出预设「{}」", preset.name)
            }),
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Failed to export preset · {err:#}")
                } else {
                    format!("导出预设失败 · {err:#}")
                });
            }
        }
    }

    pub(super) fn duplicate_builtin(&mut self, ctx: &egui::Context, b: &BuiltinPreset) {
        self.restore_hover_preview_if_needed(ctx, true);
        let mut copy = b.preset.clone();
        copy.name = if is_en() {
            format!("{} (Copy)", tr_str(&b.preset.name))
        } else {
            format!("{} (副本)", b.preset.name)
        };
        let dst = presets::directory().join(presets::suggested_filename(&copy.name));
        match copy.save(&dst) {
            Ok(()) => {
                self.notify(if is_en() {
                    format!("Saved custom preset \"{}\"", copy.name)
                } else {
                    format!("已另存为自定义预设「{}」", copy.name)
                });
                self.reload_presets_with_ctx(ctx);
            }
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Failed to duplicate preset · {err:#}")
                } else {
                    format!("另存预设失败 · {err:#}")
                });
            }
        }
    }
}

pub(super) fn write_modular_preset(
    photo: &PhotoEntry,
    is_raw: bool,
    name: &str,
    category: Option<String>,
    groups: PresetGroups,
    target_path: &Path,
) -> Result<()> {
    let preset = EditPreset::capture_modular(
        name.into(),
        category,
        photo.params,
        photo.curves.clone(),
        groups,
    )?;
    preset.for_source(is_raw).save(target_path)
}

pub(super) fn remove_preset(path: &Path, selected: &EditPreset) -> Result<()> {
    let dir = presets::directory();
    ensure!(
        path.parent() == Some(dir.as_path())
            && path.extension().is_some_and(|ext| ext == "pmpreset")
            && dir.symlink_metadata()?.is_dir()
            && path.symlink_metadata()?.is_file()
            && path.canonicalize()?.parent() == Some(dir.canonicalize()?.as_path()),
        "{}",
        tr("只能删除原生预设目录中的普通 .pmpreset 文件")
    );
    let current = EditPreset::load(path)?;
    ensure!(
        current.content_eq(selected),
        "{}",
        tr("预设已在外部更改，请重新打开预设列表")
    );
    fs::remove_file(path)?;
    Ok(())
}
