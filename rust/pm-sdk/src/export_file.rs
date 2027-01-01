use crate::Session;
use anyhow::{bail, ensure, Context, Result};
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

const MAX_UNIQUE_SUFFIX_ATTEMPTS: u32 = 10_000;

#[cfg(unix)]
type FileId = (u64, u64);

#[cfg(unix)]
fn file_id(path: &Path) -> io::Result<FileId> {
    use std::os::unix::fs::MetadataExt;
    let metadata = fs::metadata(path)?;
    Ok((metadata.dev(), metadata.ino()))
}

#[cfg(windows)]
enum FileId {
    Extended([u64; 3], fs::File),
    Legacy((u32, u64)),
}

#[cfg(windows)]
fn legacy_file_id(file: &fs::File) -> io::Result<(u32, u64)> {
    use std::os::windows::io::{AsRawHandle, RawHandle};

    #[repr(C)]
    #[derive(Default)]
    struct ByHandleFileInformation {
        attributes: u32,
        creation_time: [u32; 2],
        last_access_time: [u32; 2],
        last_write_time: [u32; 2],
        volume_serial: u32,
        size_high: u32,
        size_low: u32,
        links: u32,
        index_high: u32,
        index_low: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileInformationByHandle(file: RawHandle, info: *mut ByHandleFileInformation) -> i32;
    }
    let mut info = ByHandleFileInformation::default();
    // SAFETY: the handle is live and the output matches BY_HANDLE_FILE_INFORMATION (13 DWORDs).
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let index = (u64::from(info.index_high) << 32) | u64::from(info.index_low);
    Ok((info.volume_serial, index))
}

#[cfg(windows)]
fn file_id(path: &Path) -> io::Result<FileId> {
    use std::os::windows::{
        fs::OpenOptionsExt,
        io::{AsRawHandle, RawHandle},
    };

    // Stable Rust's MetadataExt does not yet expose the Windows file index.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileInformationByHandleEx(
            file: RawHandle,
            class: i32,
            buffer: *mut std::ffi::c_void,
            size: u32,
        ) -> i32;
    }
    const FILE_ID_INFO: i32 = 18;
    let file = fs::File::options().access_mode(0).open(path)?;
    let mut id = [0u64; 3];
    // SAFETY: the handle is live and FILE_ID_INFO holds a u64 volume ID and a 128-bit file ID.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FILE_ID_INFO,
            id.as_mut_ptr().cast(),
            std::mem::size_of_val(&id) as u32,
        )
    };
    if ok != 0 {
        return Ok(FileId::Extended(id, file));
    }
    let primary = io::Error::last_os_error();
    legacy_file_id(&file)
        .map(FileId::Legacy)
        .map_err(|fallback| {
            // Only a failed open can mean the destination was absent.
            io::Error::other(format!(
                "FileIdInfo failed: {primary}; GetFileInformationByHandle failed: {fallback}"
            ))
        })
}

#[cfg(not(any(unix, windows)))]
type FileId = PathBuf;

#[cfg(not(any(unix, windows)))]
fn file_id(path: &Path) -> io::Result<FileId> {
    fs::canonicalize(path)
}

fn same_file(a: &FileId, b: &FileId) -> io::Result<bool> {
    #[cfg(windows)]
    {
        // Never compare a legacy volume/index tuple to the bytes of an extended ID.
        use FileId::{Extended, Legacy};
        Ok(match (a, b) {
            (Extended(x, _), Extended(y, _)) => x == y,
            (Legacy(x), Legacy(y)) => x == y,
            (Extended(_, file), Legacy(id)) | (Legacy(id), Extended(_, file)) => {
                legacy_file_id(file)? == *id
            }
        })
    }
    #[cfg(not(windows))]
    Ok(a == b)
}

enum Destination {
    Absent,
    Original,
    Existing(FileId),
}

fn destination<'p>(
    path: &Path,
    originals: impl IntoIterator<Item = &'p Path>,
) -> Result<Destination> {
    let target = match file_id(path) {
        Ok(id) => id,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Destination::Absent),
        Err(error) => {
            return Err(error).with_context(|| format!("identify export target {}", path.display()))
        }
    };
    for source in originals {
        let original = file_id(source)
            .with_context(|| format!("identify original photograph {}", source.display()))?;
        if same_file(&original, &target).with_context(|| {
            format!(
                "compare file identities of {} and {}",
                source.display(),
                path.display()
            )
        })? {
            return Ok(Destination::Original);
        }
    }
    Ok(Destination::Existing(target))
}

// Consume the ID so Windows query handles close before the replacement rename.
fn recheck_target(path: &Path, expected: FileId) -> Result<()> {
    let current =
        file_id(path).with_context(|| format!("recheck export target {}", path.display()))?;
    ensure!(
        same_file(&expected, &current)
            .with_context(|| format!("compare export target {}", path.display()))?,
        "export target changed before publication: {}",
        path.display()
    );
    Ok(())
}

/// Reject an export to the source photograph, including aliases.
pub fn check_export_path(source: &Path, path: &Path) -> Result<()> {
    ensure!(
        !matches!(destination(path, [source])?, Destination::Original),
        "export cannot overwrite the source photograph"
    );
    Ok(())
}

/// A fully encoded output. Dropping it before commit removes the temporary file.
#[derive(Debug)]
pub struct PendingExport<'a> {
    path: &'a Path,
    temporary: tempfile::NamedTempFile,
}

impl<'a> PendingExport<'a> {
    pub fn encode(
        path: &'a Path,
        encoder: impl FnOnce(&mut fs::File) -> Result<()>,
    ) -> Result<Self> {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;
        let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
        encoder(temporary.as_file_mut())?;
        if let Ok(metadata) = fs::metadata(path) {
            temporary
                .as_file()
                .set_permissions(metadata.permissions())?;
        }
        temporary.as_file().sync_all()?;
        Ok(Self { path, temporary })
    }

    pub fn commit(self, session: &Session) -> Result<()> {
        let source = session.doc.path.as_deref().context("no photograph open")?;
        persist_with_policy(self.path, self.temporary, Some(source), true).map(|_| ())
    }

    /// Check all project originals outside the cancellation lock. Invoke the returned
    /// publisher under that lock; only the same verified destination may be replaced.
    pub fn prepare_publication<'p>(
        path: &'a Path,
        temporary: tempfile::TempPath,
        originals: impl IntoIterator<Item = &'p Path>,
        overwrite: bool,
    ) -> Result<impl FnOnce() -> Result<PathBuf> + 'a> {
        let target = if overwrite {
            destination(path, originals)?
        } else {
            Destination::Absent
        };
        Ok(move || {
            if let Destination::Existing(expected) = target {
                recheck_target(path, expected)?;
                temporary
                    .persist(path)
                    .map_err(|failure| failure.error)
                    .with_context(|| format!("commit export {}", path.display()))?;
                return Ok(path.to_path_buf());
            }
            publish_noclobber(path, temporary)
        })
    }
}

pub(super) fn write_with_policy(
    path: &Path,
    bytes: &[u8],
    commit: impl FnOnce(tempfile::NamedTempFile) -> Result<PathBuf>,
) -> Result<PathBuf> {
    encode_with_policy(
        path,
        |file| {
            file.write_all(bytes)?;
            Ok(())
        },
        commit,
    )
    .map(|(out_path, _)| out_path)
}

pub(super) fn encode_with_policy(
    path: &Path,
    encoder: impl FnOnce(&mut fs::File) -> Result<()>,
    commit: impl FnOnce(tempfile::NamedTempFile) -> Result<PathBuf>,
) -> Result<(PathBuf, u64)> {
    let pending = PendingExport::encode(path, encoder)?;
    let byte_len = pending.temporary.as_file().metadata()?.len();
    let published = commit(pending.temporary)?;
    Ok((published, byte_len))
}

#[cfg(test)]
pub(super) fn write(
    path: &Path,
    bytes: &[u8],
    commit: impl FnOnce(tempfile::NamedTempFile) -> Result<()>,
) -> Result<()> {
    encode(
        path,
        |file| {
            file.write_all(bytes)?;
            Ok(())
        },
        commit,
    )
    .map(|_| ())
}

#[cfg(test)]
pub(super) fn encode(
    path: &Path,
    encoder: impl FnOnce(&mut fs::File) -> Result<()>,
    commit: impl FnOnce(tempfile::NamedTempFile) -> Result<()>,
) -> Result<u64> {
    let pending = PendingExport::encode(path, encoder)?;
    let byte_len = pending.temporary.as_file().metadata()?.len();
    commit(pending.temporary)?;
    Ok(byte_len)
}

/// Format a deterministic collision-free path: `photo.jpg` -> `photo_1.jpg`, `photo_2.jpg`, ...
pub fn unique_suffixed_path(path: &Path, index: u32) -> PathBuf {
    if index == 0 {
        return path.to_path_buf();
    }
    let parent = path.parent().unwrap_or_else(|| Path::new(""));
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy())
        .unwrap_or_default();
    match path.extension().and_then(|e| e.to_str()) {
        Some(ext) if !ext.is_empty() => parent.join(format!("{stem}_{index}.{ext}")),
        _ => parent.join(format!("{stem}_{index}")),
    }
}

/// Publish a temporary file either by atomic replacement (`overwrite = true`) or atomic
/// no-clobber link (`overwrite = false`, appending `_1`, `_2`, ... when target already exists).
/// Never overwrites `source` (including symlinks and hard-link aliases).
pub fn persist_with_policy(
    path: &Path,
    temporary: tempfile::NamedTempFile,
    source: Option<&Path>,
    overwrite: bool,
) -> Result<PathBuf> {
    if !overwrite {
        return publish_noclobber(path, temporary.into_temp_path());
    }
    match destination(path, source)? {
        Destination::Original => bail!("export cannot overwrite the source photograph"),
        Destination::Existing(expected) => {
            recheck_target(path, expected)?;
            persist(path, temporary)?;
        }
        Destination::Absent => {
            temporary
                .persist_noclobber(path)
                .map_err(|failure| failure.error)
                .with_context(|| format!("commit export {}", path.display()))?;
        }
    }
    Ok(path.to_path_buf())
}

/// Publish a finalized `TempPath` using the exact same atomic no-clobber / overwrite policy.
pub fn publish_temp_path_with_policy(
    path: &Path,
    temporary: tempfile::TempPath,
    source: Option<&Path>,
    overwrite: bool,
) -> Result<PathBuf> {
    let publish = PendingExport::prepare_publication(path, temporary, source, overwrite)?;
    publish()
}

fn publish_noclobber(path: &Path, mut temporary: tempfile::TempPath) -> Result<PathBuf> {
    for index in 0..MAX_UNIQUE_SUFFIX_ATTEMPTS {
        let candidate = unique_suffixed_path(path, index);
        match temporary.persist_noclobber(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(failure) if failure.error.kind() == io::ErrorKind::AlreadyExists => {
                temporary = failure.path;
            }
            Err(failure) => {
                return Err(failure.error)
                    .with_context(|| format!("commit export {}", candidate.display()));
            }
        }
    }
    bail!(
        "unable to allocate unique export filename for {}",
        path.display()
    )
}

/// Atomically publish a finalized same-directory staging file into a unique non-clobbering path.
#[cfg(feature = "wgpu-backend")]
pub(super) fn publish_staged_file_noclobber(
    staged: &Path,
    target: &Path,
    source: Option<&Path>,
) -> Result<PathBuf> {
    let temp = tempfile::TempPath::try_from_path(staged)
        .with_context(|| format!("claim staged export {}", staged.display()))?;
    publish_temp_path_with_policy(target, temp, source, false)
}

pub(super) fn persist(path: &Path, temporary: tempfile::NamedTempFile) -> Result<()> {
    temporary
        .persist(path)
        .map_err(|failure| failure.error)
        .with_context(|| format!("commit export {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CancellationToken;

    #[test]
    fn complete_export_replaces_existing_destination() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("photo.png");
        fs::write(&path, b"old export")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o640))?;
        }
        write(&path, b"complete new export", |temporary| {
            assert_eq!(fs::read(&path)?, b"old export");
            persist(&path, temporary)
        })?;
        assert_eq!(fs::read(&path)?, b"complete new export");
        assert_eq!(fs::read_dir(directory.path())?.count(), 1);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(path)?.permissions().mode() & 0o777, 0o640);
        }
        Ok(())
    }

    #[test]
    fn cancellation_after_write_preserves_destination_and_removes_temporary() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("photo.exr");
        fs::write(&path, b"keep previous export")?;
        let cancel = CancellationToken::default();
        let operation = cancel.capture();
        let result = write(&path, b"cancelled export", |temporary| {
            assert_eq!(fs::read_dir(directory.path())?.count(), 2);
            assert_eq!(fs::read(&path)?, b"keep previous export");
            cancel.cancel();
            cancel.reset();
            cancel.with_current_operation_commit(&operation, || persist(&path, temporary))
        });
        assert!(result.is_err());
        assert_eq!(fs::read(path)?, b"keep previous export");
        assert_eq!(fs::read_dir(directory.path())?.count(), 1);
        Ok(())
    }

    #[test]
    fn failed_commit_preserves_target_and_cleans_temporary() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let target = directory.path().join("existing-directory");
        fs::create_dir(&target)?;
        fs::write(target.join("sentinel"), b"keep")?;
        assert!(write(&target, b"not a directory", |temporary| persist(
            &target, temporary
        ))
        .is_err());
        assert_eq!(fs::read(target.join("sentinel"))?, b"keep");
        assert_eq!(fs::read_dir(directory.path())?.count(), 1);
        Ok(())
    }

    #[test]
    fn encoder_failure_preserves_target_and_success_reports_real_size() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("photo.exr");
        fs::write(&path, b"previous output")?;
        assert!(encode(
            &path,
            |file| {
                file.write_all(b"partial EXR")?;
                anyhow::bail!("encoder failed before completion")
            },
            |temporary| persist(&path, temporary)
        )
        .is_err());
        assert_eq!(fs::read(&path)?, b"previous output");
        assert_eq!(fs::read_dir(directory.path())?.count(), 1);
        assert_eq!(
            encode(
                &path,
                |file| {
                    file.write_all(b"complete EXR")?;
                    Ok(())
                },
                |temporary| persist(&path, temporary)
            )?,
            12
        );
        assert_eq!(fs::read(path)?, b"complete EXR");
        Ok(())
    }

    #[test]
    fn cancel_returned_before_final_commit_cannot_replace_the_target() -> Result<()> {
        use std::sync::{Arc, Barrier};
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("output.png");
        fs::write(&path, b"old target sentinel")?;
        let token = CancellationToken::default();
        let lease = token.enter(None)?;
        let operation = token.operation_stamp();
        let finished = Arc::new(Barrier::new(2));
        let other = token.clone();
        let signal = finished.clone();
        let canceller = std::thread::spawn(move || {
            other.cancel();
            other.reset();
            signal.wait();
        });
        finished.wait();
        let error = write(&path, b"obsolete encoded output", |temporary| {
            token.with_current_operation_commit(&operation, || persist(&path, temporary))
        })
        .unwrap_err();
        assert!(error.is::<crate::SdkCancellation>());
        canceller.join().unwrap();
        assert_eq!(fs::read(&path)?, b"old target sentinel");
        assert_eq!(fs::read_dir(directory.path())?.count(), 1);
        drop(lease);
        let _future = token.enter(None)?;
        let operation = token.operation_stamp();
        write(&path, b"future output", |temporary| {
            token.with_current_operation_commit(&operation, || persist(&path, temporary))
        })?;
        assert_eq!(fs::read(path)?, b"future output");
        Ok(())
    }

    #[test]
    fn final_commit_holds_cancel_until_rename_and_stays_successful() -> Result<()> {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Arc, Barrier,
        };
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("output.exr");
        fs::write(&path, b"old target sentinel")?;
        let token = CancellationToken::default();
        let _lease = token.enter(None)?;
        let operation = token.operation_stamp();
        let inside = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let attempting = Arc::new(Barrier::new(2));
        let cancel_returned = Arc::new(AtomicBool::new(false));
        let commit_token = token.clone();
        let destination = path.clone();
        let entered = inside.clone();
        let allow = release.clone();
        let committer = std::thread::spawn(move || {
            write(&destination, b"committed output", |temporary| {
                commit_token.with_current_operation_commit(&operation, || {
                    entered.wait();
                    allow.wait();
                    persist(&destination, temporary)
                })
            })
        });
        inside.wait();
        let cancel_token = token.clone();
        let started = attempting.clone();
        let returned = cancel_returned.clone();
        let canceller = std::thread::spawn(move || {
            started.wait();
            cancel_token.cancel();
            returned.store(true, Ordering::Release);
        });
        attempting.wait();
        assert!(!cancel_returned.load(Ordering::Acquire));
        assert_eq!(fs::read(&path)?, b"old target sentinel");
        release.wait();
        committer.join().unwrap()?;
        canceller.join().unwrap();
        assert!(cancel_returned.load(Ordering::Acquire));
        assert_eq!(fs::read(path)?, b"committed output");
        Ok(())
    }

    #[test]
    fn creates_parent_and_accepts_filename_relative_to_cwd() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let nested = directory.path().join("nested/photo.tiff");
        write(&nested, b"nested", |temporary| persist(&nested, temporary))?;
        assert_eq!(fs::read(nested)?, b"nested");
        let cleanup = tempfile::NamedTempFile::new_in(".")?.into_temp_path();
        let name = Path::new(cleanup.file_name().unwrap());
        write(name, b"relative", |temporary| persist(name, temporary))?;
        assert_eq!(fs::read(name)?, b"relative");
        Ok(())
    }
}
