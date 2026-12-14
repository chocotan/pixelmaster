use crate::Session;
use anyhow::{ensure, Context, Result};
use std::{
    fs,
    io::{self, Write},
    path::Path,
};

#[cfg(unix)]
fn file_id(path: &Path) -> io::Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let metadata = fs::metadata(path)?;
    Ok((metadata.dev(), metadata.ino()))
}

#[cfg(windows)]
fn file_id(path: &Path) -> io::Result<[u64; 3]> {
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
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(id)
}

#[cfg(not(any(unix, windows)))]
fn file_id(path: &Path) -> io::Result<std::path::PathBuf> {
    fs::canonicalize(path)
}

/// Reject an export to the source photograph, including aliases.
pub fn check_export_path(source: &Path, destination: &Path) -> Result<()> {
    let target = match file_id(destination) {
        Ok(id) => id,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    ensure!(
        file_id(source)? != target,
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
        check_export_path(source, self.path)?;
        persist(self.path, self.temporary)
    }
}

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
