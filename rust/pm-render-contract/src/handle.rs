//! Cross-platform shared buffer handle abstraction.
//!
//! Linux uses owned and borrowed file descriptors. macOS and Windows use
//! mapped files inside the session directory configured through PM_SHM_DIR.

#[cfg(target_os = "linux")]
mod imp {
    pub use rustix::fd::{AsFd, BorrowedFd as SharedHandleRef, OwnedFd as SharedHandle};

    pub fn as_shared_handle(handle: &SharedHandle) -> SharedHandleRef<'_> {
        handle.as_fd()
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use crate::ProtocolResult;
    use std::fs::{self, File, OpenOptions};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SHM_SEQ: AtomicU64 = AtomicU64::new(1);

    /// Shared handle for a file-backed tensor buffer on macOS and Windows.
    #[derive(Debug)]
    pub struct SharedHandle {
        path: PathBuf,
        file: Option<File>,
        delete_on_drop: bool,
    }

    pub type SharedHandleRef<'a> = &'a SharedHandle;

    pub fn as_shared_handle(handle: &SharedHandle) -> SharedHandleRef<'_> {
        handle
    }

    pub fn shm_dir() -> ProtocolResult<PathBuf> {
        let dir = match std::env::var_os("PM_SHM_DIR") {
            Some(v) if !v.is_empty() => PathBuf::from(v),
            _ => std::env::temp_dir().join(format!("pixelmaster-shm-{}", std::process::id())),
        };
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    fn sanitize_name(name: &str) -> String {
        let cleaned: String = name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .take(40)
            .collect();
        if cleaned.is_empty() {
            "shm".to_owned()
        } else {
            cleaned
        }
    }

    impl SharedHandle {
        pub(crate) fn create_file(name: &str, byte_len: u64) -> ProtocolResult<(PathBuf, File)> {
            let dir = shm_dir()?;
            let seq = SHM_SEQ.fetch_add(1, Ordering::Relaxed);
            let filename = format!(
                "pm-{}-{}-{}.shm",
                std::process::id(),
                seq,
                sanitize_name(name)
            );
            let path = dir.join(filename);
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path)?;
            file.set_len(byte_len)?;
            Ok((path, file))
        }

        pub(crate) fn from_created(path: PathBuf, file: File) -> Self {
            Self {
                path,
                file: Some(file),
                delete_on_drop: false,
            }
        }

        pub fn as_fd(&self) -> SharedHandleRef<'_> {
            self
        }

        pub fn path(&self) -> &Path {
            &self.path
        }

        pub(crate) fn file(&self) -> &File {
            self.file.as_ref().expect("SharedHandle file is open")
        }

        pub fn duplicate(&self) -> ProtocolResult<Self> {
            let file = File::open(&self.path)?;
            Ok(Self {
                path: self.path.clone(),
                file: Some(file),
                delete_on_drop: false,
            })
        }

        pub fn mark_delete_on_drop(&mut self) {
            self.delete_on_drop = true;
        }

        pub(crate) fn file_len(&self) -> ProtocolResult<u64> {
            Ok(self.file().metadata()?.len())
        }
    }

    impl Drop for SharedHandle {
        fn drop(&mut self) {
            // Drop the OS file handle before unlinking (required on Windows).
            let _ = self.file.take();
            if self.delete_on_drop {
                let _ = fs::remove_file(&self.path);
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub use imp::shm_dir;
pub use imp::{as_shared_handle, SharedHandle, SharedHandleRef};
