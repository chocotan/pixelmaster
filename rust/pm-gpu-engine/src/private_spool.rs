//! Private spool backing.
//! - Linux: anonymous `O_TMPFILE | O_EXCL` inode + abstract-socket collision guard (never published).
//! - Windows: named kernel guard plus exclusive `share_mode(0)` + `FILE_FLAG_DELETE_ON_CLOSE | FILE_ATTRIBUTE_TEMPORARY`
//!   handle verified via `GetFileInformationByHandleEx(FILE_ID_INFO)` (fallback `GetFileInformationByHandle`).
//! - macOS: parent/name OFD lock separate from the immediately unlinked 0600 Unix backing.
#[cfg(all(test,target_os="linux"))]
#[path="../tests/spool_race_safe/process_fork.rs"]
pub(crate) mod test_fork;
#[cfg(all(test, target_os = "linux"))]
#[path = "../tests/spool_race_safe/private_backing.rs"]
mod tests;
use std::{fs::{File, OpenOptions}, io, path::{Path, PathBuf}, sync::atomic::{AtomicBool, Ordering}};

pub(crate) struct Backing {
    pub(crate) file: File,
    requested: PathBuf,
    stale: AtomicBool,
    // Declared after file: close the anonymous file before releasing its name.
    #[cfg(target_os = "linux")]
    name: std::sync::Arc<LinuxName>,
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    name: std::sync::Arc<NativeName>,
    #[cfg(target_os = "windows")]
    win_id: [u64; 3],
}
impl Backing {
    #[cfg(not(any(unix, target_os = "windows")))]
    pub(crate) fn create(_requested: &Path) -> io::Result<Self> {
        Err(io::Error::new(io::ErrorKind::Unsupported,
            "private spool unsupported: no verified handle-owned backing on this platform"))
    }
    /// An anonymous backing still exclusively owns its requested name until drop.
    #[cfg(target_os = "linux")]
    pub(crate) fn create(requested: &Path) -> io::Result<Self> {
        let name = std::sync::Arc::new(LinuxName::acquire(requested)?);
        let file = {
            use std::os::fd::{AsRawFd, FromRawFd};
            // O_EXCL with O_TMPFILE forbids linking this inode back into any directory.
            let fd = unsafe { libc::openat(name.parent.as_raw_fd(), c".".as_ptr(),
                libc::O_RDWR | libc::O_CLOEXEC | libc::O_TMPFILE | libc::O_EXCL, 0o600) };
            if fd < 0 { return Err(io::Error::last_os_error()); }
            unsafe { File::from_raw_fd(fd) }
        };
        let backing = Self { file, requested: requested.to_owned(), stale: AtomicBool::new(false), name };
        backing.check()?;
        Ok(backing)
    }
    /// Exclusive handle-owned Windows temporary spool; kernel deletes it automatically on close or crash.
    #[cfg(target_os = "windows")]
    pub(crate) fn create(requested: &Path) -> io::Result<Self> {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
        const FILE_ATTRIBUTE_TEMPORARY: u32 = 0x0000_0100;
        let name = std::sync::Arc::new(NativeName::acquire(requested)?);
        let file = open_unique_temp(parent_path(requested), |candidate| {
            OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .share_mode(0)
                .custom_flags(FILE_FLAG_DELETE_ON_CLOSE | FILE_ATTRIBUTE_TEMPORARY)
                .open(candidate)
        })?;
        let win_id = windows_file_id_for_handle(&file)?;
        let backing = Self {
            file,
            requested: requested.to_owned(),
            stale: AtomicBool::new(false),
            name,
            win_id,
        };
        backing.check()?;
        Ok(backing)
    }
    /// Anonymous POSIX unlinked inode (`nlink() == 0`) on macOS and other non-Linux Unix systems.
    #[cfg(all(unix, not(target_os = "linux")))]
    pub(crate) fn create(requested: &Path) -> io::Result<Self> {
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
        #[cfg(target_os = "macos")]
        let name = std::sync::Arc::new(NativeName::acquire(requested)?);
        #[cfg(not(target_os = "macos"))]
        validate_requested_name(requested)?;
        let parent = parent_path(requested);
        #[cfg(not(target_os = "macos"))]
        std::fs::create_dir_all(parent)?;
        let mut created_path = None;
        let file = open_unique_temp(parent, |candidate| {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(candidate)?;
            created_path = Some(candidate.to_owned());
            Ok(f)
        })?;
        if let Some(temp_path) = created_path {
            let held = file.metadata()?;
            let named = std::fs::symlink_metadata(&temp_path)?;
            if !named.is_file() || (held.dev(), held.ino()) != (named.dev(), named.ino()) {
                return Err(io::Error::other("private temporary file changed before unlink"));
            }
            std::fs::remove_file(&temp_path)?;
        }
        let backing = Self {
            file,
            requested: requested.to_owned(),
            stale: AtomicBool::new(false),
            #[cfg(target_os = "macos")]
            name,
        };
        backing.check()?;
        Ok(backing)
    }
    /// Collision/guard name only; never a path to private bytes.
    pub(crate) fn requested_path(&self) -> &Path { &self.requested }
    /// A disk lease that duplicates file must retain this owner until its FD closes.
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    pub(crate) fn name_lease(&self) -> std::sync::Arc<dyn Send + Sync> { self.name.clone() }
    pub(crate) fn discard(&self) -> bool { !self.stale.swap(true, Ordering::AcqRel) }
    pub(crate) fn check(&self) -> io::Result<()> {
        let valid = !self.stale.load(Ordering::Acquire) && self.identity_valid();
        if !valid {
            self.discard();
            return Err(io::Error::other("private spool discarded/replaced/aliased"));
        }
        Ok(())
    }
    /// An incomplete writer may still finish. Once sealed, a failed metadata
    /// check permanently invalidates the backing even if the length is restored.
    pub(crate) fn verify_sealed(
        &self,
        expected_len: u64,
        sealed_at: Option<std::time::SystemTime>,
    ) -> anyhow::Result<()> {
        self.check()?;
        anyhow::ensure!(sealed_at.is_some(), "private spool unsealed");
        let valid = self.file.metadata().is_ok_and(|metadata| {
            metadata.len() == expected_len && metadata.modified().ok() == sealed_at
        });
        if !valid {
            self.discard();
            anyhow::bail!("private spool unsealed/changed/short");
        }
        Ok(())
    }
    fn identity_valid(&self) -> bool {
        #[cfg(any(target_os = "windows", target_os = "macos"))]
        if self.name.check(&self.requested).is_err() { return false; }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::MetadataExt;
            self.file.metadata().is_ok_and(|m| m.is_file() && m.nlink() == 0)
                && self.name.check(&self.requested).is_ok()
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            use std::os::unix::fs::MetadataExt;
            self.file.metadata().is_ok_and(|m| m.is_file() && m.nlink() == 0)
        }
        #[cfg(target_os = "windows")]
        {
            self.cleanup()
        }
        #[cfg(not(any(unix, target_os = "windows")))] { false }
    }
    /// Called before the file field closes; leases must drop after this backing.
    pub(crate) fn cleanup(&self) -> bool {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            self.file.metadata().is_ok_and(|m| m.nlink() == 0)
        }
        #[cfg(target_os = "windows")]
        {
            // Opened with FILE_FLAG_DELETE_ON_CLOSE + share_mode(0): closing the handle deletes it.
            windows_private_file(&self.file).ok() == Some(self.win_id)
        }
        #[cfg(not(any(unix, target_os = "windows")))] { false }
    }
}
#[cfg(not(target_os = "linux"))]
#[cfg(any(unix, target_os = "windows"))]
fn validate_requested_name(requested: &Path) -> io::Result<()> {
    match requested.file_name().and_then(|n| n.to_str()) {
        Some(name) if !name.is_empty() && name != "." && name != ".." => Ok(()),
        Some(_) => Err(io::Error::new(io::ErrorKind::InvalidInput, "private spool needs a file name")),
        None if requested.file_name().is_some() => Ok(()),
        None => Err(io::Error::new(io::ErrorKind::InvalidInput, "private spool needs a file name")),
    }
}
#[cfg(not(target_os = "linux"))]
#[cfg(any(unix, target_os = "windows"))]
fn open_unique_temp(
    parent: &Path,
    mut opener: impl FnMut(&Path) -> io::Result<File>,
) -> io::Result<File> {
    use std::sync::atomic::AtomicU64;
    static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);
    let pid = std::process::id();
    for _ in 0..64 {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".pm-spool-{pid}-{nanos:x}-{seq:x}.tmp"));
        match opener(&candidate) {
            Ok(file) => return Ok(file),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "exhausted unique private spool filename attempts",
    ))
}
#[cfg(any(target_os = "windows", target_os = "macos"))]
struct NativeName {
    parent: File,
    #[cfg(target_os = "windows")]
    _guard: std::os::windows::io::OwnedHandle,
    #[cfg(target_os = "macos")]
    guard: File,
    #[cfg(target_os = "macos")]
    lock_path: PathBuf,
}
#[cfg(any(target_os = "windows", target_os = "macos"))]
impl NativeName {
    fn acquire(requested: &Path) -> io::Result<Self> {
        use sha2::{Digest, Sha256};
        validate_requested_name(requested)?;
        let basename = requested.file_name().unwrap();
        if !requested.as_os_str().as_encoded_bytes().ends_with(basename.as_encoded_bytes()) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid private spool suffix"));
        }
        std::fs::create_dir_all(parent_path(requested))?;
        let parent = Self::open_parent(requested)?;
        let mut key = Sha256::new();
        for id in Self::identity(&parent)? { key.update(id.to_le_bytes()); }
        // Conservatively collide case variants even on a case-sensitive volume.
        let basename = basename.to_string_lossy().to_lowercase();
        key.update(basename.as_bytes());
        let key = key.finalize();
        #[cfg(target_os = "windows")]
        let name = {
            use std::os::windows::io::{FromRawHandle, OwnedHandle, RawHandle};
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn CreateMutexW(attributes: *const std::ffi::c_void, owned: i32, name: *const u16) -> RawHandle;
            }
            if basename.contains(':') || basename.ends_with(['.', ' ']) {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid private spool name"));
            }
            let object: Vec<_> = format!("Global\\PixelMaster-spool-{key:x}\0").encode_utf16().collect();
            // Only the lifetime of the kernel object matters; no thread owns the mutex.
            let handle = unsafe { CreateMutexW(std::ptr::null(), 0, object.as_ptr()) };
            let status = io::Error::last_os_error();
            if handle.is_null() { return Err(status); }
            let guard = unsafe { OwnedHandle::from_raw_handle(handle) };
            if status.raw_os_error() == Some(183) { return Err(status); } // ERROR_ALREADY_EXISTS
            Self { parent, _guard: guard }
        };
        #[cfg(target_os = "macos")]
        let name = {
            use std::os::{fd::AsRawFd, unix::fs::{MetadataExt, OpenOptionsExt}};
            // Never unlink the shared lock inode. OFD byte locks vanish on final close/crash,
            // and unlike process locks, also exclude a second open by this process.
            let root = std::env::home_dir().ok_or_else(|| io::Error::other("missing spool lock home"))?
                .join("Library/Application Support/PixelMaster");
            std::fs::create_dir_all(&root)?;
            let lock_path = root.join(".private-spool.lock");
            let guard = OpenOptions::new().read(true).write(true).create(true).truncate(false)
                .mode(0o600).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(&lock_path)?;
            let m = guard.metadata()?;
            if !m.is_file() || m.nlink() != 1 || m.uid() != unsafe { libc::geteuid() } || m.mode() & 0o077 != 0 {
                return Err(io::Error::other("invalid private spool lock inode"));
            }
            let start = i64::from_le_bytes(key[..8].try_into().unwrap()) & (i64::MAX >> 1);
            let mut lock = libc::flock {
                l_start: start, l_len: 1, l_pid: 0, l_type: libc::F_WRLCK, l_whence: libc::SEEK_SET as _,
            };
            // SAFETY: Darwin's flock structure is live for the synchronous variadic call.
            if unsafe { libc::fcntl(guard.as_raw_fd(), libc::F_OFD_SETLK, &mut lock as *mut libc::flock) } < 0 {
                let err = io::Error::last_os_error();
                if matches!(err.raw_os_error(), Some(libc::EACCES | libc::EAGAIN)) {
                    return Err(io::Error::new(io::ErrorKind::AlreadyExists, "private spool name already owned"));
                }
                return Err(err);
            }
            Self { parent, guard, lock_path }
        };
        name.check(requested)?;
        Ok(name)
    }
    fn open_parent(requested: &Path) -> io::Result<File> {
        let mut options = OpenOptions::new();
        #[cfg(target_os = "windows")] {
            use std::os::windows::fs::OpenOptionsExt;
            // FILE_FLAG_BACKUP_SEMANTICS opens directories; omit FILE_SHARE_DELETE.
            const FILE_READ_ATTRIBUTES: u32 = 0x80;
            options.access_mode(FILE_READ_ATTRIBUTES).share_mode(3).custom_flags(0x0200_0000);
        }
        #[cfg(target_os = "macos")] {
            use std::os::unix::fs::OpenOptionsExt;
            options.read(true).custom_flags(libc::O_DIRECTORY);
        }
        let file = options.open(parent_path(requested))?;
        if !file.metadata()?.is_dir() { return Err(io::Error::other("invalid private spool parent")); }
        Ok(file)
    }
    fn identity(file: &File) -> io::Result<[u64; 3]> {
        #[cfg(target_os = "windows")]
        { windows_file_id_for_handle(file) }
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::fs::MetadataExt;
            let m = file.metadata()?;
            Ok([m.dev(), m.ino(), 0])
        }
    }
    fn check(&self, requested: &Path) -> io::Result<()> {
        if Self::identity(&self.parent)? != Self::identity(&Self::open_parent(requested)?)? {
            return Err(io::Error::other("private spool parent changed"));
        }
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::fs::MetadataExt;
            let m = std::fs::symlink_metadata(&self.lock_path)?;
            if !m.is_file() || m.nlink() != 1 || Self::identity(&self.guard)? != [m.dev(), m.ino(), 0] {
                return Err(io::Error::other("private spool guard changed"));
            }
        }
        match std::fs::symlink_metadata(requested) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
            Ok(_) => Err(io::Error::new(io::ErrorKind::AlreadyExists, "private spool guard name is occupied")),
        }
    }
}
#[cfg(target_os = "windows")]
pub(crate) fn windows_private_file(file: &File) -> io::Result<[u64; 3]> {
    if !file.metadata()?.is_file() || windows_link_count(file)? != 1 {
        return Err(io::Error::other("private spool is not an unaliased regular file"));
    }
    windows_file_id_for_handle(file)
}
#[cfg(target_os = "windows")]
#[repr(C)]
struct ByHandleFileInformation {
    file_attributes: u32,
    creation_time: [u32; 2],
    last_access_time: [u32; 2],
    last_write_time: [u32; 2],
    volume_serial_number: u32,
    file_size_high: u32,
    file_size_low: u32,
    number_of_links: u32,
    file_index_high: u32,
    file_index_low: u32,
}
#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetFileInformationByHandleEx(
        file: std::os::windows::io::RawHandle,
        class: i32,
        buffer: *mut std::ffi::c_void,
        size: u32,
    ) -> i32;
    fn GetFileInformationByHandle(
        file: std::os::windows::io::RawHandle,
        info: *mut ByHandleFileInformation,
    ) -> i32;
}
#[cfg(target_os = "windows")]
pub(crate) fn windows_file_id_for_handle(file: &File) -> io::Result<[u64; 3]> {
    use std::os::windows::io::AsRawHandle;
    const FILE_ID_INFO: i32 = 18;
    let mut id = [0u64; 3];
    // SAFETY: handle is live and FILE_ID_INFO writes a 64-bit volume serial + 128-bit file ID (24 bytes).
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FILE_ID_INFO,
            id.as_mut_ptr().cast(),
            std::mem::size_of_val(&id) as u32,
        )
    };
    if ok != 0 {
        return Ok(id);
    }
    // Fallback for filesystems without 128-bit FILE_ID_INFO (e.g. FAT32/exFAT/SMB shares).
    let mut info = std::mem::MaybeUninit::<ByHandleFileInformation>::zeroed();
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), info.as_mut_ptr()) };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    let info = unsafe { info.assume_init() };
    Ok([
        u64::from(info.volume_serial_number),
        u64::from(info.file_index_high),
        u64::from(info.file_index_low),
    ])
}
#[cfg(target_os = "windows")]
pub(crate) fn windows_file_id_for_path(path: &Path) -> io::Result<[u64; 3]> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_SHARE_ALL: u32 = 0x0000_0001 | 0x0000_0002 | 0x0000_0004;
    const FILE_READ_ATTRIBUTES: u32 = 0x80;
    let file = OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .share_mode(FILE_SHARE_ALL)
        .open(path)?;
    windows_file_id_for_handle(&file)
}
#[cfg(target_os = "windows")]
pub(crate) fn windows_link_count(file: &File) -> io::Result<u32> {
    use std::os::windows::io::AsRawHandle;
    let mut info = std::mem::MaybeUninit::<ByHandleFileInformation>::zeroed();
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), info.as_mut_ptr()) };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { info.assume_init() }.number_of_links)
}
#[cfg(target_os = "linux")]
struct LinuxName {
    parent: File,
    basename: std::ffi::CString,
    _lease: std::os::unix::net::UnixDatagram,
}
#[cfg(target_os = "linux")]
impl LinuxName {
    fn acquire(requested: &Path) -> io::Result<Self> {
        use std::{hash::Hasher, os::{linux::net::SocketAddrExt,
            unix::{ffi::OsStrExt, fs::{MetadataExt, OpenOptionsExt}, net::{SocketAddr, UnixDatagram}}}};
        let basename = requested.as_os_str().as_bytes().rsplit(|b| *b == b'/').next().unwrap();
        if basename.is_empty() || basename == b"." || basename == b".." {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "private spool needs a file name"));
        }
        let basename = std::ffi::CString::new(basename)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "private spool name contains NUL"))?;
        let parent = OpenOptions::new().read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC).open(parent_path(requested))?;
        case_sensitive(&parent)?;
        let metadata = parent.metadata()?;
        // Fixed std SipHash-2-4, not DefaultHasher's unspecified algorithm; collisions only deny creation.
        #[allow(deprecated)]
        let mut hash = std::hash::SipHasher::new();
        hash.write(basename.as_bytes());
        let mut key = b"pm-private-spool-v1".to_vec();
        key.extend_from_slice(&metadata.dev().to_le_bytes());
        key.extend_from_slice(&metadata.ino().to_le_bytes());
        key.extend_from_slice(&hash.finish().to_le_bytes());
        let address = SocketAddr::from_abstract_name(&key)?;
        let lease = UnixDatagram::bind_addr(&address).map_err(|e| {
            if e.kind() == io::ErrorKind::AddrInUse {
                io::Error::new(io::ErrorKind::AlreadyExists, "private spool name already owned")
            } else { e }
        })?;
        let name = Self { parent, basename, _lease: lease };
        name.check(requested)?;
        Ok(name)
    }
    fn check(&self, requested: &Path) -> io::Result<()> {
        use std::os::{fd::AsRawFd, unix::fs::MetadataExt};
        let a = self.parent.metadata()?;
        let b = std::fs::metadata(parent_path(requested))?;
        if a.dev() != b.dev() || a.ino() != b.ino() {
            return Err(io::Error::other("private spool parent changed"));
        }
        case_sensitive(&self.parent)?;
        let mut metadata = std::mem::MaybeUninit::<libc::stat>::uninit();
        let result = unsafe { libc::fstatat(self.parent.as_raw_fd(), self.basename.as_ptr(),
            metadata.as_mut_ptr(), libc::AT_SYMLINK_NOFOLLOW) };
        if result == -1 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() == Some(libc::ENOENT) { return Ok(()); }
            return Err(error);
        }
        Err(io::Error::new(io::ErrorKind::AlreadyExists, "private spool guard name is occupied"))
    }
}
fn parent_path(path: &Path) -> &Path {
    path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
}
#[cfg(target_os = "linux")]
fn case_sensitive(parent: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let mut flags: libc::c_long = 0;
    let result = unsafe { libc::ioctl(parent.as_raw_fd(), libc::FS_IOC_GETFLAGS, &mut flags) };
    if result == 0 && flags & 0x4000_0000 == 0 { return Ok(()); } // FS_CASEFOLD_FL
    // tmpfs has no casefold names and does not implement GETFLAGS on all kernels.
    let mut fs = std::mem::MaybeUninit::<libc::statfs>::uninit();
    if result < 0 && unsafe { libc::fstatfs(parent.as_raw_fd(), fs.as_mut_ptr()) } == 0
        && unsafe { fs.assume_init() }.f_type == libc::TMPFS_MAGIC { return Ok(()); }
    Err(io::Error::new(io::ErrorKind::Unsupported, "private spool requires verified case-sensitive names"))
}
