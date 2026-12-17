//! Private spool backing. Linux never publishes or unlinks a backing pathname.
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
}
impl Backing {
    #[cfg(not(target_os = "linux"))]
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
    /// Collision/guard name only on Linux; it is never a path to the anonymous bytes.
    pub(crate) fn requested_path(&self) -> &Path { &self.requested }
    /// A disk lease that duplicates file must retain this owner until its FD closes.
    #[cfg(target_os = "linux")]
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
    fn identity_valid(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::MetadataExt;
            self.file.metadata().is_ok_and(|m| m.is_file() && m.nlink() == 0)
                && self.name.check(&self.requested).is_ok()
        }
        #[cfg(not(target_os = "linux"))] { false }
    }
    /// Called before the file field closes; leases must drop after this backing.
    pub(crate) fn cleanup(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::MetadataExt;
            self.file.metadata().is_ok_and(|m| m.nlink() == 0)
        }
        #[cfg(not(target_os = "linux"))] { false }
    }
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
#[cfg(target_os = "linux")]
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
