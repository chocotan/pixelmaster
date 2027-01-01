use super::*;
use std::{io::{Read, Write}, os::{fd::FromRawFd, unix::{fs::{MetadataExt, OpenOptionsExt}, net::UnixStream}}, sync::Arc};
#[path = "directory.rs"] mod support;

fn occupied(path: &Path) {
    assert_eq!(Backing::create(path).err().expect("same name must be exclusive").kind(), io::ErrorKind::AlreadyExists);
}
#[test]
fn cross_process_barrier_keeps_alias_name_exclusive_until_last_owner() {
    let _fork=crate::private_spool::test_fork::spawning();
    const CHILD: &str = "PM_PRIVATE_NAME_CHILD";
    if let Some(path) = std::env::var_os(CHILD) {
        let path = PathBuf::from(path);
        let mut channel = unsafe { UnixStream::from_raw_fd(0) };
        occupied(&path); occupied(&path.parent().unwrap().join("../alias/shared"));
        let other = Backing::create(&path.with_file_name("different")).unwrap();
        other.check().unwrap();
        channel.write_all(b"1").unwrap();
        let mut signal = [0]; channel.read_exact(&mut signal).unwrap(); assert_eq!(signal, *b"2");
        occupied(&path); channel.write_all(b"3").unwrap();
        channel.read_exact(&mut signal).unwrap(); assert_eq!(signal, *b"4");
        let reused = Backing::create(&path).unwrap(); reused.check().unwrap();
        return;
    }
    let dir = support::directory("kernel-name-barrier");
    let real = dir.join("real"); std::fs::create_dir(&real).unwrap();
    std::os::unix::fs::symlink(&real, dir.join("alias")).unwrap();
    let path = real.join("shared");
    let owner = Arc::new(Backing::create(&path).unwrap()); let last = owner.clone();
    let (mut channel, child_channel) = UnixStream::pair().unwrap();
    channel.set_read_timeout(Some(std::time::Duration::from_secs(20))).unwrap();
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["private_spool::tests::cross_process_barrier_keeps_alias_name_exclusive_until_last_owner", "--exact", "--nocapture"])
        .env(CHILD, &path).stdin(std::process::Stdio::from(std::os::fd::OwnedFd::from(child_channel))).spawn().unwrap();
    let mut signal = [0]; channel.read_exact(&mut signal).unwrap(); assert_eq!(signal, *b"1");
    drop(owner); last.check().unwrap(); channel.write_all(b"2").unwrap();
    channel.read_exact(&mut signal).unwrap(); assert_eq!(signal, *b"3");
    drop(last); channel.write_all(b"4").unwrap(); assert!(child.wait().unwrap().success());
    assert_eq!(std::fs::read_dir(&real).unwrap().count(), 0);
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn fork_temporarily_inherits_name_lease_until_exec() {
    use std::os::{fd::AsRawFd,unix::process::CommandExt};
    let _fork=crate::private_spool::test_fork::spawning();
    let dir=support::directory("kernel-cloexec-inheritance");let path=dir.join("shared");
    let owner=Backing::create(&path).unwrap();
    let (mut parent,child)=UnixStream::pair().unwrap();let child_fd=child.as_raw_fd();
    parent.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
    child.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
    std::thread::scope(|scope| {
        let process=scope.spawn(move|| {
            let mut command=std::process::Command::new("/bin/true");
            unsafe {command.pre_exec(move|| {
                let mut signal=0u8;
                if libc::write(child_fd,c"1".as_ptr().cast(),1)!=1 || libc::read(child_fd,(&mut signal as *mut u8).cast(),1)!=1 {
                    return Err(io::Error::last_os_error());
                }
                if signal!=b'2' {return Err(io::Error::from_raw_os_error(libc::EINVAL));}
                Ok(())
            });}
            assert!(command.status().unwrap().success());
        });
        let mut signal=[0];parent.read_exact(&mut signal).unwrap();assert_eq!(signal,*b"1");
        drop(owner);occupied(&path);
        parent.write_all(b"2").unwrap();process.join().unwrap();
    });
    drop(Backing::create(&path).unwrap());std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn occupied_objects_failed_create_and_observed_conflict_never_delete_or_revive() {
    let _fork=crate::private_spool::test_fork::no_fork();
    let dir = support::directory("kernel-name-conflict"); let path = dir.join("guard");
    std::fs::write(&path, b"foreign").unwrap(); occupied(&path);
    std::fs::remove_file(&path).unwrap();
    std::os::unix::fs::symlink("missing", &path).unwrap(); occupied(&path);
    std::fs::remove_file(&path).unwrap();
    let owner = Backing::create(&path).unwrap();
    assert_eq!(owner.file.metadata().unwrap().nlink(), 0);
    std::fs::write(&path, b"foreign").unwrap(); assert!(owner.check().is_err());
    std::fs::remove_file(&path).unwrap(); assert!(owner.check().is_err()); occupied(&path);
    drop(owner); let reused = Backing::create(&path).unwrap(); drop(reused);
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn parent_rename_cannot_change_the_lease_key_or_revive_a_stale_backing() {
    let _fork=crate::private_spool::test_fork::no_fork();
    let dir = support::directory("kernel-parent-rename"); let original = dir.join("original");
    let renamed = dir.join("renamed"); std::fs::create_dir(&original).unwrap();
    let path = original.join("same"); let owner = Backing::create(&path).unwrap();
    std::fs::rename(&original, &renamed).unwrap();
    occupied(&renamed.join("same")); assert!(owner.check().is_err());
    std::fs::create_dir(&original).unwrap();
    let replacement = Backing::create(&path).unwrap(); replacement.check().unwrap();
    assert!(owner.check().is_err()); drop(replacement); std::fs::remove_dir(&original).unwrap();
    std::fs::rename(&renamed, &original).unwrap(); assert!(owner.check().is_err());
    drop(owner); Backing::create(&path).unwrap().check().unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn full_length_names_case_sensitive_policy_and_fixed_hash_are_checked() {
    let _fork=crate::private_spool::test_fork::no_fork();
    use std::{hash::Hasher, os::fd::AsRawFd};
    #[allow(deprecated)] let hash = std::hash::SipHasher::new();
    assert_eq!(hash.finish(), 0x1e924b9d737700d7, "fixed SipHash-2-4 key algorithm changed");
    let dir = support::directory("kernel-names");
    let a = Backing::create(&dir.join("Aa")).unwrap(); let b = Backing::create(&dir.join("aa")).unwrap();
    let long = dir.join("x".repeat(255)); let owner = Backing::create(&long).unwrap(); occupied(&long);
    assert!(Backing::create(&dir.join("x".repeat(256))).is_err());
    assert!(Backing::create(&dir.join("trailing/")).is_err());
    drop((a,b,owner));
    let parent = OpenOptions::new().read(true).custom_flags(libc::O_DIRECTORY).open(&dir).unwrap();
    let flags: libc::c_long = 0x4000_0000;
    let result = unsafe { libc::ioctl(parent.as_raw_fd(), libc::FS_IOC_SETFLAGS, &flags) };
    if result == 0 {
        assert_eq!(Backing::create(&dir.join("casefold")).err().unwrap().kind(), io::ErrorKind::Unsupported);
        let flags: libc::c_long = 0;
        assert_eq!(unsafe {libc::ioctl(parent.as_raw_fd(), libc::FS_IOC_SETFLAGS, &flags)}, 0);
        eprintln!("casefold directory enabled: creation rejected as Unsupported");
    } else {
        eprintln!("casefold enable unavailable on actual QA filesystem: {}", io::Error::last_os_error());
    }
    std::fs::remove_dir_all(dir).unwrap();
}
