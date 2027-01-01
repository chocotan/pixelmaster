#[path = "directory.rs"]
mod temp;
use std::{fs, os::unix::fs::MetadataExt};
pub use temp::directory;

pub fn inode(file: &fs::File) -> (u64, u64, Option<std::time::SystemTime>) {
    let m = file.metadata().unwrap();
    assert_eq!(m.nlink(), 0);
    (m.dev(), m.ino(), m.created().ok())
}
// Inodes can be reused immediately by another parallel test; birth time does not change on writes.
pub fn fd_open(inode: (u64, u64, Option<std::time::SystemTime>)) -> bool {
    fs::read_dir("/proc/self/fd").unwrap().any(|e| {
        e.ok()
            .and_then(|e| fs::metadata(e.path()).ok())
            .is_some_and(|m| (m.dev(), m.ino(), m.created().ok()) == inode)
    })
}
