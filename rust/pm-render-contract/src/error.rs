use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("invalid mapping descriptor: {0}")]
    InvalidMapping(String),
    #[error("invalid protocol packet: {0}")]
    InvalidPacket(String),
    #[error("stale revision or generation: {0}")]
    Stale(String),
    #[error("system I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("Linux syscall failed: {0}")]
    Errno(#[from] rustix::io::Errno),
}

pub type ProtocolResult<T> = Result<T, ProtocolError>;
