use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("connection closed")]
    ConnectionClosed,
    #[error("deadline exceeded: {operation}")]
    Deadline { operation: String },
    #[error("descriptor count mismatch: expected {expected}, received {actual}")]
    DescriptorCount { expected: usize, actual: usize },
    #[error("invalid mapping descriptor: {0}")]
    InvalidMapping(String),
    #[error("invalid protocol packet: {0}")]
    InvalidPacket(String),
    #[error("protocol schema mismatch: expected {expected}, received {actual}")]
    SchemaMismatch { expected: u16, actual: u16 },
    #[error("stale revision or generation: {0}")]
    Stale(String),
    #[error("worker lifecycle violation: {0}")]
    State(String),
    #[error("system I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("Linux syscall failed: {0}")]
    Errno(#[from] rustix::io::Errno),
    #[error("message serialization failed: {0}")]
    Json(#[from] serde_json::Error),
}

pub type ProtocolResult<T> = Result<T, ProtocolError>;

impl ProtocolError {
    pub fn is_timeout(&self) -> bool {
        match self {
            Self::Deadline { .. } => true,
            Self::Io(error) => matches!(
                error.kind(),
                std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
            ),
            #[cfg(target_os = "linux")]
            Self::Errno(error) => {
                *error == rustix::io::Errno::AGAIN || *error == rustix::io::Errno::TIMEDOUT
            }
            _ => false,
        }
    }
}
