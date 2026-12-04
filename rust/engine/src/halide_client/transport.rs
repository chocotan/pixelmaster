use super::*;

pub(super) fn validate_frame_response(
    lifecycle: &mut Lifecycle,
    request_id: u64,
    snapshot: RevisionSnapshot,
    extent: RenderExtent,
    element_type:ElementType,
    mut packet: Packet,
) -> AttemptResult<ReadOnlyMapping> {
    if packet.request_id != request_id {
        return Err(AttemptError::Transport(anyhow!(
            "worker frame request mismatch: expected {request_id}, received {}",
            packet.request_id
        )));
    }
    match packet.message {
        Message::Frame {
            snapshot: returned,
            descriptor,
        } => {
            if returned != snapshot
                || descriptor.element_type!=element_type
                || descriptor.width != extent.width
                || descriptor.height != extent.height
            {
                return Err(AttemptError::Transport(anyhow!(
                    "worker returned a stale or wrong-sized frame"
                )));
            }
            let fd = packet.fds.pop().ok_or_else(|| {
                AttemptError::Transport(anyhow!("worker frame omitted its memfd"))
            })?;
            if !packet.fds.is_empty() {
                return Err(AttemptError::Transport(anyhow!(
                    "worker frame included extra memfds"
                )));
            }
            let mapping = ReadOnlyMapping::from_received(fd, descriptor)
                .map_err(|error| AttemptError::Transport(error.into()))?;
            if !lifecycle.accepts_frame(returned) {
                return Err(AttemptError::Transport(anyhow!(
                    "worker frame no longer matches the latest generation"
                )));
            }
            Ok(mapping)
        }
        Message::Error {
            code,
            retryable,
            detail,
        } => Err(AttemptError::worker(code, retryable, detail)),
        other => Err(AttemptError::Transport(anyhow!(
            "worker returned the wrong frame response: {other:?}"
        ))),
    }
}

pub(super) fn transport_error_code(error: &anyhow::Error) -> ErrorCode {
    for cause in error.chain() {
        if let Some(protocol) = cause.downcast_ref::<ProtocolError>() {
            if protocol.is_timeout() {
                return ErrorCode::Deadline;
            }
            if matches!(
                protocol,
                ProtocolError::DescriptorCount { .. }
                    | ProtocolError::InvalidPacket(_)
                    | ProtocolError::SchemaMismatch { .. }
            ) {
                return ErrorCode::BadMessage;
            }
        }
    }
    ErrorCode::RendererUnavailable
}

pub(super) fn protocol_transport_error(operation: &str, error: ProtocolError) -> anyhow::Error {
    if error.is_timeout() {
        ProtocolError::Deadline {
            operation: operation.into(),
        }
        .into()
    } else {
        anyhow!("Halide {operation} transport failure: {error}")
    }
}

#[cfg(target_os = "linux")]
pub(super) fn spawn_transport(worker_path: &Path) -> Result<(ProtocolSocket, Child)> {
    if !worker_path.is_file() {
        bail!("Halide worker binary is missing: {}", worker_path.display());
    }
    let (parent_socket, child_socket) = ProtocolSocket::pair()?;
    let child_fd = child_socket.into_owned_fd();
    let raw_child_fd = child_fd.as_raw_fd();
    let mut command = Command::new(worker_path);
    command
        .arg("serve")
        .arg("--fd")
        .arg(CHILD_PROTOCOL_FD.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(if std::env::var_os("PM_HALIDE_WORKER_LOG").is_some() {
            Stdio::inherit()
        } else {
            Stdio::null()
        })
        .process_group(0);
    unsafe {
        command.pre_exec(move || {
            if libc::dup2(raw_child_fd, CHILD_PROTOCOL_FD) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::fcntl(CHILD_PROTOCOL_FD, libc::F_SETFD, 0) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let child = command.spawn().context("failed to spawn Halide worker")?;
    drop(child_fd);
    Ok((parent_socket, child))
}

#[cfg(not(target_os = "linux"))]
pub(super) fn spawn_transport(worker_path: &Path) -> Result<(ProtocolSocket, Child)> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SESSION_SEQ: AtomicU64 = AtomicU64::new(1);

    if !worker_path.is_file() {
        bail!("Halide worker binary is missing: {}", worker_path.display());
    }
    let listener = std::net::TcpListener::bind("127.0.0.1:0")
        .context("bind loopback listener for Halide worker")?;
    let addr = listener.local_addr()?;
    listener.set_nonblocking(true)?;

    let seq = SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let mut hasher = Sha256::new();
    hasher.update(std::process::id().to_le_bytes());
    hasher.update(seq.to_le_bytes());
    hasher.update(nanos.to_le_bytes());
    let digest = hasher.finalize();
    let token: String = digest.iter().take(16).map(|b| format!("{b:02x}")).collect();
    let shm_dir = pm_render_contract::shm_dir()?;

    let mut command = Command::new(worker_path);
    command
        .arg("serve")
        .arg("--addr")
        .arg(addr.to_string())
        .env("PM_PROTOCOL_TOKEN", &token)
        .env("PM_SHM_DIR", &shm_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(if std::env::var_os("PM_HALIDE_WORKER_LOG").is_some() {
            Stdio::inherit()
        } else {
            Stdio::null()
        });
    let mut child = command.spawn().context("failed to spawn Halide worker")?;

    let deadline = Instant::now() + STARTUP_DEADLINE;
    let stream = loop {
        match listener.accept() {
            Ok((stream, _)) => break stream,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                if let Some(status) = child.try_wait()? {
                    bail!("Halide worker exited before connecting: {status}");
                }
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    bail!("Halide worker failed to connect within startup deadline");
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(error).context("accept Halide worker connection");
            }
        }
    };
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(STARTUP_DEADLINE))?;
    let mut received_token = [0u8; 32];
    (&stream)
        .read_exact(&mut received_token)
        .context("read Halide worker auth token")?;
    if received_token.as_slice() != token.as_bytes() {
        let _ = child.kill();
        let _ = child.wait();
        bail!("Halide worker presented invalid session token");
    }
    Ok((ProtocolSocket::from_tcp_stream(stream), child))
}

pub(super) fn next_request_id(next: &mut u64) -> Result<u64> {
    let request_id = *next;
    *next = next.checked_add(1).context("request ID overflow")?;
    if request_id == 0 {
        bail!("request ID wrapped to zero");
    }
    Ok(request_id)
}

pub(super) fn wait_for_child_until(child: &mut Child, deadline: Instant) -> bool {
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return true,
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(5));
            }
            _ => return false,
        }
    }
}

pub(super) fn force_terminate_child_before(child: &mut Child, deadline: Instant) {
    #[cfg(target_os = "linux")]
    {
        let pid = child.id() as libc::pid_t;
        unsafe {
            libc::kill(-pid, libc::SIGKILL);
        }
        let reap_deadline = (Instant::now() + FORCE_REAP_GRACE).min(deadline);
        if wait_for_child_until(child, reap_deadline) {
            return;
        }
        std::thread::spawn(move || unsafe {
            let mut status = 0;
            let _ = libc::waitpid(pid, &mut status, 0);
        });
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = child.kill();
        let reap_deadline = (Instant::now() + FORCE_REAP_GRACE).min(deadline);
        let _ = wait_for_child_until(child, reap_deadline);
    }
}

