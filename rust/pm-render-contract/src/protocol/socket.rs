use super::*;

#[derive(Debug)]
pub struct Packet {
    pub request_id: u64,
    pub message: Message,
    pub fds: Vec<SharedHandle>,
}

#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct ProtocolSocket {
    fd: OwnedFd,
}

#[cfg(target_os = "linux")]
impl ProtocolSocket {
    pub fn pair() -> ProtocolResult<(Self, Self)> {
        let (left, right) = socketpair(
            AddressFamily::UNIX,
            SocketType::SEQPACKET,
            SocketFlags::CLOEXEC,
            None,
        )?;
        Ok((Self { fd: left }, Self { fd: right }))
    }

    pub fn from_owned_fd(fd: OwnedFd) -> Self {
        Self { fd }
    }

    pub fn into_owned_fd(self) -> OwnedFd {
        self.fd
    }

    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    pub fn set_timeout(&self, timeout: Duration) -> ProtocolResult<()> {
        set_socket_timeout(&self.fd, Timeout::Recv, Some(timeout))?;
        set_socket_timeout(&self.fd, Timeout::Send, Some(timeout))?;
        Ok(())
    }

    pub fn send(
        &self,
        request_id: u64,
        message: &Message,
        fds: &[BorrowedFd<'_>],
    ) -> ProtocolResult<()> {
        if request_id == 0 {
            return Err(ProtocolError::InvalidPacket(
                "request ID must be non-zero".into(),
            ));
        }
        message.validate()?;
        let expected_fds = message.expected_fds();
        if fds.len() != expected_fds {
            return Err(ProtocolError::DescriptorCount {
                expected: expected_fds,
                actual: fds.len(),
            });
        }
        let payload = serde_json::to_vec(message)?;
        if payload.len() > MAX_PROTOCOL_PAYLOAD {
            return Err(ProtocolError::InvalidPacket(
                "message payload exceeds the protocol envelope".into(),
            ));
        }
        let mut packet = Vec::with_capacity(HEADER_LEN + payload.len());
        packet.extend_from_slice(&MAGIC);
        packet.extend_from_slice(&(CONTRACT_VERSION as u16).to_le_bytes());
        packet.extend_from_slice(&(HEADER_LEN as u16).to_le_bytes());
        packet.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        packet.extend_from_slice(&(fds.len() as u16).to_le_bytes());
        packet.extend_from_slice(&0u16.to_le_bytes());
        packet.extend_from_slice(&request_id.to_le_bytes());
        packet.extend_from_slice(&payload);

        let mut ancillary_space =
            [MaybeUninit::<u8>::uninit(); rustix::cmsg_space!(ScmRights(MAX_PROTOCOL_FDS))];
        let mut control = SendAncillaryBuffer::new(&mut ancillary_space);
        if !fds.is_empty() && !control.push(SendAncillaryMessage::ScmRights(fds)) {
            return Err(ProtocolError::InvalidPacket(
                "failed to construct SCM_RIGHTS control message".into(),
            ));
        }
        let sent = sendmsg(
            &self.fd,
            &[IoSlice::new(&packet)],
            &mut control,
            SendFlags::NOSIGNAL,
        )?;
        if sent != packet.len() {
            return Err(ProtocolError::InvalidPacket(
                "SOCK_SEQPACKET send was truncated".into(),
            ));
        }
        Ok(())
    }

    pub fn recv(&self) -> ProtocolResult<Packet> {
        let mut packet = vec![0u8; MAX_PACKET];
        let mut ancillary_space =
            [MaybeUninit::<u8>::uninit(); rustix::cmsg_space!(ScmRights(MAX_PROTOCOL_FDS))];
        let mut control = RecvAncillaryBuffer::new(&mut ancillary_space);
        let received = recvmsg(
            &self.fd,
            &mut [IoSliceMut::new(&mut packet)],
            &mut control,
            RecvFlags::CMSG_CLOEXEC | RecvFlags::TRUNC,
        )?;
        if received.bytes == 0 {
            return Err(ProtocolError::ConnectionClosed);
        }
        if received
            .flags
            .intersects(ReturnFlags::TRUNC | ReturnFlags::CTRUNC)
            || received.bytes > packet.len()
        {
            return Err(ProtocolError::InvalidPacket(
                "packet or SCM_RIGHTS data was truncated".into(),
            ));
        }
        packet.truncate(received.bytes);

        let mut fds = Vec::new();
        for message in control.drain() {
            if let RecvAncillaryMessage::ScmRights(received_fds) = message {
                fds.extend(received_fds);
            }
        }
        let parsed = parse_packet(&packet, fds.len())?;
        let message = deserialize_message(parsed.payload)?;
        message.validate()?;
        let expected_fds = message.expected_fds();
        if parsed.fd_count != fds.len() || expected_fds != fds.len() {
            return Err(ProtocolError::DescriptorCount {
                expected: expected_fds,
                actual: fds.len(),
            });
        }
        Ok(Packet {
            request_id: parsed.request_id,
            message,
            fds,
        })
    }
}

#[cfg(not(target_os = "linux"))]
#[derive(Debug)]
pub struct ProtocolSocket {
    stream: std::net::TcpStream,
}

#[cfg(not(target_os = "linux"))]
impl ProtocolSocket {
    pub fn pair() -> ProtocolResult<(Self, Self)> {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let client = std::net::TcpStream::connect(addr)?;
        let (server, _) = listener.accept()?;
        let _ = client.set_nodelay(true);
        let _ = server.set_nodelay(true);
        Ok((Self { stream: server }, Self { stream: client }))
    }

    pub fn from_tcp_stream(stream: std::net::TcpStream) -> Self {
        let _ = stream.set_nodelay(true);
        Self { stream }
    }

    pub fn set_timeout(&self, timeout: Duration) -> ProtocolResult<()> {
        self.stream.set_read_timeout(Some(timeout))?;
        self.stream.set_write_timeout(Some(timeout))?;
        Ok(())
    }

    pub fn wait_readable(&self, timeout: Duration) -> ProtocolResult<bool> {
        let mut probe = [0u8; 1];
        if timeout.is_zero() {
            self.stream.set_nonblocking(true)?;
            let result = match self.stream.peek(&mut probe) {
                Ok(_) => Ok(true),
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    Ok(false)
                }
                Err(error) => Err(error.into()),
            };
            let _ = self.stream.set_nonblocking(false);
            return result;
        }
        let prev = self.stream.read_timeout()?;
        self.stream.set_read_timeout(Some(timeout))?;
        let result = match self.stream.peek(&mut probe) {
            Ok(_) => Ok(true),
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                Ok(false)
            }
            Err(error) => Err(error.into()),
        };
        let _ = self.stream.set_read_timeout(prev);
        result
    }

    pub fn send(
        &self,
        request_id: u64,
        message: &Message,
        fds: &[crate::SharedHandleRef<'_>],
    ) -> ProtocolResult<()> {
        use std::io::Write;

        if request_id == 0 {
            return Err(ProtocolError::InvalidPacket(
                "request ID must be non-zero".into(),
            ));
        }
        message.validate()?;
        let expected_fds = message.expected_fds();
        if fds.len() != expected_fds {
            return Err(ProtocolError::DescriptorCount {
                expected: expected_fds,
                actual: fds.len(),
            });
        }
        let payload = serde_json::to_vec(message)?;
        if payload.len() > MAX_PROTOCOL_PAYLOAD {
            return Err(ProtocolError::InvalidPacket(
                "message payload exceeds the protocol envelope".into(),
            ));
        }

        let mut frame = Vec::with_capacity(HEADER_LEN + payload.len() + fds.len() * 128);
        frame.extend_from_slice(&MAGIC);
        frame.extend_from_slice(&(CONTRACT_VERSION as u16).to_le_bytes());
        frame.extend_from_slice(&(HEADER_LEN as u16).to_le_bytes());
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(&(fds.len() as u16).to_le_bytes());
        frame.extend_from_slice(&0u16.to_le_bytes());
        frame.extend_from_slice(&request_id.to_le_bytes());
        frame.extend_from_slice(&payload);
        for handle in fds {
            let path_str = handle.path().to_str().ok_or_else(|| {
                ProtocolError::InvalidMapping("shared mapping path is not valid UTF-8".into())
            })?;
            let path_bytes = path_str.as_bytes();
            let path_len = u32::try_from(path_bytes.len()).map_err(|_| {
                ProtocolError::InvalidPacket("shared mapping path exceeds u32 length".into())
            })?;
            frame.extend_from_slice(&path_len.to_le_bytes());
            frame.extend_from_slice(path_bytes);
        }

        let mut writer = &self.stream;
        writer.write_all(&frame)?;
        writer.flush()?;
        Ok(())
    }

    pub fn recv(&self) -> ProtocolResult<Packet> {
        use std::io::Read;

        let mut reader = &self.stream;
        let mut header = [0u8; HEADER_LEN];
        match reader.read_exact(&mut header) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                return Err(ProtocolError::ConnectionClosed);
            }
            Err(error) => return Err(error.into()),
        }
        if header[..4] != MAGIC {
            return Err(ProtocolError::InvalidPacket(
                "packet header is missing or has the wrong magic".into(),
            ));
        }
        let schema = u16::from_le_bytes(header[4..6].try_into().unwrap());
        if schema != CONTRACT_VERSION as u16 {
            return Err(ProtocolError::SchemaMismatch {
                expected: CONTRACT_VERSION as u16,
                actual: schema,
            });
        }
        let header_len = u16::from_le_bytes(header[6..8].try_into().unwrap()) as usize;
        let payload_len = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
        let fd_count = u16::from_le_bytes(header[12..14].try_into().unwrap()) as usize;
        let flags = u16::from_le_bytes(header[14..16].try_into().unwrap());
        let request_id = u64::from_le_bytes(header[16..24].try_into().unwrap());
        if header_len != HEADER_LEN
            || payload_len > MAX_PROTOCOL_PAYLOAD
            || fd_count > MAX_PROTOCOL_FDS
            || flags != 0
            || request_id == 0
        {
            return Err(ProtocolError::InvalidPacket(
                "packet lengths, flags, IDs, or descriptor count are invalid".into(),
            ));
        }

        let mut payload = vec![0u8; payload_len];
        reader.read_exact(&mut payload)?;

        let mut fds = Vec::with_capacity(fd_count);
        for _ in 0..fd_count {
            let mut len_buf = [0u8; 4];
            reader.read_exact(&mut len_buf)?;
            let path_len = u32::from_le_bytes(len_buf) as usize;
            if path_len == 0 || path_len > 4096 {
                return Err(ProtocolError::InvalidPacket(
                    "invalid shared mapping path length".into(),
                ));
            }
            let mut path_bytes = vec![0u8; path_len];
            reader.read_exact(&mut path_bytes)?;
            let path_str = String::from_utf8(path_bytes).map_err(|_| {
                ProtocolError::InvalidPacket("shared mapping path is not UTF-8".into())
            })?;
            fds.push(SharedHandle::open_received(std::path::PathBuf::from(
                path_str,
            ))?);
        }

        let message = deserialize_message(&payload)?;
        message.validate()?;
        let expected_fds = message.expected_fds();
        if fd_count != fds.len() || expected_fds != fds.len() {
            return Err(ProtocolError::DescriptorCount {
                expected: expected_fds,
                actual: fds.len(),
            });
        }
        Ok(Packet {
            request_id,
            message,
            fds,
        })
    }
}

pub(super) fn deserialize_message(payload: &[u8]) -> ProtocolResult<Message> {
    let message: Message = serde_json::from_slice(payload)?;
    if serde_json::to_vec(&message)? != payload {
        return Err(ProtocolError::InvalidPacket(
            "message is not in the canonical wire encoding".into(),
        ));
    }
    Ok(message)
}

#[cfg(target_os = "linux")]
pub(super) struct ParsedPacket<'a> {
    pub(super) request_id: u64,
    pub(super) fd_count: usize,
    pub(super) payload: &'a [u8],
}

#[cfg(target_os = "linux")]
pub(super) fn parse_packet(packet: &[u8], actual_fds: usize) -> ProtocolResult<ParsedPacket<'_>> {
    if packet.len() < HEADER_LEN || packet[..4] != MAGIC {
        return Err(ProtocolError::InvalidPacket(
            "packet header is missing or has the wrong magic".into(),
        ));
    }
    let schema = u16::from_le_bytes(packet[4..6].try_into().unwrap());
    if schema != CONTRACT_VERSION as u16 {
        return Err(ProtocolError::SchemaMismatch {
            expected: CONTRACT_VERSION as u16,
            actual: schema,
        });
    }
    let header_len = u16::from_le_bytes(packet[6..8].try_into().unwrap()) as usize;
    let payload_len = u32::from_le_bytes(packet[8..12].try_into().unwrap()) as usize;
    let fd_count = u16::from_le_bytes(packet[12..14].try_into().unwrap()) as usize;
    let flags = u16::from_le_bytes(packet[14..16].try_into().unwrap());
    let request_id = u64::from_le_bytes(packet[16..24].try_into().unwrap());
    if header_len != HEADER_LEN
        || payload_len > MAX_PROTOCOL_PAYLOAD
        || fd_count > MAX_PROTOCOL_FDS
        || flags != 0
        || request_id == 0
        || header_len.checked_add(payload_len) != Some(packet.len())
    {
        return Err(ProtocolError::InvalidPacket(
            "packet lengths, flags, IDs, or descriptor count are invalid".into(),
        ));
    }
    if fd_count != actual_fds {
        return Err(ProtocolError::DescriptorCount {
            expected: fd_count,
            actual: actual_fds,
        });
    }
    Ok(ParsedPacket {
        request_id,
        fd_count,
        payload: &packet[HEADER_LEN..],
    })
}

