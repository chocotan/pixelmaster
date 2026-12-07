use super::*;

/// Header flag indicating binary wire encoding for `Message::RenderAdjusted`
/// (7,885 bytes fixed layout instead of ~18 KB JSON float text).
const FLAG_BINARY_RENDER_ADJUSTED: u16 = 1;
const BINARY_RENDER_ADJUSTED_LEN: usize = 22 * 8 + 7 * 4 + 1 + RENDER_PARAMETER_FLOATS * 4;

fn encode_binary_render_adjusted(
    snapshot: &RevisionSnapshot,
    region: &RenderRegion,
    purpose: RenderPurpose,
    parameters: &RenderParameterBlock,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(BINARY_RENDER_ADJUSTED_LEN);
    for v in [
        snapshot.source_id,
        snapshot.source_revision,
        snapshot.source_analysis_revision,
        snapshot.ai_revision,
        snapshot.geometry_revision,
        snapshot.curve_revision,
        snapshot.sidecars.ai_mask,
        snapshot.sidecars.geometry,
        snapshot.sidecars.face_mask,
        snapshot.sidecars.subject_mask,
        snapshot.sidecars.body_mask,
        snapshot.sidecars.local_tone,
        snapshot.sidecars.local_curve,
        snapshot.sidecars.local_hsl,
        snapshot.sidecars.custom_mask,
        snapshot.sidecars.curve,
        snapshot.sidecars.color_editor,
        snapshot.sidecars.inpaint,
        snapshot.schema_revision,
        snapshot.aot_revision,
        snapshot.params_revision,
        snapshot.generation,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in [
        region.extent.width,
        region.extent.height,
        region.origin_x,
        region.origin_y,
        region.canvas_width,
        region.canvas_height,
        region.halo,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.push(match purpose {
        RenderPurpose::Preview => 0u8,
        RenderPurpose::ExportTile => 1u8,
    });
    for block in &parameters.blocks {
        for lane in block {
            for &v in lane {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
    }
    debug_assert_eq!(out.len(), BINARY_RENDER_ADJUSTED_LEN);
    out
}

fn decode_binary_render_adjusted(payload: &[u8]) -> ProtocolResult<Message> {
    if payload.len() != BINARY_RENDER_ADJUSTED_LEN {
        return Err(ProtocolError::InvalidPacket(
            "binary RenderAdjusted payload has invalid length".into(),
        ));
    }
    let mut pos = 0usize;
    let next_u64 = |pos: &mut usize| {
        let v = u64::from_le_bytes(payload[*pos..*pos + 8].try_into().unwrap());
        *pos += 8;
        v
    };
    let next_u32 = |pos: &mut usize| {
        let v = u32::from_le_bytes(payload[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        v
    };
    let snapshot = RevisionSnapshot {
        source_id: next_u64(&mut pos),
        source_revision: next_u64(&mut pos),
        source_analysis_revision: next_u64(&mut pos),
        ai_revision: next_u64(&mut pos),
        geometry_revision: next_u64(&mut pos),
        curve_revision: next_u64(&mut pos),
        sidecars: SidecarRevisions {
            ai_mask: next_u64(&mut pos),
            geometry: next_u64(&mut pos),
            face_mask: next_u64(&mut pos),
            subject_mask: next_u64(&mut pos),
            body_mask: next_u64(&mut pos),
            local_tone: next_u64(&mut pos),
            local_curve: next_u64(&mut pos),
            local_hsl: next_u64(&mut pos),
            custom_mask: next_u64(&mut pos),
            curve: next_u64(&mut pos),
            color_editor: next_u64(&mut pos),
            inpaint: next_u64(&mut pos),
        },
        schema_revision: next_u64(&mut pos),
        aot_revision: next_u64(&mut pos),
        params_revision: next_u64(&mut pos),
        generation: next_u64(&mut pos),
    };
    let region = RenderRegion {
        extent: crate::RenderExtent::unchecked(next_u32(&mut pos), next_u32(&mut pos)),
        origin_x: next_u32(&mut pos),
        origin_y: next_u32(&mut pos),
        canvas_width: next_u32(&mut pos),
        canvas_height: next_u32(&mut pos),
        halo: next_u32(&mut pos),
    };
    let purpose = match payload[pos] {
        0 => RenderPurpose::Preview,
        1 => RenderPurpose::ExportTile,
        _ => {
            return Err(ProtocolError::InvalidPacket(
                "binary RenderAdjusted has invalid render purpose".into(),
            ));
        }
    };
    pos += 1;
    let parameters = Box::new(RenderParameterBlock::from_canonical_bytes(&payload[pos..])?);
    Ok(Message::RenderAdjusted {
        snapshot,
        region,
        purpose,
        parameters,
    })
}

pub(super) fn encode_wire_payload(message: &Message) -> ProtocolResult<(u16, Vec<u8>)> {
    if let Message::RenderAdjusted {
        snapshot,
        region,
        purpose,
        parameters,
    } = message
    {
        return Ok((
            FLAG_BINARY_RENDER_ADJUSTED,
            encode_binary_render_adjusted(snapshot, region, *purpose, parameters),
        ));
    }
    Ok((0u16, serde_json::to_vec(message)?))
}

pub(super) fn decode_wire_payload(flags: u16, payload: &[u8]) -> ProtocolResult<Message> {
    match flags {
        0 => deserialize_message(payload),
        FLAG_BINARY_RENDER_ADJUSTED => decode_binary_render_adjusted(payload),
        _ => Err(ProtocolError::InvalidPacket(
            "unsupported packet encoding flags".into(),
        )),
    }
}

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
        let (flags, payload) = encode_wire_payload(message)?;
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
        packet.extend_from_slice(&flags.to_le_bytes());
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
        let message = decode_wire_payload(parsed.flags, parsed.payload)?;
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
        let (flags, payload) = encode_wire_payload(message)?;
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
        frame.extend_from_slice(&flags.to_le_bytes());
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
            || (flags != 0 && flags != FLAG_BINARY_RENDER_ADJUSTED)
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

        let message = decode_wire_payload(flags, &payload)?;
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
    #[cfg(test)]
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
    pub(super) flags: u16,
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
        || (flags != 0 && flags != FLAG_BINARY_RENDER_ADJUSTED)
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
        flags,
        payload: &packet[HEADER_LEN..],
    })
}

