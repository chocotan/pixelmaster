use super::*;
use super::socket::*;

    fn packet(schema: u16, payload: &[u8], declared_fds: u16) -> Vec<u8> {
        let mut packet = Vec::new();
        packet.extend_from_slice(&MAGIC);
        packet.extend_from_slice(&schema.to_le_bytes());
        packet.extend_from_slice(&(HEADER_LEN as u16).to_le_bytes());
        packet.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        packet.extend_from_slice(&declared_fds.to_le_bytes());
        packet.extend_from_slice(&0u16.to_le_bytes());
        packet.extend_from_slice(&1u64.to_le_bytes());
        packet.extend_from_slice(payload);
        packet
    }

    fn raw_send(socket: &ProtocolSocket, packet: &[u8], fds: &[BorrowedFd<'_>]) {
        let mut ancillary_space =
            [MaybeUninit::<u8>::uninit(); rustix::cmsg_space!(ScmRights(MAX_PROTOCOL_FDS))];
        let mut control = SendAncillaryBuffer::new(&mut ancillary_space);
        if !fds.is_empty() {
            assert!(control.push(SendAncillaryMessage::ScmRights(fds)));
        }
        assert_eq!(
            sendmsg(
                socket.as_fd(),
                &[IoSlice::new(packet)],
                &mut control,
                SendFlags::NOSIGNAL,
            )
            .unwrap(),
            packet.len()
        );
    }

    fn raw_send_many_fds(socket: &ProtocolSocket, packet: &[u8], fds: &[BorrowedFd<'_>]) {
        let mut ancillary_space = [MaybeUninit::<u8>::uninit(); rustix::cmsg_space!(ScmRights(64))];
        let mut control = SendAncillaryBuffer::new(&mut ancillary_space);
        assert!(control.push(SendAncillaryMessage::ScmRights(fds)));
        assert_eq!(
            sendmsg(
                socket.as_fd(),
                &[IoSlice::new(packet)],
                &mut control,
                SendFlags::NOSIGNAL,
            )
            .unwrap(),
            packet.len()
        );
    }

    #[test]
    fn legacy_contract_version_three_is_rejected_with_schema_mismatch() {
        let payload = br#"{"type":"health-check"}"#;
        assert!(matches!(
            parse_packet(&packet(3, payload, 0), 0),
            Err(ProtocolError::SchemaMismatch {
                expected: 8,
                actual: 3
            })
        ));
    }

    #[test]
    fn fixed_header_rejects_schema_length_and_fd_corruption() {
        let payload = br#"{"type":"health-check"}"#;
        assert_eq!(payload.len(), 23);
        let mut golden = vec![
            80, 77, 82, 50, 8, 0, 24, 0, 23, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
        ];
        golden.extend_from_slice(payload);
        assert_eq!(packet(CONTRACT_VERSION as u16, payload, 0), golden);
        assert!(matches!(
            parse_packet(&packet(CONTRACT_VERSION as u16 + 1, payload, 0), 0),
            Err(ProtocolError::SchemaMismatch { .. })
        ));

        let mut wrong_length = packet(CONTRACT_VERSION as u16, payload, 0);
        wrong_length[8..12].copy_from_slice(&999u32.to_le_bytes());
        assert!(matches!(
            parse_packet(&wrong_length, 0),
            Err(ProtocolError::InvalidPacket(_))
        ));
        assert!(matches!(
            parse_packet(&packet(CONTRACT_VERSION as u16, payload, 1), 0),
            Err(ProtocolError::DescriptorCount { .. })
        ));
    }

    #[test]
    fn wire_json_rejects_unknown_or_noncanonical_fields() {
        let payload = br#"{"type":"health-check","future":true}"#;
        let packet = packet(CONTRACT_VERSION as u16, payload, 0);
        let parsed = parse_packet(&packet, 0).unwrap();
        assert!(deserialize_message(parsed.payload).is_err());

        let whitespace = br#"{ "type": "health-check" }"#;
        assert!(deserialize_message(whitespace).is_err());
        let reordered = br#"{"source_id":null,"state":"starting","type":"health"}"#;
        assert!(serde_json::from_slice::<Message>(reordered).is_ok());
        assert!(deserialize_message(reordered).is_err());
        let duplicated = br#"{"type":"health-check","type":"health-check"}"#;
        assert!(deserialize_message(duplicated).is_err());
    }

    #[test]
    fn recv_rejects_hostile_missing_extra_and_truncated_ancillary_contracts() {
        let descriptor =
            MappingDescriptor::tight(MappingRole::Source, crate::ElementType::F16, 1, 1, 4, 1, 1)
                .unwrap();
        let load_payload = serde_json::to_vec(&Message::LoadSource {
            descriptor,
            encoding: crate::SourceEncoding::LinearSrgb,
            metadata: crate::SourceMetadata::default(),
            source_analysis_revision: 1,
        })
        .unwrap();
        let (sender, receiver) = ProtocolSocket::pair().unwrap();
        raw_send(
            &sender,
            &packet(CONTRACT_VERSION as u16, &load_payload, 1),
            &[],
        );
        assert!(matches!(
            receiver.recv(),
            Err(ProtocolError::DescriptorCount { .. })
        ));

        let health_payload = serde_json::to_vec(&Message::HealthCheck).unwrap();
        let extra_fd =
            rustix::fs::memfd_create("pm-extra-ancillary", rustix::fs::MemfdFlags::CLOEXEC)
                .unwrap();
        let (sender, receiver) = ProtocolSocket::pair().unwrap();
        raw_send(
            &sender,
            &packet(CONTRACT_VERSION as u16, &health_payload, 1),
            &[extra_fd.as_fd()],
        );
        assert!(matches!(
            receiver.recv(),
            Err(ProtocolError::DescriptorCount { .. })
        ));

        let (sender, receiver) = ProtocolSocket::pair().unwrap();
        raw_send(&sender, &vec![0u8; MAX_PACKET + 1], &[]);
        assert!(matches!(
            receiver.recv(),
            Err(ProtocolError::InvalidPacket(_))
        ));

        let oversized_fds = (0..32)
            .map(|index| {
                rustix::fs::memfd_create(
                    format!("pm-ctrunc-{index}"),
                    rustix::fs::MemfdFlags::CLOEXEC,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let borrowed = oversized_fds.iter().map(AsFd::as_fd).collect::<Vec<_>>();
        let (sender, receiver) = ProtocolSocket::pair().unwrap();
        raw_send_many_fds(
            &sender,
            &packet(
                CONTRACT_VERSION as u16,
                &health_payload,
                oversized_fds.len() as u16,
            ),
            &borrowed,
        );
        let fd_count_before_reject = std::fs::read_dir("/proc/self/fd").unwrap().count();
        assert!(matches!(
            receiver.recv(),
            Err(ProtocolError::InvalidPacket(detail)) if detail.contains("truncated")
        ));
        assert_eq!(
            std::fs::read_dir("/proc/self/fd").unwrap().count(),
            fd_count_before_reject,
            "truncated SCM_RIGHTS receive leaked a descriptor"
        );
        sender.send(2, &Message::HealthCheck, &[]).unwrap();
        let next = receiver.recv().unwrap();
        assert_eq!(next.request_id, 2);
        assert_eq!(next.message, Message::HealthCheck);
    }
