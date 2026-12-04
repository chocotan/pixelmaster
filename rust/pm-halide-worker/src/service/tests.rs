    use super::*;

    #[test]
    fn queued_requests_and_disconnects_do_not_trigger_idle_trim() {
        let (client, worker) = ProtocolSocket::pair().unwrap();
        assert!(!wait_for_request(&worker, Duration::ZERO).unwrap());
        client.send(1, &Message::HealthCheck, &[]).unwrap();
        assert_eq!(
            recv_when_idle(&worker, || panic!("queued request must prevent trimming"))
                .unwrap()
                .request_id,
            1
        );
        drop(client);
        assert!(matches!(
            recv_when_idle(&worker, || panic!("disconnect must prevent trimming")),
            Err(ProtocolError::ConnectionClosed)
        ));
    }

    #[test]
    fn idle_trim_runs_once_then_rearms_after_a_request() {
        let (client, worker) = ProtocolSocket::pair().unwrap();
        client.set_timeout(Duration::from_secs(2)).unwrap();
        let (trimmed, trims) = std::sync::mpsc::channel();
        let started = Instant::now();
        let thread = std::thread::spawn(move || {
            for _ in 0..2 {
                let packet = recv_when_idle(&worker, || {
                    trimmed.send(Instant::now()).unwrap();
                    Ok(())
                })?;
                worker.send(
                    packet.request_id,
                    &Message::Ack {
                        acked_request_id: packet.request_id,
                    },
                    &[],
                )?;
            }
            ProtocolResult::Ok(())
        });
        let first_trim = trims.recv_timeout(IDLE_TRIM * 2).unwrap();
        assert!(first_trim.duration_since(started) >= IDLE_TRIM);
        assert!(matches!(
            trims.recv_timeout(IDLE_TRIM + Duration::from_millis(100)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ));
        client.send(1, &Message::HealthCheck, &[]).unwrap();
        assert_eq!(client.recv().unwrap().request_id, 1);
        let resumed = Instant::now();
        let second_trim = trims.recv_timeout(IDLE_TRIM * 2).unwrap();
        // Ack receipt can lag the start of the service's next idle interval.
        assert!(second_trim.duration_since(resumed) >= IDLE_TRIM - Duration::from_millis(100));
        client.send(2, &Message::HealthCheck, &[]).unwrap();
        assert_eq!(client.recv().unwrap().request_id, 2);
        thread.join().unwrap().unwrap();
    }

    #[test]
    fn idle_trim_errors_propagate_without_receiving_another_request() {
        let (_client, worker) = ProtocolSocket::pair().unwrap();
        let error = recv_when_idle(&worker, || {
            Err(ProtocolError::State("native readback failed".into()))
        })
        .unwrap_err();
        assert!(matches!(error, ProtocolError::State(detail) if detail == "native readback failed"));
    }

    #[test]
    fn mapping_history_rejects_duplicates_and_fails_closed_without_eviction() {
        let first = MappingIdentity {
            device: 1,
            inode: 10,
        };
        let second = MappingIdentity {
            device: 1,
            inode: 11,
        };
        let overflow = MappingIdentity {
            device: 1,
            inode: 12,
        };
        let mut history = MappingHistory::with_capacity(2);
        history.remember(first).unwrap();
        assert_eq!(
            history.remember(first).unwrap_err().code,
            ErrorCode::BadDescriptor
        );
        history.remember(second).unwrap();
        assert_eq!(
            history.remember(overflow).unwrap_err().code,
            ErrorCode::MappingCapacity
        );
        assert_eq!(
            history.remember(first).unwrap_err().code,
            ErrorCode::BadDescriptor
        );
    }
