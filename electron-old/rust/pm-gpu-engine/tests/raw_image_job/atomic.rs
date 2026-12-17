use super::fixtures;
use pm_gpu_engine::aux::ai_region::SourceEpoch;
use std::{
    sync::{mpsc, Mutex},
    time::Duration,
};

#[test]
fn source_replacement_cannot_pass_the_receipt_publication_lock() {
    let c = fixtures::fixture(0, false, 1.0);
    let p = fixtures::prepared(&c);
    let b = fixtures::bridge();
    let epoch = fixtures::transaction(&p, 0);
    let job = b.begin_private_job(epoch.clone()).unwrap();
    let ticket = b.begin_private_ticket(&job, epoch).unwrap();
    let receipt = b.checkpoint_private(&job, &[ticket]).unwrap();
    let accepted = Mutex::new(7u8);
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let (attempt_tx, attempt_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::scope(|threads| {
        let bridge = &b;
        let accepted = &accepted;
        let job = &job;
        let receipt = &receipt;
        let publication = threads.spawn(move || {
            let mut accepted = accepted.lock().unwrap();
            bridge
                .publish_private(job, receipt, || {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    *accepted = 9;
                    Ok(())
                })
                .unwrap();
        });
        entered_rx.recv().unwrap();
        let replacement = threads.spawn(|| {
            attempt_tx.send(()).unwrap();
            b.replace_source(SourceEpoch {
                source_id: 72,
                source_revision: 10,
                source_analysis_revision: 6,
            })
            .unwrap();
            done_tx.send(()).unwrap();
        });
        attempt_rx.recv().unwrap();
        assert!(done_rx.recv_timeout(Duration::from_millis(30)).is_err());
        release_tx.send(()).unwrap();
        publication.join().unwrap();
        replacement.join().unwrap();
    });
    assert_eq!(*accepted.lock().unwrap(), 9);
    assert!(b.publish_private(&job, &receipt, || Ok(())).is_err());
}
