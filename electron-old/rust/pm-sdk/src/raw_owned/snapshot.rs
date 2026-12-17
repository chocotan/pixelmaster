use super::*;
impl State {
    pub(crate) fn accepted_snapshot(&self) -> Option<crate::OwnedRawSnapshot> {
        let accepted = self.accepted.as_ref()?;
        let epoch = accepted.lineage.epoch();
        let stamp = accepted.lineage.accepted_stamp();
        Some(crate::OwnedRawSnapshot {
            scope: "sdk-owned-raw-accepted-lineage".into(),
            transaction: epoch.transaction.clone(),
            raw: epoch.raw,
            metadata: epoch.metadata.clone(),
            model_identity: accepted.input.model_identity.clone(),
            model_session: epoch.model.session,
            weights_sha256: epoch.model.weights_sha256,
            accepted_content: stamp.content,
            accepted_auxiliary: stamp.auxiliary,
            amount: accepted.amount,
            dcp_key: format!("{:?}", accepted.lineage.dcp_key()),
        })
    }
}
