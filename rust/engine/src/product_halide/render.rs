use super::*;

impl ProductHalideEngine {
    pub fn clear_face_mask(&self) -> Result<()> {
        // Empty 1x1 transparent mask is strict identity for portrait composition.
        self.set_face_mask_rgba(1, 1, &[0, 0, 0, 0])
    }

    pub fn set_geometry_anchors(&self, faces: &[[[f32; 4]; 64]]) -> Result<()> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        // Geometry sidecar is a flat F32 table of [ox,oy,tx,ty] anchors.
        // Product currently packs up to 8 faces * 64 anchors.
        let mut values =
            Vec::with_capacity(faces.len().saturating_mul(64).saturating_mul(4).max(4));
        if faces.is_empty() {
            // Keep a single identity anchor so the Geometry domain stays loadable.
            values.extend_from_slice(&[0.0f32, 0.0, 0.0, 0.0]);
        } else {
            for face in faces.iter().take(8) {
                for anchor in face.iter() {
                    values.extend_from_slice(anchor);
                }
            }
        }
        let width = u32::try_from(values.len() / 4).context("geometry anchor count overflow")?;
        if width == 0 {
            bail!("geometry sidecar must contain at least one anchor");
        }
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let revision = self.next_geometry_revision.fetch_add(1, Ordering::Relaxed);
        let descriptor = MappingDescriptor::tight(
            MappingRole::Sidecar,
            ElementType::F32,
            width,
            1,
            4,
            source.source_id,
            revision,
        )?;
        let mapping = SealedMemfd::create("pm-product-geometry", descriptor, &bytes)?;
        self.engine
            .load_sidecar(SidecarKind::Geometry, mapping, source.source_revision)?;
        *self.geometry.lock().expect("product halide geometry lock") = Some((width, 1, 4, bytes));
        self.accepted_geometry_revision
            .store(revision, Ordering::Release);
        Ok(())
    }

    pub fn set_warp_field(&self, width: u32, height: u32, warp_xy: &[f32]) -> Result<()> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        if width == 0 || height == 0 || width > 4096 || height > 4096 {
            bail!("dense warp field extent out of bounds: {width}x{height}");
        }
        let expected_floats =
            usize::try_from(u64::from(width) * u64::from(height) * 2).context("warp size overflow")?;
        if warp_xy.len() != expected_floats {
            bail!(
                "dense warp field float count mismatch: expected {expected_floats} for {width}x{height}x2, got {}",
                warp_xy.len()
            );
        }
        let mut bytes = Vec::with_capacity(expected_floats * 4);
        for &v in warp_xy {
            let safe = if v.is_finite() { v } else { 0.0 };
            bytes.extend_from_slice(&safe.to_le_bytes());
        }
        let revision = self.next_geometry_revision.fetch_add(1, Ordering::Relaxed);
        let descriptor = MappingDescriptor::tight(
            MappingRole::Sidecar,
            ElementType::F32,
            width,
            height,
            2,
            source.source_id,
            revision,
        )?;
        let mapping = SealedMemfd::create("pm-product-warp-field", descriptor, &bytes)?;
        self.engine
            .load_sidecar(SidecarKind::Geometry, mapping, source.source_revision)?;
        *self.geometry.lock().expect("product halide geometry lock") =
            Some((width, height, 2, bytes));
        self.accepted_geometry_revision
            .store(revision, Ordering::Release);
        Ok(())
    }

    pub fn set_local_mask(&self, width: u32, height: u32, mask: &[u8]) -> Result<()> {
        self.set_local_mask_bank(width, height, 1, mask)
    }

    pub fn set_local_mask_bank(
        &self,
        width: u32,
        height: u32,
        channels: u16,
        mask: &[u8],
    ) -> Result<()> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        let expected = usize::try_from(u64::from(width) * u64::from(height) * u64::from(channels))?;
        if channels != 1 && channels != 20 && channels != 48 && channels != 68
            || mask.len() != expected
        {
            bail!("local mask bank layout does not match its extent");
        }
        let revision = self.next_local_revision.fetch_add(1, Ordering::Relaxed);
        let descriptor = MappingDescriptor::tight(
            MappingRole::Sidecar,
            ElementType::U8,
            width,
            height,
            channels,
            source.source_id,
            revision,
        )?;
        let mapping = SealedMemfd::create("pm-product-local-mask", descriptor, mask)?;
        self.engine
            .load_sidecar(SidecarKind::LocalTone, mapping, source.source_revision)?;
        *self.local_mask.lock().expect("product halide local lock") =
            Some((width, height, channels));
        self.accepted_local_revision
            .store(revision, Ordering::Release);
        Ok(())
    }

    /// Return a sealed, cumulative RGBA8 patch without publishing it.
    pub fn remove_patch(&self, operation: &pm_render_contract::RemoveOperation) -> Result<pm_render_contract::ReadOnlyMapping> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _transaction = self.render_transaction.lock().map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        self.validate_remove_source(operation)?;
        self.engine.remove_patch(operation)
    }

    pub fn repair_state(&self)->Result<(u64,u64,u64)>{
        let _transition=self.source_transition.read().map_err(|_|anyhow::anyhow!("source transition lock poisoned"))?;
        let(id,revision)=self.source_identity().context("no active source")?;
        Ok((id,revision,self.accepted_inpaint_revision.load(Ordering::Acquire)))
    }

    /// Reserve a monotonically increasing AI revision and return the active
    /// source analysis revision. The caller must use the returned revision for
    /// both the auxiliary mask and the AI transaction.
    pub fn next_ai_revisions(&self) -> Result<(u64, u64, u64)> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("source transition lock poisoned"))?;
        let snapshot = self.engine.active_snapshot()?.context("AI transaction requires an active source")?;
        let revision = self.next_ai_revision.fetch_add(1, Ordering::Relaxed);
        Ok((snapshot.source_analysis_revision, revision, revision))
    }

    /// Attach unrotated integer Bayer to the exact developed linear source.
    pub fn load_bayer(&self, source_id: u64, source_revision: u64, raw: &crate::raw::BayerRaw, crop: [u32; 4]) -> Result<pm_render_contract::BayerMetadata> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("source transition lock poisoned"))?;
        let _transaction = self.render_transaction.lock().map_err(|_| anyhow::anyhow!("render transaction lock poisoned"))?;
        let source = self.source.lock().map_err(|_| anyhow::anyhow!("product source lock poisoned"))?;
        let source = source.as_ref().context("Bayer requires a developed original")?;
        anyhow::ensure!((source.source_id, source.source_revision) == (source_id, source_revision), "Bayer acquisition belongs to a stale source");
        anyhow::ensure!(source.encoding == SourceEncoding::LinearSrgb, "Bayer requires a LibRaw linear original");
        anyhow::ensure!([source.width, source.height] == [crop[2], crop[3]], "Bayer crop must match the developed original");
        self.engine.load_bayer(source_id, source_revision, raw, crop)
    }

    /// Check source identity under the same transition lock used to prepare the tile.
    pub fn prepare_bayer_tile(&self, source_id: u64, source_revision: u64, source_analysis_revision: u64, tensor_revision: u64, ai_revision: u64, transform: AiTransform) -> Result<PreparedAiInput> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("source transition lock poisoned"))?;
        let _transaction = self.render_transaction.lock().map_err(|_| anyhow::anyhow!("render transaction lock poisoned"))?;
        let source = self.source.lock().map_err(|_| anyhow::anyhow!("product source lock poisoned"))?;
        let source = source.as_ref().context("Bayer requires a developed original")?;
        anyhow::ensure!((source.source_id, source.source_revision) == (source_id, source_revision), "Bayer job belongs to a stale source");
        self.engine.prepare_ai_input(pm_render_contract::TensorModel::RawNindBayer, source_analysis_revision, tensor_revision, ai_revision, ai_revision, transform)
    }

    /// Load the single channel mask consumed by the worker's LaMa input
    /// preparation. It is a sidecar so the worker can reject stale masks
    /// before it renders the source ROI.
    pub fn load_ai_mask(&self, width: u32, height: u32, bytes: &[u8], revision: u64) -> Result<()> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("source transition lock poisoned"))?;
        let source = self.source.lock().map_err(|_| anyhow::anyhow!("product source lock poisoned"))?.clone().context("AI mask requires an active source")?;
        anyhow::ensure!(revision != 0, "AI mask revision must be non-zero");
        anyhow::ensure!(width > 0 && height > 0, "AI mask extent must be non-zero");
        anyhow::ensure!(u64::from(width) * u64::from(height) == bytes.len() as u64, "AI mask byte length does not match its extent");
        let descriptor = MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, width, height, 1, source.source_id, revision)?;
        let mapping = SealedMemfd::create("pm-product-ai-mask", descriptor, bytes)?;
        self.engine.load_sidecar(SidecarKind::AiMask, mapping, source.source_revision)
    }

    pub fn prepare_ai_input(&self, model: pm_render_contract::TensorModel, source_analysis_revision: u64, tensor_revision: u64, ai_revision: u64, auxiliary_revision: u64, transform: AiTransform) -> Result<PreparedAiInput> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("source transition lock poisoned"))?;
        let _transaction = self.render_transaction.lock().map_err(|_| anyhow::anyhow!("product render transaction lock poisoned"))?;
        self.engine.prepare_ai_input(model, source_analysis_revision, tensor_revision, ai_revision, auxiliary_revision, transform)
    }

    pub fn postprocess_ai_output(&self, transaction: pm_render_contract::AiTransaction, output: SealedTensorBundle) -> Result<HalideAiArtifact> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("source transition lock poisoned"))?;
        self.engine.postprocess_ai_output(transaction, output)
    }

    pub fn cancel_ai_transaction(&self, transaction: pm_render_contract::AiTransaction, reason: AiDiscardReason) -> Result<()> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("source transition lock poisoned"))?;
        self.engine.cancel_ai_transaction(transaction, reason)
    }

    /// Publish a user-requested LaMa repair independently of portrait retouch
    /// strength. Check the inference source and repair cache atomically with
    /// publication, even if the source changed after postprocessing.
    pub fn append_ai_inpaint_patch(&self, transaction: &pm_render_contract::AiTransaction, inpaint_revision: u64, rect: [u32; 4], rgba: &[u8]) -> Result<u64> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("source transition lock poisoned"))?;
        let _transaction = self.render_transaction.lock().map_err(|_| anyhow::anyhow!("product render transaction lock poisoned"))?;
        let source = self.source.lock().map_err(|_| anyhow::anyhow!("product source lock poisoned"))?.clone().context("AI patch requires an active source")?;
        let snapshot = self.engine.active_snapshot()?.context("AI patch requires an active source")?;
        anyhow::ensure!(
            transaction.model == pm_render_contract::TensorModel::Lama
                && transaction.source_id == source.source_id
                && transaction.source_revision == source.source_revision
                && transaction.source_analysis_revision == snapshot.source_analysis_revision
                && inpaint_revision == self.accepted_inpaint_revision.load(Ordering::Acquire),
            "LaMa source or accepted repair cache is stale"
        );
        anyhow::ensure!(
            transaction.transform.output_width == rect[2]
                && transaction.transform.output_height == rect[3]
                && transaction.transform.source_from_output == [1.0, 0.0, rect[0] as f32, 0.0, 1.0, rect[1] as f32],
            "LaMa patch does not match its source ROI"
        );
        anyhow::ensure!(
            rect[2] > 0
                && rect[3] > 0
                && u64::from(rect[0]) + u64::from(rect[2]) <= u64::from(source.width)
                && u64::from(rect[1]) + u64::from(rect[3]) <= u64::from(source.height),
            "AI patch is outside its source"
        );
        anyhow::ensure!(u64::from(rect[2]) * u64::from(rect[3]) * 4 == rgba.len() as u64, "AI patch byte length does not match its extent");
        let old = self.inpaint.lock().map_err(|_| anyhow::anyhow!("product inpaint lock poisoned"))?.clone();
        let mut patches = Vec::new();
        let mut manual_flags = 0u16;
        if let Some((_, bytes, descriptor)) = old {
            anyhow::ensure!(
                descriptor.source_id == source.source_id,
                "AI patch cache does not match the active source"
            );
            let header = pm_render_contract::validate_inpaint_bundle(descriptor, &bytes)?;
            anyhow::ensure!(
                header.source_width == source.width
                    && header.source_height == source.height
                    && header.source_revision == source.source_revision,
                "AI patch cache does not match the active source"
            );
            for (index, patch) in header.patches.into_iter().enumerate() {
                for kept in subtract_repair_rect(patch.source_rect, rect) {
                    let [ax, ay, _, _] = patch.atlas_rect;
                    let mut kept_rgba = Vec::with_capacity(kept[2] as usize * kept[3] as usize * 4);
                    for row in 0..kept[3] {
                        let atlas_y = u64::from(ay)
                            + u64::from(kept[1] - patch.source_rect[1])
                            + u64::from(row);
                        let atlas_x = u64::from(ax) + u64::from(kept[0] - patch.source_rect[0]);
                        let offset = (atlas_y
                            .checked_mul(u64::from(descriptor.width))
                            .and_then(|value| value.checked_add(atlas_x))
                            .and_then(|value| value.checked_mul(4))
                            .and_then(|value| usize::try_from(value).ok()))
                            .context("invalid repair atlas row")?;
                        let row_bytes = usize::try_from(u64::from(kept[2]) * 4)
                            .context("invalid repair atlas row")?;
                        let end = offset.checked_add(row_bytes).context("invalid repair atlas row")?;
                        kept_rgba.extend_from_slice(bytes.get(offset..end).context("invalid repair atlas row")?);
                    }
                    anyhow::ensure!(patches.len() < 16, "Remove exceeds patch capacity");
                    if header.manual_flags & (1 << index) != 0 { manual_flags |= 1 << patches.len(); }
                    patches.push((kept, kept_rgba));
                }
            }
        }
        anyhow::ensure!(patches.len() < 16, "Remove exceeds patch capacity");
        manual_flags |= 1 << patches.len();
        patches.push((rect, rgba.to_vec()));
        let borrowed = patches.iter().map(|(patch_rect, patch_rgba)| (*patch_rect, patch_rgba.as_slice())).collect::<Vec<_>>();
        self.set_inpaint_patches_locked_with_flags(&source, &borrowed, manual_flags)?;
        Ok(self.accepted_inpaint_revision.load(Ordering::Acquire))
    }

    /// Scores use the same accepted repaired source as patch evaluation. The
    /// bridge ranks these 48 values and persists the selected source offset.
    pub fn remove_scores(&self, operation: &pm_render_contract::RemoveOperation) -> Result<[f32;48]> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _transaction = self.render_transaction.lock().map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        self.validate_remove_source(operation)?;
        self.engine.remove_scores(operation)
    }

    pub fn remove_diagnostics(&self, width: u32, height: u32, sensitivity: u8, input: Option<&[u8]>) -> Result<Vec<u8>> {
        let _transition=self.source_transition.read().map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _transaction=self.render_transaction.lock().map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source=self.source.lock().map_err(|_| anyhow::anyhow!("product source lock is poisoned"))?.clone().context("Remove diagnostics require a source")?;
        let operation=pm_render_contract::RemoveDiagnostic { source_id: source.source_id, source_revision: source.source_revision,
            inpaint_revision: self.accepted_inpaint_revision.load(Ordering::Acquire),width,height,sensitivity,visualize: input.is_some() };
        let result=self.engine.remove_diagnostics(&operation,input)?;
        Ok(result.as_slice().to_vec())
    }

    fn validate_remove_source(&self, operation: &pm_render_contract::RemoveOperation) -> Result<ActiveSource> {
        let source = self.source.lock().map_err(|_| anyhow::anyhow!("product source lock is poisoned"))?.clone().context("Remove requires a source")?;
        if (operation.source_id,operation.source_revision) != (source.source_id,source.source_revision)
            || operation.inpaint_revision != self.accepted_inpaint_revision.load(Ordering::Acquire) {
            bail!("Remove source or accepted repair cache is stale");
        }
        operation.validate_source(source.width,source.height)?;
        Ok(source)
    }

    /// Evaluate and publish once under the source/renderer transaction. Existing
    /// AI repairs survive; only rectangles covered by the cumulative new patch
    /// are trimmed. Any budget or worker failure leaves the accepted cache intact.
    pub fn apply_remove_operation(&self, operation: &pm_render_contract::RemoveOperation) -> Result<u64> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _transaction = self.render_transaction.lock().map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self.validate_remove_source(operation)?;
        let old = self.inpaint.lock().map_err(|_| anyhow::anyhow!("product inpaint lock is poisoned"))?.clone();
        let mut patches = Vec::new();
        let mut manual_flags=0u16;
        if let Some((_, bytes, descriptor)) = old {
            anyhow::ensure!(
                descriptor.source_id == source.source_id,
                "Remove patch cache does not match the active source"
            );
            let header = pm_render_contract::validate_inpaint_bundle(descriptor,&bytes)?;
            for (index,patch) in header.patches.into_iter().enumerate() {
                for rect in subtract_repair_rect(patch.source_rect,operation.rect) {
                    let [ax,ay,_,_] = patch.atlas_rect;
                    let mut rgba = Vec::with_capacity(rect[2] as usize*rect[3] as usize*4);
                    for row in 0..rect[3] {
                        let offset = ((ay+rect[1]-patch.source_rect[1]+row) as usize*descriptor.width as usize
                            +(ax+rect[0]-patch.source_rect[0]) as usize)*4;
                        rgba.extend_from_slice(bytes.get(offset..offset+rect[2] as usize*4).context("invalid repair atlas row")?);
                    }
                    if patches.len()>=16 {bail!("Remove exceeds patch capacity");}
                    if header.manual_flags&(1<<index)!=0{manual_flags|=1<<patches.len();}
                    patches.push((rect,rgba));
                }
            }
        }
        if patches.len() >= 16 { bail!("Remove exceeds the 16 patch cache budget"); }
        let mapping = self.engine.remove_patch(operation)?;
        manual_flags|=1<<patches.len();
        patches.push((operation.rect,mapping.as_slice().to_vec()));
        let borrowed = patches.iter().map(|(rect,rgba)| (*rect,rgba.as_slice())).collect::<Vec<_>>();
        self.set_inpaint_patches_locked_with_flags(&source,&borrowed,manual_flags)?;
        Ok(self.accepted_inpaint_revision.load(Ordering::Acquire))
    }

    /// Snapshot the accepted repair atlas as source-coordinate tiles, retaining
    /// the manual bit for each patch so a document replay can roll back losslessly.
    pub fn inpaint_patches_snapshot(&self) -> Result<Vec<([u32; 4], Vec<u8>, bool)>> {
        let _transition = self.source_transition.read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self.render_transaction.lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self.source.lock().map_err(|_| anyhow::anyhow!("product source lock is poisoned"))?
            .clone().context("no Halide source loaded")?;
        self.inpaint_snapshot_locked(&source)
    }

    fn inpaint_snapshot_locked(&self, source: &ActiveSource) -> Result<Vec<([u32; 4], Vec<u8>, bool)>> {
        let Some((_, bytes, descriptor)) = self.inpaint.lock()
            .map_err(|_| anyhow::anyhow!("product inpaint lock is poisoned"))?.clone() else {
            return Ok(Vec::new());
        };
        anyhow::ensure!(descriptor.source_id == source.source_id, "repair cache belongs to another source");
        let header = pm_render_contract::validate_inpaint_bundle(descriptor, &bytes)?;
        anyhow::ensure!(header.source_width == source.width && header.source_height == source.height
            && header.source_revision == source.source_revision, "repair cache source identity is stale");
        let mut patches = Vec::with_capacity(header.patches.len());
        for (index, patch) in header.patches.into_iter().enumerate() {
            let [ax, ay, _, _] = patch.atlas_rect;
            let mut rgba = Vec::with_capacity(patch.source_rect[2] as usize * patch.source_rect[3] as usize * 4);
            for row in 0..patch.source_rect[3] {
                let offset = (u64::from(ay + row) * u64::from(descriptor.width) + u64::from(ax)) * 4;
                let row_bytes = usize::try_from(u64::from(patch.source_rect[2]) * 4)?;
                let start = usize::try_from(offset)?;
                rgba.extend_from_slice(bytes.get(start..start + row_bytes).context("repair atlas row is truncated")?);
            }
            patches.push((patch.source_rect, rgba, header.manual_flags & (1 << index) != 0));
        }
        Ok(patches)
    }

    /// Keep the untrimmed automatic base independently of cumulative manual ROIs.
    pub fn replace_automatic_inpaint_patches(&self, patches: &[([u32;4], &[u8])]) -> Result<()> {
        let _transition=self.source_transition.read().map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render=self.render_transaction.lock().map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source=self.source.lock().map_err(|_| anyhow::anyhow!("product source lock is poisoned"))?.clone().context("no Halide source loaded")?;
        let automatic=patches.iter().map(|(rect,bytes)| (*rect,bytes.to_vec(),false)).collect::<Vec<_>>();
        let mut composed=automatic.clone();
        composed.extend(self.inpaint_snapshot_locked(&source)?.into_iter().filter(|(_,_,manual)| *manual));
        anyhow::ensure!(composed.len()<=16,"automatic/manual repair cache exceeds capacity");
        let borrowed=composed.iter().map(|(rect,bytes,_)| (*rect,bytes.as_slice())).collect::<Vec<_>>();
        let mut flags=0;
        for (index,(_,_,manual)) in composed.iter().enumerate() { if *manual { flags|=1<<index; } }
        let mut base=self.automatic_inpaint.lock().map_err(|_| anyhow::anyhow!("automatic inpaint lock poisoned"))?;
        self.set_inpaint_patches_locked_with_flags(&source,&borrowed,flags)?;
        *base=automatic;
        Ok(())
    }

    pub fn automatic_inpaint_patches_snapshot(&self) -> Result<Vec<([u32;4],Vec<u8>,bool)>> {
        let _transition=self.source_transition.read().map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        Ok(self.automatic_inpaint.lock().map_err(|_| anyhow::anyhow!("automatic inpaint lock poisoned"))?.clone())
    }

    /// Atomically replace the accepted repair cache with source-coordinate tiles.
    pub fn replace_inpaint_patches(&self, patches: &[([u32; 4], Vec<u8>, bool)]) -> Result<()> {
        let _transition = self.source_transition.read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self.render_transaction.lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self.source.lock().map_err(|_| anyhow::anyhow!("product source lock is poisoned"))?
            .clone().context("no Halide source loaded")?;
        anyhow::ensure!(patches.len() <= 16, "Remove exceeds the 16 patch cache budget");
        let borrowed = patches.iter().map(|(rect, rgba, _)| (*rect, rgba.as_slice())).collect::<Vec<_>>();
        let mut manual_flags = 0u16;
        for (index, (_, _, manual)) in patches.iter().enumerate() {
            if *manual { manual_flags |= 1 << index; }
        }
        self.set_inpaint_patches_locked_with_flags(&source, &borrowed, manual_flags)
    }

    pub fn set_inpaint_patches(&self, patches: &[([u32; 4], &[u8])]) -> Result<()> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        self.set_inpaint_patches_locked(&source,patches)
    }

    fn set_inpaint_patches_locked(&self, source: &ActiveSource, patches: &[([u32;4], &[u8])]) -> Result<()> {
        self.set_inpaint_patches_locked_with_flags(source,patches,0)
    }

    fn set_inpaint_patches_locked_with_flags(&self, source: &ActiveSource, patches: &[([u32;4], &[u8])],manual_flags:u16) -> Result<()> {
        let built = if patches.is_empty() {
            build_inpaint_bundle(source.width, source.height, source.source_revision, &[])?
        } else {
            let tiles = inpaint_tiles(source.width, source.height, patches)?;
            let owned = tiles
                .iter()
                .map(|(rect, rgba)| pm_render_contract::InpaintBundlePatch {
                    source_rect: *rect,
                    rgba,
                })
                .collect::<Vec<_>>();
            let mut tiled_flags = 0u16;
            let mut tile_index = 0usize;
            for (patch_index, (rect, _)) in patches.iter().enumerate() {
                let tile_count = usize::try_from(rect[2].div_ceil(MAX_INPAINT_PATCH_EDGE))?
                    .checked_mul(usize::try_from(rect[3].div_ceil(MAX_INPAINT_PATCH_EDGE))?)
                    .context("inpaint tile count overflow")?;
                if manual_flags & (1u16 << patch_index) != 0 {
                    for index in tile_index..tile_index + tile_count {
                        tiled_flags |= 1u16 << index;
                    }
                }
                tile_index = tile_index
                    .checked_add(tile_count)
                    .context("inpaint tile count overflow")?;
            }
            anyhow::ensure!(tile_index == tiles.len(), "inpaint tile ownership is inconsistent");
            pm_render_contract::build_inpaint_bundle_with_flags(
                source.width,
                source.height,
                source.source_revision,
                &owned,
                tiled_flags,
            )?
        };
        let revision = self.next_inpaint_revision.fetch_add(1, Ordering::Relaxed);
        let descriptor = built.mapping_descriptor(source.source_id, revision)?;
        let mapping = SealedMemfd::create("pm-product-inpaint", descriptor, &built.bytes)?;
        self.engine
            .load_sidecar(SidecarKind::Inpaint, mapping, source.source_revision)?;
        *self.inpaint.lock().expect("product halide inpaint lock") =
            Some((revision, built.bytes, descriptor));
        self.accepted_inpaint_revision
            .store(revision, Ordering::Release);
        Ok(())
    }

    pub fn render_rgba(&self, out_w: u32, out_h: u32, params: &AdjustParams) -> Result<Frame> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        // Full-source requests always go through the tiled export owner so 100MP
        // canvases never attempt a single preview-envelope-sized export region.
        if out_w == source.width && out_h == source.height {
            return self.export_rgba_with_tile_edge_locked(params, PRODUCT_EXPORT_TILE_EDGE);
        }
        let extent = RenderExtent::preview(out_w, out_h)
            .context("requested preview extent exceeds product envelope")?;
        self.ensure_local_hsl_sidecar(params)?;
        let snapshot = self.next_snapshot(&source)?;
        let sidecars = self.current_sidecars(&source, &snapshot)?;
        let parameters = HalideParameterSnapshot::new(snapshot.params_revision, *params, sidecars)?
            .with_crop_source(source.width, source.height)?;
        let started = std::time::Instant::now();
        let mapping = self
            .engine
            .request_adjusted_frame(snapshot, extent, parameters)?;
        let rgba = mapping.as_slice().to_vec();
        Ok(Frame {
            rgba,
            width: out_w,
            height: out_h,
            gpu_ms: started.elapsed().as_secs_f64() * 1000.0,
            mip: 0,
        })
    }

    pub fn output_size(&self, params: &AdjustParams) -> Result<(u32, u32)> {
        let (width, height) = self.source_size().context("no source loaded")?;
        Ok(params.crop.frame(crate::crop::SourceSize { width, height })
            .map_err(anyhow::Error::msg)?.native_size())
    }

    /// Adjusted render of an output-space region at native resolution (1:1).
    /// Used for the zoomed canvas overlay; the rect must fit the preview envelope.
    pub fn render_region_rgba(
        &self,
        origin_x: u32,
        origin_y: u32,
        out_w: u32,
        out_h: u32,
        params: &AdjustParams,
    ) -> Result<Frame> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        let extent = RenderExtent::preview(out_w, out_h)
            .context("requested region extent exceeds product envelope")?;
        let (canvas_w, canvas_h) = params.crop
            .frame(crate::crop::SourceSize { width: source.width, height: source.height })
            .map_err(anyhow::Error::msg)?.native_size();
        let region = RenderRegion::export_tile(
            extent,
            origin_x,
            origin_y,
            canvas_w,
            canvas_h,
            0,
        )
        .context("requested region outside source canvas")?;
        self.ensure_local_hsl_sidecar(params)?;
        let params_revision = self.next_params_revision.fetch_add(1, Ordering::Relaxed);
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
        let snapshot = self.snapshot_template(&source, params_revision, generation)?;
        let sidecars = self.current_sidecars(&source, &snapshot)?;
        let parameters = HalideParameterSnapshot::new(params_revision, *params, sidecars)?
            .with_crop_source(source.width, source.height)?;
        let started = std::time::Instant::now();
        let mapping = if origin_x == 0 && origin_y == 0 && out_w == canvas_w && out_h == canvas_h {
            self.engine.request_adjusted_frame(snapshot, extent, parameters)?
        } else {
            self.engine
                .request_adjusted_export_region(snapshot, region, parameters)?
        };
        let rgba = mapping.as_slice().to_vec();
        Ok(Frame {
            rgba,
            width: out_w,
            height: out_h,
            gpu_ms: started.elapsed().as_secs_f64() * 1000.0,
            mip: 0,
        })
    }

    /// Full-source adjusted export using bounded export tiles.
    pub fn export_rgba(&self, params: &AdjustParams) -> Result<Frame> {
        self.export_rgba_with_tile_edge(params, PRODUCT_EXPORT_TILE_EDGE)
    }
    pub fn export_hdr_rgba(&self,params:&AdjustParams)->Result<crate::hdr::HdrFrame> {
        anyhow::ensure!(params.hdr_enabled,"HDR export requires HDR enabled");
        let _transition=self.source_transition.read().map_err(|_|anyhow::anyhow!("product source transition lock poisoned"))?;
        let _render=self.render_transaction.lock().map_err(|_|anyhow::anyhow!("product render transaction lock poisoned"))?;
        let frame=self.export_bytes_with_tile_edge_locked(params,1024,true)?;
        crate::hdr::HdrFrame::from_render_bytes(frame.width,frame.height,&frame.rgba,params.hdr_max_ev)
    }

    /// Full-source adjusted export with an explicit core-tile edge (test/product).
    pub fn export_rgba_with_tile_edge(
        &self,
        params: &AdjustParams,
        tile_edge: u32,
    ) -> Result<Frame> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        self.export_rgba_with_tile_edge_locked(params, tile_edge)
    }

    fn export_rgba_with_tile_edge_locked(
        &self,
        params: &AdjustParams,
        tile_edge: u32,
    ) -> Result<Frame> {
        self.export_bytes_with_tile_edge_locked(params,tile_edge,false)
    }
    fn export_bytes_with_tile_edge_locked(&self,params:&AdjustParams,tile_edge:u32,hdr:bool)->Result<Frame> {
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        let (canvas_w, canvas_h) = params.crop
            .frame(crate::crop::SourceSize { width: source.width, height: source.height })
            .map_err(anyhow::Error::msg)?.native_size();
        let (tile_w, tile_h) = choose_export_tile_size(canvas_w, canvas_h, tile_edge, self.backend)?;
        let bytes_per_pixel=if hdr {16u64} else {4};
        let byte_len = usize::try_from(u64::from(canvas_w) * u64::from(canvas_h) * bytes_per_pixel)
            .context("export RGBA byte length overflow")?;
        let mut rgba = vec![0u8; byte_len];
        let row_stride =
            usize::try_from(u64::from(canvas_w) * bytes_per_pixel).context("export row stride overflow")?;

        // One parameter block identity for the whole export. Each tile advances only
        // generation so equal-revision content stays byte-identical.
        let params_revision = self.next_params_revision.fetch_add(1, Ordering::Relaxed);
        self.ensure_local_hsl_sidecar(params)?;
        let base_snapshot = self.snapshot_template(&source, params_revision, 0)?;
        let sidecars = self.current_sidecars(&source, &base_snapshot)?;
        let parameters = HalideParameterSnapshot::new(params_revision, *params, sidecars)?
            .with_crop_source(source.width, source.height)?;
        let parameters=if hdr {parameters.with_hdr_export()?} else {parameters};

        let started = std::time::Instant::now();
        let mut origin_y = 0u32;
        while origin_y < canvas_h {
            let core_h = tile_h.min(canvas_h - origin_y);
            let mut origin_x = 0u32;
            while origin_x < canvas_w {
                let core_w = tile_w.min(canvas_w - origin_x);
                let extent = RenderExtent::preview(core_w, core_h).with_context(|| {
                    format!(
                        "export tile {core_w}x{core_h} exceeds preview envelope at origin ({origin_x},{origin_y})"
                    )
                })?;
                let region =
                    RenderRegion::export_tile(extent, origin_x, origin_y, canvas_w, canvas_h, 0)?;
                let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
                let snapshot = self.snapshot_template(&source, params_revision, generation)?;
                let mapping = self
                    .engine
                    .request_adjusted_export_region(snapshot, region, parameters)?;
                let tile = mapping.as_slice();
                let expected = usize::try_from(u64::from(core_w) * u64::from(core_h) * bytes_per_pixel)
                    .context("export tile byte length overflow")?;
                if tile.len() != expected {
                    bail!(
                        "export tile mapping length mismatch: got {} want {expected}",
                        tile.len()
                    );
                }
                let tile_row_bytes = usize::try_from(u64::from(core_w) * bytes_per_pixel)
                    .context("export tile row bytes overflow")?;
                for row in 0..core_h as usize {
                    let src_off = row * tile_row_bytes;
                    let dst_off = (origin_y as usize + row) * row_stride + origin_x as usize * bytes_per_pixel as usize;
                    rgba[dst_off..dst_off + tile_row_bytes]
                        .copy_from_slice(&tile[src_off..src_off + tile_row_bytes]);
                }
                origin_x = origin_x
                    .checked_add(core_w)
                    .context("export tile origin_x overflow")?;
            }
            origin_y = origin_y
                .checked_add(core_h)
                .context("export tile origin_y overflow")?;
        }

        Ok(Frame {
            rgba,
            width: canvas_w,
            height: canvas_h,
            gpu_ms: started.elapsed().as_secs_f64() * 1000.0,
            mip: 0,
        })
    }

    /// Describe the product export tile grid without rendering.
    pub fn export_tile_plan(&self, tile_edge: u32) -> Result<ProductExportTilePlan> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        let (tile_w, tile_h) = choose_export_tile_size(source.width, source.height, tile_edge, self.backend)?;
        let tiles_x = source.width.div_ceil(tile_w);
        let tiles_y = source.height.div_ceil(tile_h);
        let tile_count = u64::from(tiles_x)
            .checked_mul(u64::from(tiles_y))
            .context("export tile count overflow")?;
        let max_tile_pixels = u64::from(tile_w) * u64::from(tile_h);
        let max_tile_rgba_bytes = max_tile_pixels
            .checked_mul(4)
            .context("export tile rgba bytes overflow")?;
        Ok(ProductExportTilePlan {
            canvas_width: source.width,
            canvas_height: source.height,
            canvas_pixels: u64::from(source.width) * u64::from(source.height),
            tile_width: tile_w,
            tile_height: tile_h,
            tiles_x,
            tiles_y,
            tile_count,
            max_tile_pixels,
            max_tile_rgba_bytes,
        })
    }

}
