use super::CachedFeatureDelta512;
#[cfg(test)]
use super::identity::PayloadKind;
use anyhow::{bail, ensure, Context, Result};
use std::io::Write;

const SPARSE_MAGIC: [u8; 8] = *b"PMRREQ1\0";
#[cfg(test)]
const TILED_MAGIC: [u8; 8] = *b"PMRTIL1\0";
#[cfg(test)]
const BLOCK_MAGIC: [u8; 8] = *b"PMRBLK1\0";
#[cfg(test)]
pub(super) fn tiled_payload_bytes(width: u32, height: u32, len: usize) -> Result<usize> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .context("tiled extent overflow")?;
    ensure!(len == expected, "tiled rgb buffer length mismatch");
    len.checked_mul(4)
        .and_then(|bytes| bytes.checked_add(24))
        .context("tiled payload size overflow")
}

pub(super) fn sparse_payload_bytes(entries: &[CachedFeatureDelta512]) -> Result<usize> {
    let mut bytes = 44usize;
    for entry in entries {
        bytes = bytes
            .checked_add(27)
            .context("sparse entry size overflow")?;
        for values in [
            Some(entry.delta_512.as_ref()),
            Some(entry.mask_512.as_ref()),
            entry.wocan_512.as_deref(),
            entry.multihead_masks_512.as_deref(),
            entry.high_freq_512.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            bytes = bytes
                .checked_add(std::mem::size_of_val(values))
                .context("sparse f32 size overflow")?;
        }
        for values in [
            &entry.wocan_512,
            &entry.multihead_masks_512,
            &entry.high_freq_512,
        ] {
            if values.is_some() {
                bytes = bytes
                    .checked_add(8)
                    .context("sparse option size overflow")?;
            }
        }
    }
    Ok(bytes)
}

struct CursorReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    check: &'a dyn Fn() -> Result<()>,
}

impl<'a> CursorReader<'a> {
    fn new(bytes: &'a [u8], check: &'a dyn Fn() -> Result<()>) -> Self {
        Self {
            bytes,
            pos: 0,
            check,
        }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .context("requestCache length overflow")?;
        if end > self.bytes.len() {
            bail!("unexpected EOF in requestCache payload");
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }

    fn f32_vec(&mut self) -> Result<Vec<f32>> {
        (self.check)()?;
        let count = usize::try_from(self.u64()?).context("f32 count exceeds address space")?;
        let raw = self.take(count.checked_mul(4).context("f32 byte length overflow")?)?;
        let mut out = Vec::with_capacity(count);
        for batch in raw.chunks(64 * 1024) {
            (self.check)()?;
            for chunk in batch.chunks_exact(4) {
                out.push(f32::from_le_bytes(chunk.try_into()?));
            }
        }
        Ok(out)
    }

    fn opt_f32_vec(&mut self) -> Result<Option<Vec<f32>>> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.f32_vec()?)),
            other => bail!("invalid option tag {other}"),
        }
    }
}

fn write_f32_slice(
    out: &mut dyn Write,
    slice: &[f32],
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    check()?;
    out.write_all(&(slice.len() as u64).to_le_bytes())?;
    let mut raw = [0u8; 64 * 1024];
    for batch in slice.chunks(raw.len() / 4) {
        check()?;
        for (&value, bytes) in batch.iter().zip(raw.chunks_exact_mut(4)) {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
        out.write_all(&raw[..batch.len() * 4])?;
    }
    Ok(())
}

fn write_opt_f32_slice(
    out: &mut dyn Write,
    slice: Option<&[f32]>,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    match slice {
        None => out.write_all(&[0])?,
        Some(s) => {
            out.write_all(&[1])?;
            write_f32_slice(out, s, check)?;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn encode_sparse_deltas(
    rois_digest: [u8; 32],
    entries: &[CachedFeatureDelta512],
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(sparse_payload_bytes(entries)?);
    write_sparse_deltas(&mut out, rois_digest, entries, check)?;
    Ok(out)
}

pub(super) fn write_sparse_deltas(
    out: &mut dyn Write,
    rois_digest: [u8; 32],
    entries: &[CachedFeatureDelta512],
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    check()?;
    out.write_all(&SPARSE_MAGIC)?;
    out.write_all(&rois_digest)?;
    out.write_all(&(entries.len() as u32).to_le_bytes())?;
    for entry in entries {
        check()?;
        out.write_all(&(entry.roi_idx as u32).to_le_bytes())?;
        out.write_all(&(entry.edge as u32).to_le_bytes())?;
        write_f32_slice(out, &entry.delta_512, check)?;
        write_f32_slice(out, &entry.mask_512, check)?;
        write_opt_f32_slice(out, entry.wocan_512.as_deref(), check)?;
        write_opt_f32_slice(out, entry.multihead_masks_512.as_deref(), check)?;
        write_opt_f32_slice(out, entry.high_freq_512.as_deref(), check)?;
    }
    Ok(())
}

pub(super) fn decode_sparse_deltas(
    bytes: &[u8],
    expected_rois_digest: [u8; 32],
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<CachedFeatureDelta512>> {
    check()?;
    let mut rd = CursorReader::new(bytes, check);
    ensure!(rd.take(8)? == SPARSE_MAGIC, "bad sparse requestCache magic");
    ensure!(
        rd.take(32)? == expected_rois_digest,
        "sparse roi manifest digest mismatch"
    );
    let count = rd.u32()? as usize;
    ensure!(
        count <= bytes.len().saturating_sub(rd.pos) / 27,
        "sparse entry count exceeds payload"
    );
    let mut entries = Vec::new();
    for _ in 0..count {
        check()?;
        let roi_idx = rd.u32()? as usize;
        let edge = rd.u32()? as usize;
        let delta_512 = rd.f32_vec()?;
        let mask_512 = rd.f32_vec()?;
        let wocan_512 = rd.opt_f32_vec()?;
        let multihead_masks_512 = rd.opt_f32_vec()?;
        let high_freq_512 = rd.opt_f32_vec()?;
        let pixels = edge
            .checked_mul(edge)
            .filter(|&pixels| pixels > 0)
            .context("invalid sparse extent")?;
        let rgb_len = pixels
            .checked_mul(3)
            .context("sparse rgb extent overflow")?;
        ensure!(
            delta_512.len() == rgb_len && mask_512.len() == pixels,
            "sparse delta/mask length mismatch"
        );
        ensure!(
            wocan_512.as_ref().is_none_or(|v| v.len() == pixels),
            "sparse wocan length mismatch"
        );
        ensure!(
            multihead_masks_512
                .as_ref()
                .is_none_or(|v| v.len() == rgb_len),
            "sparse multihead length mismatch"
        );
        ensure!(
            high_freq_512.as_ref().is_none_or(|v| v.len() == rgb_len),
            "sparse high frequency length mismatch"
        );
        entries.push(CachedFeatureDelta512 {
            roi_idx,
            edge,
            delta_512: delta_512.into(),
            mask_512: mask_512.into(),
            wocan_512: wocan_512.map(Into::into),
            multihead_masks_512: multihead_masks_512.map(Into::into),
            high_freq_512: high_freq_512.map(Into::into),
        });
    }
    ensure!(
        rd.pos == bytes.len(),
        "trailing bytes in sparse requestCache payload"
    );
    Ok(entries)
}

#[cfg(test)]
thread_local! {
    pub(super) static TILED_ENCODE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn tiled_magic(kind: PayloadKind) -> Result<[u8; 8]> {
    match kind {
        PayloadKind::EndpointRgb => Ok(TILED_MAGIC),
        PayloadKind::TiledBlockRgb => Ok(BLOCK_MAGIC),
        PayloadKind::FeatureDelta512 => bail!("not a tiled payload"),
    }
}

#[cfg(test)]
pub(super) fn encode_tiled(
    kind: PayloadKind,
    width: u32,
    height: u32,
    rgb: &[f32],
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<u8>> {
    #[cfg(test)]
    TILED_ENCODE_CALLS.with(|calls| calls.set(calls.get() + 1));
    check()?;
    let mut out = Vec::with_capacity(tiled_payload_bytes(width, height, rgb.len())?);
    out.extend_from_slice(&tiled_magic(kind)?);
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    write_f32_slice(&mut out, rgb, check)?;
    Ok(out)
}

#[cfg(test)]
pub(super) fn decode_tiled(
    kind: PayloadKind,
    bytes: &[u8],
    expected_w: u32,
    expected_h: u32,
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<f32>> {
    check()?;
    let mut rd = CursorReader::new(bytes, check);
    ensure!(
        rd.take(8)? == tiled_magic(kind)?,
        "bad tiled endpoint magic"
    );
    let w = rd.u32()?;
    let h = rd.u32()?;
    ensure!(
        w == expected_w && h == expected_h,
        "tiled endpoint dimensions mismatch"
    );
    let rgb = rd.f32_vec()?;
    tiled_payload_bytes(w, h, rgb.len())?;
    ensure!(
        rd.pos == bytes.len(),
        "trailing bytes in tiled requestCache payload"
    );
    Ok(rgb)
}
