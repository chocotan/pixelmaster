//! Source-space bank ABI. A dense page has four lanes. Larger groups use a
//! little-endian directory followed by one background plane and owner ROIs.
use super::{BANK_STRIDE, DENSE_SLOTS, PERSON_SLOTS, SEMANTICS_PER_SLOT as N};

/// Format discriminator in MaskMetadata; never a physical stride.
pub const SPARSE_CHANNELS: u32 = 69;
const MAGIC: &[u8; 4] = b"ROI1";
const HEADER: usize = 16;
const ENTRY: usize = 20; // x0, y0, x1, y1, absolute byte offset
const MAX_BYTES: usize = 512 << 20;

#[derive(Clone, Copy, Debug)]
pub struct Bank<'a> {
    bytes: &'a [u8],
    width: usize,
    height: usize,
    count: usize,
}

fn word(bytes: &[u8], at: usize) -> usize {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize
}

impl<'a> Bank<'a> {
    pub fn new(bytes: &'a [u8], width: usize, height: usize) -> Option<Self> {
        let pixels = width.checked_mul(height)?;
        if pixels == 0 || bytes.len() > MAX_BYTES {
            return None;
        }
        if bytes.len() == pixels.checked_mul(BANK_STRIDE)? {
            return Some(Self {
                bytes,
                width,
                height,
                count: DENSE_SLOTS,
            });
        }
        if bytes.len() < HEADER
            || &bytes[..4] != MAGIC
            || word(bytes, 8) != width
            || word(bytes, 12) != height
        {
            return None;
        }
        let count = word(bytes, 4);
        if !(DENSE_SLOTS + 1..=PERSON_SLOTS).contains(&count)
            || bytes.len() < HEADER + count * ENTRY
        {
            return None;
        }
        let bank = Self {
            bytes,
            width,
            height,
            count,
        };
        let mut end = bank.background_start().checked_add(pixels)?;
        for slot in 0..count {
            let [x, y, r, b] = bank.rect(slot);
            if x > r || y > b || r > width || b > height || bank.start(slot) != end {
                return None;
            }
            end = end.checked_add((r - x).checked_mul(b - y)?.checked_mul(N)?)?;
        }
        // Odd byte length distinguishes sparse data even when ROI areas sum to a dense page.
        (bytes.len() == (end | 1)).then_some(bank)
    }

    pub fn slots(self) -> usize {
        self.count
    }
    pub fn channels(self) -> u32 {
        if self.count > DENSE_SLOTS {
            SPARSE_CHANNELS
        } else {
            BANK_STRIDE as u32
        }
    }
    fn background_start(self) -> usize {
        HEADER + ENTRY * self.count
    }
    pub fn rect(self, slot: usize) -> [usize; 4] {
        if slot >= self.count {
            return [0; 4];
        }
        if self.count == DENSE_SLOTS {
            return [0, 0, self.width, self.height];
        }
        std::array::from_fn(|i| word(self.bytes, HEADER + slot * ENTRY + i * 4))
    }
    fn start(self, slot: usize) -> usize {
        word(self.bytes, HEADER + slot * ENTRY + 16)
    }
    #[inline]
    pub fn offset(self, pixel: usize, slot: usize) -> Option<usize> {
        if pixel >= self.width * self.height || slot >= self.count {
            return None;
        }
        if self.count == DENSE_SLOTS {
            return Some(pixel * BANK_STRIDE + slot * N);
        }
        let [x, y, r, b] = self.rect(slot);
        let (u, v) = (pixel % self.width, pixel / self.width);
        if u < x || u >= r || v < y || v >= b {
            return None;
        }
        Some(self.start(slot) + ((v - y) * (r - x) + (u - x)) * N)
    }
    #[inline]
    pub fn slot(self, pixel: usize, slot: usize) -> &'a [u8] {
        self.offset(pixel, slot)
            .map_or(&[0; N], |i| &self.bytes[i..i + N])
    }
    pub fn background(self, pixel: usize) -> u8 {
        if pixel >= self.width * self.height {
            return 0;
        }
        if self.count == DENSE_SLOTS {
            self.bytes[pixel * BANK_STRIDE + 11]
        } else {
            self.bytes[self.background_start() + pixel]
        }
    }
    #[inline]
    pub fn byte(self, pixel: usize, channel: usize) -> u8 {
        if channel == 11 {
            self.background(pixel)
        } else {
            self.slot(pixel, channel / N)[channel % N]
        }
    }
    pub fn has_coverage(self) -> bool {
        let start = if self.count == DENSE_SLOTS {
            0
        } else {
            self.background_start()
        };
        self.bytes[start..].iter().any(|&b| b != 0)
    }
    pub fn bytes(self) -> &'a [u8] {
        self.bytes
    }
}

pub struct BankWriter {
    bytes: Vec<u8>,
    width: usize,
    height: usize,
    count: usize,
}
impl BankWriter {
    pub fn new(width: usize, height: usize, rects: &[[u32; 4]]) -> Option<Self> {
        let pixels = width.checked_mul(height)?;
        if pixels == 0 || pixels > MAX_BYTES || rects.len() > PERSON_SLOTS {
            return None;
        }
        let count = rects.len().max(DENSE_SLOTS);
        let mut bytes = Vec::new();
        let len = if count == DENSE_SLOTS {
            pixels.checked_mul(BANK_STRIDE)?
        } else {
            bytes.extend_from_slice(MAGIC);
            for n in [count, width, height] {
                bytes.extend_from_slice(&(n as u32).to_le_bytes());
            }
            let mut end = HEADER + count * ENTRY + pixels;
            for &rect in rects {
                let [x, y, r, b] = rect.map(|v| v as usize);
                if x > r || y > b || r > width || b > height || end > MAX_BYTES {
                    return None;
                }
                for n in rect.into_iter().chain([end as u32]) {
                    bytes.extend_from_slice(&n.to_le_bytes());
                }
                end = end.checked_add((r - x).checked_mul(b - y)?.checked_mul(N)?)?;
            }
            end | 1
        };
        if len > MAX_BYTES {
            return None;
        }
        bytes.try_reserve_exact(len - bytes.len()).ok()?;
        bytes.resize(len, 0);
        Some(Self {
            bytes,
            width,
            height,
            count,
        })
    }
    pub fn view(&self) -> Bank<'_> {
        Bank {
            bytes: &self.bytes,
            width: self.width,
            height: self.height,
            count: self.count,
        }
    }
    pub fn slot_mut(&mut self, pixel: usize, slot: usize) -> &mut [u8] {
        let at = self
            .view()
            .offset(pixel, slot)
            .expect("owner ROI must cover write");
        &mut self.bytes[at..at + N]
    }
    pub fn set_background(&mut self, pixel: usize, value: u8) {
        let at = if self.count == DENSE_SLOTS {
            pixel * BANK_STRIDE + 11
        } else {
            self.view().background_start() + pixel
        };
        self.bytes[at] = value;
    }
    pub fn finish(self) -> Vec<u8> {
        self.bytes
    }
}
