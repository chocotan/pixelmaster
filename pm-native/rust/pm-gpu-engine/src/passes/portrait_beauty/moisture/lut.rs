//! Constructor tables from runtime::portraiture_water for preset [0,0,0,20,3].
#[repr(C,align(16))]
#[derive(Clone,Copy,Debug)]
pub(super) struct Tables {
    pub luma: [[i32; 4]; 14],
    pub chroma: [[i32; 4]; 14],
    pub levels: [[i32; 4]; 5],
}
unsafe impl bytemuck::Zeroable for Tables {}
unsafe impl bytemuck::Pod for Tables {}
pub const MOISTURE_TABLE_BYTES:u64=528;
pub fn table_bytes()->Vec<u8> {bytemuck::bytes_of(&tables()).to_vec()}
pub(super) fn tables() -> Tables {
    let base = [128, 144, 160, 192, 192, 192, 192, 192, 192, 160, 144];
    let late = [704, 704, 640, 640, 576, 576, 512, 512, 448, 448, 384];
    let strength = [0, 36, 72, 88, 96];
    let mut out = Tables {
        luma: [[0; 4]; 14],
        chroma: [[0; 4]; 14],
        levels: [[0; 4]; 5],
    };
    for lv in 0..5 {
        let s = strength[lv];
        let adjusted = 100 + ((s - if s >= 64 { 64 } else { 61 }) >> 2);
        let q = adjusted * 20 * 5 / 100;
        let mut sum = 0;
        for b in 0..11 {
            let v = base[b] >> lv;
            let y = (v * q / 100) * 64;
            let t = ((v >> 2) * q) / 100;
            let c = if lv < 3 {
                t * 64
            } else {
                ((late[b] * t / 11) * 9) / 10
            };
            let i = lv * 11 + b;
            out.luma[i / 4][i % 4] = y;
            out.chroma[i / 4][i % 4] = c;
            sum += y;
        }
        let metric = (lv as i32 + 1) * (sum / 11);
        let mode = if metric < 1096 {
            2
        } else if metric < 1461 {
            if s <= 64 {
                2
            } else {
                1
            }
        } else if s > 76 {
            0
        } else if s <= 64 {
            2
        } else {
            1
        };
        out.levels[lv] = [s, mode, 64, 0];
    }
    out
}
