fn main() {
    // Reconstruct portrait_mask coverage stats from the analysis bank via the gpui crate.
    let dir = std::env::args().nth(1).expect("raw path");
    let decoded = pm_engine::decode_file(std::path::Path::new(&dir)).expect("decode");
    let mut analyzer = pm_ai::analyzer::NativePhotoAnalyzer::new("build/pixelmaster-gpui/models");
    let analysis = analyzer.analyze(&decoded).expect("analyze");
    let w = analysis.proxy_width as usize;
    let h = analysis.proxy_height as usize;
    let bank = analysis.local_tone_bank.clone().expect("bank");
    let mut cov_hist = [0u64; 9]; // buckets 0,1-25,26-50,51-75,76-99,100, ...
    let mut total = 0usize;
    let mut sum = 0u64;
    let mut max_cov = 0u8;
    let mut prot_sum = 0u64;
    for y in 0..h {
        for x in 0..w {
            let base = (y * w + x) * 68;
            let mut coverage = 0u8;
            let mut protection = 0u8;
            for slot in 0..4usize {
                coverage = coverage.max(bank[base + slot * 17 + 3]).max(bank[base + slot * 17 + 13]);
                for semantic in [6usize, 7, 8, 9, 10, 14, 15, 16] {
                    protection = protection.max(bank[base + slot * 17 + semantic]);
                }
            }
            let b = match coverage { 0=>0, 1..=25=>1, 26..=50=>2, 51..=75=>3, 76..=99=>4, _=>5 };
            cov_hist[b] += 1;
            sum += coverage as u64;
            total += 1;
            max_cov = max_cov.max(coverage);
            prot_sum += protection as u64;
        }
    }
    println!("proxy {w}x{h} total {total}");
    println!("coverage buckets: 0={} 1-25%={} 26-50%={} 51-75%={} 76-99%={} 100%={}", cov_hist[0],cov_hist[1],cov_hist[2],cov_hist[3],cov_hist[4],cov_hist[5]);
    println!("mean coverage {:.2}% max {} mean protection {:.2}%", sum as f64/total as f64/2.55, max_cov, prot_sum as f64/total as f64/2.55);
}
