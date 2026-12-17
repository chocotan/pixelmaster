use super::*;
use std::io::Write;
pub fn hdr(path:&Path,extent:RenderExtent,ledger:Arc<dyn CheckpointLedger>)->Result<String> {
    let _host=Reservation::new(ledger,CheckpointMemory {host_bytes:u64::from(extent.width)*128+u64::from(extent.height)*64+65536,..Default::default()})?;
    let reader=exr::block::read(std::io::BufReader::new(std::fs::File::open(path)?),true)?;
    let meta=reader.meta_data().clone();ensure!(meta.headers.len()==1,"output has unexpected EXR layers");let header=&meta.headers[0];
    ensure!(header.layer_size==exr::math::Vec2(extent.width as usize,extent.height as usize)
        && header.own_attributes.white_luminance==Some(100.)&&header.shared_attributes.chromaticities.as_ref().is_some_and(|c|c.white==exr::math::Vec2(0.3127,0.3290)),"EXR dimensions/100nit/D65 metadata differs");
    use exr::meta::attribute::{Text,AttributeValue,SampleType};
    ensure!(header.own_attributes.other.get(&Text::from("pixelmasterPeakLinear"))==Some(&AttributeValue::F32(8.))
        && header.own_attributes.other.get(&Text::from("pixelmasterTransfer"))==Some(&AttributeValue::Text(Text::from("linear"))),"EXR headroom/transfer metadata differs");
    ensure!(header.channels.list.iter().all(|c|c.sample_type==SampleType::F32),"EXR unexpectedly quantized through half");
    let mut hasher=std::process::Command::new("sha256sum").stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).spawn()?;
    let mut input=hasher.stdin.take().unwrap();let mut pixels=0u64;let mut chunks=0u32;
    for chunk in reader.all_chunks(true)? {
        let block=exr::block::UncompressedBlock::decompress_chunk(chunk?,&meta,true)?;
        ensure!(block.index.pixel_position.0==0&&block.index.pixel_position.1==chunks as usize&&block.index.pixel_size==exr::math::Vec2(extent.width as usize,1),"EXR random row coverage skipped/overlapped");
        for (i,bytes) in block.data.chunks_exact(4).enumerate() {
            let value=f32::from_le_bytes(bytes.try_into().unwrap());let peak=if i<extent.width as usize {1.}else{8.};
            ensure!(value.is_finite()&&(0.0..=peak).contains(&value),"decoded EXR native Float/alpha range differs");
        }
        input.write_all(&block.data)?;pixels+=block.index.pixel_size.area()as u64;chunks+=1;
    }
    drop(input);let digest=hasher.wait_with_output()?;ensure!(digest.status.success()&&pixels==extent.pixels(),"EXR complete readback/hash failed");
    Ok(String::from_utf8(digest.stdout)?.split_whitespace().next().unwrap().to_owned())
}
