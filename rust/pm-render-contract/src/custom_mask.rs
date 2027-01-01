use crate::protocol::{CUSTOM_MASK_SLOTS, LOCAL_ADJUSTMENT_SEMANTICS};
use crate::semantics::{CustomMaskKindCode, CustomMaskOpCode};
use crate::{ElementType,MappingDescriptor,MappingRole,ProtocolError,ProtocolResult,RenderExtent,MAX_SOURCE_DIMENSION};
use serde::{Deserialize,Serialize};
pub const MAX_CUSTOM_MASK_COMPONENTS:usize=1024;
pub const MAX_CUSTOM_MASK_POINTS:usize=4096;
pub const CUSTOM_MASK_PROXY_EDGE:u32=1024;
pub const CUSTOM_MASK_CONTROL_FLOATS:usize=16;
pub const MAX_CUSTOM_MASK_PRIMITIVES:usize=MAX_CUSTOM_MASK_COMPONENTS+MAX_CUSTOM_MASK_POINTS;
pub const MAX_CUSTOM_RASTER_PLANES:usize=64;

/// Size of a source-aligned mask proxy. Callers validate source dimensions first.
/// Do not enlarge small images or truncate the short edge of an odd-sized source.
pub fn custom_mask_proxy_extent(width: u32, height: u32) -> RenderExtent {
    let long = width.max(height);
    if long <= CUSTOM_MASK_PROXY_EDGE {
        return RenderExtent::unchecked(width, height);
    }
    let long = u64::from(long);
    let scale = |side: u32| {
        ((u64::from(side) * u64::from(CUSTOM_MASK_PROXY_EDGE) + long / 2) / long).max(1) as u32
    };
    RenderExtent::unchecked(scale(width), scale(height))
}

/// Select the same original texel for range picking and GPU mask rasterization.
/// The lengths are positive. Keep the f32 multiply before division at pixel edges.
#[inline]
pub fn mask_source_texel(texel: u32, source_len: u32, proxy_len: u32) -> u32 {
    (((texel as f32 + 0.5) * source_len as f32 / proxy_len as f32).floor() as u32)
        .min(source_len - 1)
}

/// Pack `(plane_id, width, height, alpha_u8)` planes into the self-describing u32 storage
/// buffer consumed by `aux_custom_mask.wgsl`:
/// `[count, 0, (plane_id, w, h, byte_offset) * count, u8_alpha_payload...]` (4-byte aligned).
pub fn pack_custom_raster_planes(planes:&[(u16,u32,u32,&[u8])])->ProtocolResult<Vec<u8>> {
    if planes.len()>MAX_CUSTOM_RASTER_PLANES { return Err(invalid()); }
    let mut out=Vec::new();
    out.extend_from_slice(&(planes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    let header_bytes=(2usize+planes.len()*4)*4;
    let mut payload_offset=header_bytes;
    let mut offsets=Vec::with_capacity(planes.len());
    for &(plane_id,w,h,alpha) in planes {
        if usize::from(plane_id)>=MAX_CUSTOM_RASTER_PLANES || w==0 || h==0 { return Err(invalid()); }
        let expected=(w as usize).checked_mul(h as usize).ok_or_else(invalid)?;
        if alpha.len()!=expected { return Err(invalid()); }
        let off_u32=u32::try_from(payload_offset).map_err(|_|invalid())?;
        offsets.push(off_u32);
        payload_offset=payload_offset.checked_add(alpha.len().div_ceil(4)*4).ok_or_else(invalid)?;
    }
    for (&(plane_id,w,h,_),&off) in planes.iter().zip(&offsets) {
        out.extend_from_slice(&u32::from(plane_id).to_le_bytes());
        out.extend_from_slice(&w.to_le_bytes());
        out.extend_from_slice(&h.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
    }
    for &(_,_,_,alpha) in planes {
        out.extend_from_slice(alpha);
        while out.len()%4!=0 { out.push(0); }
    }
    Ok(out)
}

fn default_density()->f32 { 1.0 }
fn default_true()->bool { true }

/// Semantic origin tag for computed soft alpha raster components so batch sync
/// and presets can recompute pure AI semantic masks on target photos.
#[derive(Clone,Copy,Debug,Deserialize,PartialEq,Eq,Hash,Serialize)]
#[serde(rename_all="kebab-case")]
pub enum RasterMaskOrigin {
    /// Universal auto-subject (person semantic or Depth+SAM2 non-portrait foreground).
    Subject,
    /// Smart background (`1 - Subject`).
    Background,
    /// Guided-filter refined AI sky.
    Sky,
    /// Interactive click/box segmented object (photo-bound).
    SmartObject,
    /// Bitmask (`1 << class_id`) of 12-class semantic `SceneClass` targets (`scene_pet_seg`).
    SceneClasses(u16),
}

impl RasterMaskOrigin {
    /// Pure scene-semantic origins can be recomputed dynamically on target photos.
    #[inline]
    pub const fn is_recomputable_on_sync(self)->bool {
        match self {
            Self::Subject | Self::Background | Self::Sky => true,
            Self::SceneClasses(bits) => bits != 0,
            Self::SmartObject => false,
        }
    }
}

/// Strategy when batch-syncing local masks onto target photos.
#[derive(Clone,Copy,Debug,Default,Deserialize,PartialEq,Eq,Hash,Serialize)]
#[serde(rename_all="kebab-case")]
pub enum MaskSyncMode {
    /// Clear existing target local masks before applying synced masks.
    #[default]
    Replace,
    /// Preserve existing target local masks and append synced masks into free slots.
    Append,
}

#[derive(Clone,Copy,Debug,Deserialize,PartialEq,Serialize)]
#[serde(rename_all="kebab-case")]
pub enum CustomMaskOperation { Add,Subtract,Intersect }
/// Source-normalized controls; brush radius uses the shorter edge. Pixel work
/// belongs to Halide. Color ranges sample immutable scene-linear sRGB (D65).
#[derive(Clone,Debug,Deserialize,PartialEq,Serialize)]
#[serde(tag="kind",rename_all="kebab-case",deny_unknown_fields)]
pub enum CustomMaskGeometry {
    Brush { points:Vec<[f32;2]>,radius:f32,feather:f32,density:f32 },
    Linear { start:[f32;2],end:[f32;2],feather:f32,density:f32 },
    Radial { center:[f32;2],radii:[f32;2],feather:f32,density:f32 },
    /// As for Radial, normalize the two radii by source width and height respectively.
    /// Rotate the resulting pixel-space ellipse clockwise by `angle` radians (Y down).
    RotatedRadial { center:[f32;2],radii:[f32;2],angle:f32,feather:f32,density:f32 },
    LuminanceRange { lower:f32,upper:f32,feather:f32,density:f32 },
    ColorRange { color_space:CustomMaskColorSpace,rgb:[f32;3],tolerance:f32,feather:f32,density:f32 },
    /// Live semantic coverage from the source's existing 68-channel AI bank.
    Semantic { mask:u8,semantic:u8 },
    /// Preserve an inverted base before subsequent Add/Subtract components.
    InvertPrevious,
    /// Soft 8-bit alpha plane registered in the session's custom raster pool
    /// (universal Subject, smart Background, AI Sky, or interactive SAM 2 SmartObject).
    Raster {
        plane_id:u16,
        #[serde(default)]
        feather:f32,
        #[serde(default="default_density")]
        density:f32,
        #[serde(default)]
        semantic_origin:Option<RasterMaskOrigin>,
    },
}
#[derive(Clone,Copy,Debug,Deserialize,PartialEq,Serialize)]
#[serde(rename_all="kebab-case")]
pub enum CustomMaskColorSpace { LinearSrgb }
#[derive(Clone,Debug,Deserialize,PartialEq,Serialize)]
#[serde(deny_unknown_fields)]
pub struct CustomMaskComponent { pub operation:CustomMaskOperation,pub geometry:CustomMaskGeometry }
impl CustomMaskComponent {
    /// Returns `true` when this component is purely semantic, geometric (normalized), or
    /// range-based and can be safely synced across different photos without pixel misalignment.
    #[inline]
    pub fn is_sync_eligible(&self)->bool {
        match &self.geometry {
            CustomMaskGeometry::Brush {..}=>false,
            CustomMaskGeometry::Raster {semantic_origin,..}=>{
                semantic_origin.is_some_and(RasterMaskOrigin::is_recomputable_on_sync)
            }
            CustomMaskGeometry::Semantic {mask,..}=>*mask<=1,
            CustomMaskGeometry::Linear {..}
            | CustomMaskGeometry::Radial {..}
            | CustomMaskGeometry::RotatedRadial {..}
            | CustomMaskGeometry::LuminanceRange {..}
            | CustomMaskGeometry::ColorRange {..}
            | CustomMaskGeometry::InvertPrevious=>true,
        }
    }
}
#[derive(Clone,Debug,Deserialize,PartialEq,Serialize)]
#[serde(deny_unknown_fields)]
pub struct CustomMaskSlot {
    pub visible:bool,
    pub invert:bool,
    pub amount:f32,
    pub components:Vec<CustomMaskComponent>,
    /// Tracks whether this mask remains purely semantic/parametric (`true`) or has been
    /// modified by photo-bound hand brushing / pixel-level edits (`false`).
    #[serde(default="default_true")]
    pub semantic_intact:bool,
}
impl Default for CustomMaskSlot {
    fn default()->Self { Self {visible:true,invert:false,amount:1.0,components:Vec::new(),semantic_intact:true} }
}
impl CustomMaskSlot {
    /// Returns `true` when this slot has no components and is not inverted.
    #[inline]
    pub fn is_empty(&self)->bool { self.components.is_empty() && !self.invert }
    /// Returns `true` when this mask can be safely synced to another photo and recomputed.
    #[inline]
    pub fn is_sync_eligible(&self)->bool {
        self.semantic_intact && self.components.iter().all(CustomMaskComponent::is_sync_eligible)
    }
    /// Recomputes and updates `semantic_intact` based on current components.
    #[inline]
    pub fn refresh_semantic_intact(&mut self) {
        self.semantic_intact=self.components.iter().all(CustomMaskComponent::is_sync_eligible);
    }
    /// Extracts a sync-eligible semantic/parametric base slot, stripping any photo-bound
    /// `Brush`/`SmartObject` refinement strokes while preserving the underlying semantic base.
    pub fn extract_syncable_base(&self)->Option<(Self,bool)> {
        if self.is_empty() {
            return None;
        }
        if self.is_sync_eligible() {
            return Some((self.clone(),false));
        }
        let mut kept:Vec<CustomMaskComponent>=self.components.iter()
            .filter(|c|c.is_sync_eligible())
            .cloned()
            .collect();
        if kept.is_empty() {
            return None;
        }
        // Drop leading InvertPrevious or non-Add operations that lost their base component.
        while let Some(first)=kept.first() {
            if matches!(first.geometry,CustomMaskGeometry::InvertPrevious)
                || first.operation!=CustomMaskOperation::Add
            {
                kept.remove(0);
            } else {
                break;
            }
        }
        if kept.is_empty() {
            return None;
        }
        Some((Self {
            visible:self.visible,
            invert:self.invert,
            amount:self.amount,
            components:kept,
            semantic_intact:true,
        },true))
    }
}
mod serde_custom_mask_slots {
    use super::{CustomMaskSlot, CUSTOM_MASK_SLOTS};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(slots: &[CustomMaskSlot; CUSTOM_MASK_SLOTS], s: S) -> Result<S::Ok, S::Error> {
        slots.as_slice().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[CustomMaskSlot; CUSTOM_MASK_SLOTS], D::Error> {
        let mut vec = Vec::<CustomMaskSlot>::deserialize(d)?;
        if vec.len() > CUSTOM_MASK_SLOTS {
            return Err(serde::de::Error::custom(format!(
                "expected at most {CUSTOM_MASK_SLOTS} custom mask slots, got {}",
                vec.len()
            )));
        }
        vec.resize_with(CUSTOM_MASK_SLOTS, CustomMaskSlot::default);
        vec.try_into().map_err(|_| serde::de::Error::custom("custom mask slot count mismatch"))
    }
}
/// Up to 32 slots map to local records 102..133. Ordered composition: Add=max,
/// Subtract=a*(1-b), Intersect=a*b; final visible/amount/invert controls coverage.
#[derive(Clone,Debug,Deserialize,PartialEq,Serialize)]
#[serde(deny_unknown_fields)]
pub struct CustomMaskDocument {
    pub version:u32,
    #[serde(with="serde_custom_mask_slots")]
    pub slots:[CustomMaskSlot;CUSTOM_MASK_SLOTS],
}
impl Default for CustomMaskDocument {
    fn default()->Self { Self {version:1,slots:std::array::from_fn(|_|Default::default())} }
}
fn invalid()->ProtocolError { ProtocolError::InvalidPacket("custom mask exceeds its bounded geometry contract".into()) }
fn range(v:f32,lo:f32,hi:f32)->ProtocolResult<()> { if v.is_finite() && v>=lo && v<=hi {Ok(())} else {Err(invalid())} }
fn point(p:[f32;2])->ProtocolResult<()> {range(p[0],0.0,1.0)?;range(p[1],0.0,1.0)}
impl CustomMaskDocument {
    pub fn requires_semantics(&self)->bool {
        self.slots.iter().any(|slot|slot.components.iter().any(|component|
            matches!(component.geometry,CustomMaskGeometry::Semantic {..})))
    }
    pub fn requires_raster_planes(&self)->bool {
        self.slots.iter().any(|slot|slot.components.iter().any(|component|
            matches!(component.geometry,CustomMaskGeometry::Raster {..})))
    }
    /// Returns `true` when any visible non-empty slot needs AI segmentation/recomputation.
    pub fn requires_recomputable_ai(&self)->bool {
        self.requires_semantics() || self.slots.iter().any(|slot|
            slot.visible && !slot.is_empty() && slot.components.iter().any(|component|
                matches!(component.geometry,CustomMaskGeometry::Raster {semantic_origin:Some(o),..} if o.is_recomputable_on_sync())))
    }
    /// Compact channel count (multiple of 4 in `4..=CUSTOM_MASK_SLOTS`) covering the highest
    /// active slot (and optional diagnostic slot) so 0..4 masks use only 4 channels.
    pub fn active_channel_count(&self, diagnostic_slot: Option<u8>) -> u16 {
        let highest_slot = self.slots.iter().enumerate().rev()
            .find(|(_, slot)| !slot.is_empty())
            .map(|(i, _)| i + 1)
            .unwrap_or(0);
        let needed = highest_slot
            .max(diagnostic_slot.map_or(0, |s| usize::from(s) + 1))
            .max(1);
        let rounded = needed.div_ceil(4) * 4;
        rounded.min(CUSTOM_MASK_SLOTS) as u16
    }
    pub fn validate(&self)->ProtocolResult<()> {
        if self.version!=1 {return Err(invalid());}
        let (mut components,mut points)=(0usize,0usize);
        for slot in &self.slots {
            range(slot.amount,0.0,1.0)?;
            components+=slot.components.len();
            if components>MAX_CUSTOM_MASK_COMPONENTS {return Err(invalid());}
            for component in &slot.components {
                match &component.geometry {
                    CustomMaskGeometry::Brush {points:ps,radius,feather,density}=>{
                        points+=ps.len();
                        if ps.is_empty() || points>MAX_CUSTOM_MASK_POINTS {return Err(invalid());}
                        for p in ps {point(*p)?;}
                        range(*radius,1.0/MAX_SOURCE_DIMENSION as f32,1.0)?;range(*feather,0.0,1.0)?;range(*density,0.0,1.0)?;
                    }
                    CustomMaskGeometry::Linear {start,end,feather,density}=>{
                        point(*start)?;point(*end)?;if start==end {return Err(invalid());}
                        range(*feather,0.0,1.0)?;range(*density,0.0,1.0)?;
                    }
                    CustomMaskGeometry::RotatedRadial {angle,..} if !angle.is_finite()=>return Err(invalid()),
                    CustomMaskGeometry::Radial {center,radii,feather,density}
                    | CustomMaskGeometry::RotatedRadial {center,radii,feather,density,..}=>{
                        point(*center)?;for r in radii {range(*r,1.0/MAX_SOURCE_DIMENSION as f32,1.0)?;}
                        range(*feather,0.0,1.0)?;range(*density,0.0,1.0)?;
                    }
                    CustomMaskGeometry::LuminanceRange {lower,upper,feather,density}=>{
                        range(*lower,0.0,65504.0)?;range(*upper,*lower,65504.0)?;
                        range(*feather,0.0,65504.0)?;range(*density,0.0,1.0)?;
                    }
                    CustomMaskGeometry::ColorRange {rgb,tolerance,feather,density,..}=>{
                        for v in rgb {range(*v,0.0,65504.0)?;}
                        range(*tolerance,0.0,65504.0)?;range(*feather,0.0,65504.0)?;range(*density,0.0,1.0)?;
                    }
                    CustomMaskGeometry::Semantic {mask,semantic}=>{
                        if usize::from(*mask)>=crate::semantics::PERSON_SLOTS + 2 || usize::from(*semantic)>=LOCAL_ADJUSTMENT_SEMANTICS {return Err(invalid());}
                    }
                    CustomMaskGeometry::InvertPrevious=>{},
                    CustomMaskGeometry::Raster {plane_id,feather,density,..}=>{
                        if usize::from(*plane_id)>=MAX_CUSTOM_RASTER_PLANES {return Err(invalid());}
                        range(*feather,0.0,1.0)?;range(*density,0.0,1.0)?;
                    }
                }
            }
        }
        Ok(())
    }
    pub fn validate_source(&self,width:u32,height:u32)->ProtocolResult<()> {
        self.validate()?;RenderExtent::source(width,height).map_err(|_|invalid())?;
        if width<2 || height<2 {return Err(invalid());}
        for slot in &self.slots {for component in &slot.components {
            let sized=match &component.geometry {
                CustomMaskGeometry::Brush {radius,..}=>*radius*width.min(height) as f32>=0.5,
                CustomMaskGeometry::Radial {radii,..} | CustomMaskGeometry::RotatedRadial {radii,..}=>{
                    radii[0]*width as f32>=0.5 && radii[1]*height as f32>=0.5
                }
                CustomMaskGeometry::Linear {start,end,..}=>{
                    let dx=(end[0]-start[0])*width as f32;let dy=(end[1]-start[1])*height as f32;
                    dx*dx+dy*dy>=0.25
                }
                _=>true,
            };
            if !sized {return Err(invalid());}
        }}
        Ok(())
    }
    /// Packs bounded control metadata, without reading/rasterizing any pixels.
    pub fn pack_controls(&self)->ProtocolResult<CustomMaskControls> {
        self.validate()?;
        let mut records=Vec::new();let mut slots=[[0.0;5];CUSTOM_MASK_SLOTS];
        for (i,slot) in self.slots.iter().enumerate() {
            let start=records.len();
            for component in &slot.components {
                let mut r=[0.0;CUSTOM_MASK_CONTROL_FLOATS];
                r[1]=match component.operation {
                    CustomMaskOperation::Add=>CustomMaskOpCode::Add.as_f32(),
                    CustomMaskOperation::Subtract=>CustomMaskOpCode::Subtract.as_f32(),
                    CustomMaskOperation::Intersect=>CustomMaskOpCode::Intersect.as_f32(),
                };
                r[2]=1.0;
                match &component.geometry {
                    CustomMaskGeometry::Brush {points,radius,feather,density}=>{
                        r[0]=CustomMaskKindCode::Brush.as_f32();r[7]=*radius;r[8]=*feather;r[9]=*density;
                        let count=points.len().saturating_sub(1).max(1);
                        for j in 0..count {
                            r[3..5].copy_from_slice(&points[j]);r[5..7].copy_from_slice(&points[(j+1).min(points.len()-1)]);
                            r[2]=if j+1==count {1.0} else {0.0};records.push(r);
                        }
                        continue;
                    }
                    CustomMaskGeometry::Linear {start,end,feather,density}=>{r[0]=CustomMaskKindCode::Linear.as_f32();r[3..5].copy_from_slice(start);r[5..7].copy_from_slice(end);r[8]=*feather;r[9]=*density;}
                    CustomMaskGeometry::Radial {center,radii,feather,density}
                    | CustomMaskGeometry::RotatedRadial {center,radii,feather,density,..}=>{
                        r[0]=CustomMaskKindCode::Radial.as_f32();r[3..5].copy_from_slice(center);r[5..7].copy_from_slice(radii);r[8]=*feather;r[9]=*density;
                        if let CustomMaskGeometry::RotatedRadial {angle,..}=&component.geometry {
                            // Compute the local X axis once per ellipse, not once per pixel.
                            let (sin,cos)=angle.sin_cos();
                            r[0]=CustomMaskKindCode::RotatedRadial.as_f32();r[10]=cos;r[11]=sin;
                        }
                    }
                    CustomMaskGeometry::LuminanceRange {lower,upper,feather,density}=>{r[0]=CustomMaskKindCode::LuminanceRange.as_f32();r[3]=*lower;r[4]=*upper;r[8]=*feather;r[9]=*density;}
                    CustomMaskGeometry::ColorRange {rgb,tolerance,feather,density,..}=>{r[0]=CustomMaskKindCode::ColorRange.as_f32();r[3..6].copy_from_slice(rgb);r[7]=*tolerance;r[8]=*feather;r[9]=*density;}
                    CustomMaskGeometry::Semantic {mask,semantic}=>{r[0]=CustomMaskKindCode::Semantic.as_f32();r[3]=f32::from(*mask);r[4]=f32::from(*semantic);r[9]=1.0;}
                    CustomMaskGeometry::InvertPrevious=>{r[0]=CustomMaskKindCode::InvertPrevious.as_f32();}
                    CustomMaskGeometry::Raster {plane_id,feather,density,..}=>{
                        r[0]=CustomMaskKindCode::Raster.as_f32();r[3]=f32::from(*plane_id);r[8]=*feather;r[9]=*density;
                    }
                }
                records.push(r);
            }
            slots[i]=[start as f32,(records.len()-start) as f32,if slot.visible {1.0} else {0.0},if slot.invert {1.0} else {0.0},slot.amount];
        }
        if records.is_empty() {records.push([0.0;CUSTOM_MASK_CONTROL_FLOATS]);}
        Ok(CustomMaskControls {records,slots})
    }
}
pub struct CustomMaskControls {pub records:Vec<[f32;CUSTOM_MASK_CONTROL_FLOATS]>,pub slots:[[f32;5];CUSTOM_MASK_SLOTS]}
#[derive(Clone,Debug,Deserialize,PartialEq,Serialize)]
#[serde(deny_unknown_fields)]
pub struct CustomMaskRequest {
    pub source_id:u64,pub source_revision:u64,pub mask_revision:u64,
    pub source_width:u32,pub source_height:u32,pub diagnostic_slot:Option<u8>,pub document:CustomMaskDocument,
    #[serde(default)]
    pub diagnostic_transform:Option<crate::AiTransform>,
}
impl CustomMaskRequest {
    pub fn validate(&self)->ProtocolResult<()> {
        if self.source_id==0 || self.source_revision==0 || self.mask_revision==0 || self.diagnostic_slot.is_some_and(|s|usize::from(s)>=CUSTOM_MASK_SLOTS) {return Err(invalid());}
        if let Some(transform)=&self.diagnostic_transform {
            transform.validate()?;
            if self.diagnostic_slot.is_none() || transform.output_width>CUSTOM_MASK_PROXY_EDGE || transform.output_height>CUSTOM_MASK_PROXY_EDGE {return Err(invalid());}
        }
        self.document.validate_source(self.source_width,self.source_height)
    }
    pub fn proxy_extent(&self)->RenderExtent {
        custom_mask_proxy_extent(self.source_width, self.source_height)
    }
    pub fn bank_descriptor(&self)->ProtocolResult<MappingDescriptor> {
        self.validate()?;let e=self.proxy_extent();
        let channels=self.document.active_channel_count(self.diagnostic_slot);
        MappingDescriptor::tight(MappingRole::Sidecar,ElementType::U8,e.width,e.height,channels,self.source_id,self.mask_revision)
    }
    pub fn overlay_descriptor(&self)->ProtocolResult<Option<MappingDescriptor>> {
        self.validate()?;let e=self.proxy_extent();
        let (width,height)=self.diagnostic_transform.as_ref().map_or((e.width,e.height),|t|(t.output_width,t.output_height));
        self.diagnostic_slot.map(|_|MappingDescriptor::tight(MappingRole::Frame,ElementType::U8,width,height,4,self.source_id,self.mask_revision)).transpose()
    }
    pub fn validate_outputs(&self,bank:MappingDescriptor,overlay:Option<MappingDescriptor>)->ProtocolResult<()> {
        if bank!=self.bank_descriptor()? || overlay!=self.overlay_descriptor()? {return Err(invalid());}Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn semantic_geometry_is_validated_and_packed_as_metadata() {
        let mut document=CustomMaskDocument::default();
        document.slots[0].components.push(CustomMaskComponent {operation:CustomMaskOperation::Add,
            geometry:CustomMaskGeometry::Semantic {mask:2,semantic:3}});
        assert!(document.requires_semantics());
        let controls=document.pack_controls().unwrap();
        assert_eq!([controls.records[0][0],controls.records[0][3],controls.records[0][4]],[5.0,2.0,3.0]);
        document.slots[0].components[0].geometry=CustomMaskGeometry::Semantic {mask:52,semantic:3};
        assert!(document.validate().is_err());
        document.slots[0].components[0].geometry=CustomMaskGeometry::Semantic {mask:1,semantic:17};
        assert!(document.validate().is_err());
    }
    fn request()->CustomMaskRequest {
        let mut document=CustomMaskDocument::default();
        document.slots[0].components.push(CustomMaskComponent {operation:CustomMaskOperation::Add,
            geometry:CustomMaskGeometry::Brush {points:vec![[0.2,0.3],[0.4,0.3],[0.5,0.4]],radius:0.03,feather:0.5,density:0.8}});
        CustomMaskRequest {source_id:1,source_revision:2,mask_revision:3,source_width:4000,source_height:2000,
            diagnostic_slot:Some(0),document,diagnostic_transform:None}
    }
    #[test]
    fn custom_mask_wire_is_bounded_sealed_and_source_relative() {
        let request=request();request.validate().unwrap();
        let extent=request.proxy_extent();assert_eq!((extent.width,extent.height),(1024,512));
        let controls=request.document.pack_controls().unwrap();
        assert_eq!(controls.records.len(),2);
        assert_eq!(controls.records[0][2],0.0);assert_eq!(controls.records[1][2],1.0);
        assert_eq!(controls.slots[0][0],0.0);assert_eq!(controls.slots[0][1],2.0);
        let input=crate::Message::RasterizeCustomMask {request:request.clone()};
        assert_eq!(input.expected_fds(),0);input.validate().unwrap();
        let output=crate::Message::CustomMaskReady {request:request.clone(),bank:request.bank_descriptor().unwrap(),overlay:request.overlay_descriptor().unwrap()};
        assert_eq!(output.expected_fds(),2);output.validate().unwrap();
        assert_eq!(serde_json::from_slice::<crate::Message>(&serde_json::to_vec(&output).unwrap()).unwrap(),output);
        let mut bad=request.bank_descriptor().unwrap();bad.source_id=9;
        assert!(request.validate_outputs(bad,request.overlay_descriptor().unwrap()).is_err());
    }
    #[test]
    fn invalid_geometry_and_unbounded_work_are_rejected() {
        let mut r=request();r.source_revision=0;assert!(r.validate().is_err());
        r=request();r.diagnostic_slot=Some(CUSTOM_MASK_SLOTS as u8);assert!(r.validate().is_err());
        r=request();r.document.slots[0].amount=f32::NAN;assert!(r.validate().is_err());
        r=request();r.document.slots[0].components[0].geometry=CustomMaskGeometry::Linear {
            start:[0.5,0.5],end:[0.5,0.5],feather:0.5,density:1.0};assert!(r.validate().is_err());
        r=request();r.document.slots[0].components[0].geometry=CustomMaskGeometry::Brush {
            points:vec![[0.5,0.5];MAX_CUSTOM_MASK_POINTS+1],radius:0.1,feather:0.5,density:1.0};assert!(r.validate().is_err());
        r=request();r.document.slots[0].components=vec![r.document.slots[0].components[0].clone();MAX_CUSTOM_MASK_COMPONENTS+1];assert!(r.validate().is_err());
        r=request();r.document.slots[0].components[0].geometry=CustomMaskGeometry::LuminanceRange {
            lower:1.0,upper:0.0,feather:0.1,density:1.0};assert!(r.validate().is_err());
        r=request();r.document.slots[0].components[0].geometry=CustomMaskGeometry::Radial {
            center:[0.5,0.5],radii:[1.0/16384.0;2],feather:0.5,density:1.0};
        assert!(r.document.validate_source(32,32).is_err());
    }
}
