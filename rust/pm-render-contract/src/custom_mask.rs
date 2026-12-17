use crate::protocol::{CUSTOM_MASK_SLOTS, LOCAL_ADJUSTMENT_MASKS, LOCAL_ADJUSTMENT_SEMANTICS};
use crate::semantics::{CustomMaskKindCode, CustomMaskOpCode};
use crate::{ElementType,MappingDescriptor,MappingRole,ProtocolError,ProtocolResult,RenderExtent,MAX_SOURCE_DIMENSION};
use serde::{Deserialize,Serialize};
pub const MAX_CUSTOM_MASK_COMPONENTS:usize=512;
pub const MAX_CUSTOM_MASK_POINTS:usize=4096;
pub const CUSTOM_MASK_PROXY_EDGE:u32=1024;
pub const CUSTOM_MASK_CONTROL_FLOATS:usize=16;
pub const MAX_CUSTOM_MASK_PRIMITIVES:usize=MAX_CUSTOM_MASK_COMPONENTS+MAX_CUSTOM_MASK_POINTS;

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
}
#[derive(Clone,Copy,Debug,Deserialize,PartialEq,Serialize)]
#[serde(rename_all="kebab-case")]
pub enum CustomMaskColorSpace { LinearSrgb }
#[derive(Clone,Debug,Deserialize,PartialEq,Serialize)]
#[serde(deny_unknown_fields)]
pub struct CustomMaskComponent { pub operation:CustomMaskOperation,pub geometry:CustomMaskGeometry }
#[derive(Clone,Debug,Deserialize,PartialEq,Serialize)]
#[serde(deny_unknown_fields)]
pub struct CustomMaskSlot { pub visible:bool,pub invert:bool,pub amount:f32,pub components:Vec<CustomMaskComponent> }
impl Default for CustomMaskSlot {
    fn default()->Self { Self {visible:true,invert:false,amount:1.0,components:Vec::new()} }
}
/// Eight slots map to local records 102..109. Ordered composition: Add=max,
/// Subtract=a*(1-b), Intersect=a*b; final visible/amount/invert controls coverage.
#[derive(Clone,Debug,Deserialize,PartialEq,Serialize)]
#[serde(deny_unknown_fields)]
pub struct CustomMaskDocument { pub version:u32,pub slots:[CustomMaskSlot;CUSTOM_MASK_SLOTS] }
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
                        if usize::from(*mask)>=LOCAL_ADJUSTMENT_MASKS || usize::from(*semantic)>=LOCAL_ADJUSTMENT_SEMANTICS {return Err(invalid());}
                    }
                    CustomMaskGeometry::InvertPrevious=>{},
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
        let long=self.source_width.max(self.source_height).max(1);
        let scale=|v:u32| ((u64::from(v)*u64::from(CUSTOM_MASK_PROXY_EDGE)+u64::from(long)/2)/u64::from(long)).max(1) as u32;
        if long<=CUSTOM_MASK_PROXY_EDGE {RenderExtent::unchecked(self.source_width,self.source_height)} else {RenderExtent::unchecked(scale(self.source_width),scale(self.source_height))}
    }
    pub fn bank_descriptor(&self)->ProtocolResult<MappingDescriptor> {
        self.validate()?;let e=self.proxy_extent();MappingDescriptor::tight(MappingRole::Sidecar,ElementType::U8,e.width,e.height,CUSTOM_MASK_SLOTS as u16,self.source_id,self.mask_revision)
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
        document.slots[0].components[0].geometry=CustomMaskGeometry::Semantic {mask:6,semantic:3};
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
        r=request();r.diagnostic_slot=Some(8);assert!(r.validate().is_err());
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
