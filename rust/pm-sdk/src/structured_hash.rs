//! Hash serde's typed values directly; no JSON strings, float formatting or struct-padding reads.
use serde::{
    ser::{self, Serializer},
    Serialize,
};
use std::{collections::hash_map::DefaultHasher, hash::Hasher};

type Result<T> = std::result::Result<T, serde_json::Error>;
struct State(DefaultHasher);
impl State {
    fn word(&mut self, tag: u8, value: u64) {
        self.0.write_u8(tag);
        self.0.write_u64(value);
    }
    fn text(&mut self, tag: u8, value: &[u8]) {
        self.word(tag, value.len() as u64);
        self.0.write(value);
    }
}
/// Maps must have a stable order when their iteration order should not affect cache identity.
pub(crate) fn structured_hash(value: &impl Serialize) -> Result<u64> {
    let mut state = State(DefaultHasher::new());
    value.serialize(&mut state)?;
    Ok(state.0.finish())
}
/// Zero-allocation 256-bit in-memory cache key derived from 4 domain-separated typed hashes.
pub(crate) fn fast_digest_32(domain: &str, version: u32, value: &impl Serialize) -> Result<[u8; 32]> {
    let mut out = [0u8; 32];
    for lane in 0u64..4 {
        let mut state = State(DefaultHasher::new());
        state.text(250, domain.as_bytes());
        state.word(251, u64::from(version));
        state.word(252, lane);
        value.serialize(&mut state)?;
        let h = state.0.finish();
        out[(lane as usize) * 8..(lane as usize + 1) * 8].copy_from_slice(&h.to_le_bytes());
    }
    Ok(out)
}
pub(crate) fn fast_artifact_key(
    domain: &str,
    version: u32,
    value: &impl Serialize,
) -> Result<crate::execution::ArtifactKey> {
    Ok(crate::execution::ArtifactKey(fast_digest_32(
        domain, version, value,
    )?))
}
/// Recipe identity canonicalizes local-curve map order before hashing typed values.
pub(crate) fn recipe_hash(recipe: &crate::Recipe) -> Result<u64> {
    let crate::Recipe {
        version,
        params,
        makeup_face_overrides,
        curves,
        local_curves,
        local_pro_grading,
        dcp_profile_path,
        global_lut_path,
        color_match_ref_path,
        lens_profile_override,
    } = recipe;
    let local: std::collections::BTreeMap<_, _> = local_curves.iter().collect();
    structured_hash(&(
        version,
        params,
        makeup_face_overrides,
        curves,
        local,
        local_pro_grading,
        dcp_profile_path,
        global_lut_path,
        color_match_ref_path,
        lens_profile_override,
    ))
}

macro_rules! number {
    ($name:ident,$ty:ty,$tag:expr) => {
        fn $name(self, v: $ty) -> Result<()> {
            self.word($tag, v as u64);
            Ok(())
        }
    };
}
impl<'a> Serializer for &'a mut State {
    type Ok = ();
    type Error = serde_json::Error;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;
    number!(serialize_bool, bool, 1);
    number!(serialize_i8, i8, 2);
    number!(serialize_i16, i16, 3);
    number!(serialize_i32, i32, 4);
    number!(serialize_i64, i64, 5);
    number!(serialize_u8, u8, 6);
    number!(serialize_u16, u16, 7);
    number!(serialize_u32, u32, 8);
    number!(serialize_u64, u64, 9);
    fn serialize_i128(self, v: i128) -> Result<()> {
        self.text(10, &v.to_le_bytes());
        Ok(())
    }
    fn serialize_u128(self, v: u128) -> Result<()> {
        self.text(11, &v.to_le_bytes());
        Ok(())
    }
    fn serialize_f32(self, v: f32) -> Result<()> {
        self.word(12, u64::from(v.to_bits()));
        Ok(())
    }
    fn serialize_f64(self, v: f64) -> Result<()> {
        self.word(13, v.to_bits());
        Ok(())
    }
    fn serialize_char(self, v: char) -> Result<()> {
        self.word(14, v as u64);
        Ok(())
    }
    fn serialize_str(self, v: &str) -> Result<()> {
        self.text(15, v.as_bytes());
        Ok(())
    }
    fn serialize_bytes(self, v: &[u8]) -> Result<()> {
        self.text(16, v);
        Ok(())
    }
    fn serialize_none(self) -> Result<()> {
        self.word(17, 0);
        Ok(())
    }
    fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<()> {
        self.word(18, 0);
        v.serialize(self)
    }
    fn serialize_unit(self) -> Result<()> {
        self.word(19, 0);
        Ok(())
    }
    fn serialize_unit_struct(self, name: &'static str) -> Result<()> {
        self.text(20, name.as_bytes());
        Ok(())
    }
    fn serialize_unit_variant(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
    ) -> Result<()> {
        self.text(21, name.as_bytes());
        self.word(22, index.into());
        self.text(23, variant.as_bytes());
        Ok(())
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        name: &'static str,
        v: &T,
    ) -> Result<()> {
        self.text(24, name.as_bytes());
        v.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        v: &T,
    ) -> Result<()> {
        self.serialize_unit_variant(name, index, variant)?;
        v.serialize(self)
    }
    fn serialize_seq(self, len: Option<usize>) -> Result<Self> {
        self.word(25, len.map_or(u64::MAX, |n| n as u64));
        Ok(self)
    }
    fn serialize_tuple(self, len: usize) -> Result<Self> {
        self.word(26, len as u64);
        Ok(self)
    }
    fn serialize_tuple_struct(self, name: &'static str, len: usize) -> Result<Self> {
        self.text(27, name.as_bytes());
        self.word(28, len as u64);
        Ok(self)
    }
    fn serialize_tuple_variant(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self> {
        self.serialize_unit_variant(name, index, variant)?;
        self.word(29, len as u64);
        Ok(self)
    }
    fn serialize_map(self, len: Option<usize>) -> Result<Self> {
        self.word(30, len.map_or(u64::MAX, |n| n as u64));
        Ok(self)
    }
    fn serialize_struct(self, name: &'static str, len: usize) -> Result<Self> {
        self.text(31, name.as_bytes());
        self.word(32, len as u64);
        Ok(self)
    }
    fn serialize_struct_variant(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self> {
        self.serialize_unit_variant(name, index, variant)?;
        self.word(33, len as u64);
        Ok(self)
    }
    fn is_human_readable(&self) -> bool {
        false
    }
}
macro_rules! sequence {
    ($trait:ident,$method:ident) => {
        impl ser::$trait for &mut State {
            type Ok = ();
            type Error = serde_json::Error;
            fn $method<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<()> {
                v.serialize(&mut **self)
            }
            fn end(self) -> Result<()> {
                self.word(255, 0);
                Ok(())
            }
        }
    };
}
sequence!(SerializeSeq, serialize_element);
sequence!(SerializeTuple, serialize_element);
sequence!(SerializeTupleStruct, serialize_field);
sequence!(SerializeTupleVariant, serialize_field);
impl ser::SerializeMap for &mut State {
    type Ok = ();
    type Error = serde_json::Error;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<()> {
        v.serialize(&mut **self)
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<()> {
        v.serialize(&mut **self)
    }
    fn end(self) -> Result<()> {
        self.word(254, 0);
        Ok(())
    }
}
macro_rules! record {
    ($trait:ident) => {
        impl ser::$trait for &mut State {
            type Ok = ();
            type Error = serde_json::Error;
            fn serialize_field<T: ?Sized + Serialize>(
                &mut self,
                key: &'static str,
                v: &T,
            ) -> Result<()> {
                self.text(34, key.as_bytes());
                v.serialize(&mut **self)
            }
            fn end(self) -> Result<()> {
                self.word(253, 0);
                Ok(())
            }
        }
    };
}
record!(SerializeStruct);
record!(SerializeStructVariant);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recipe_identity_is_independent_of_local_curve_map_order() {
        let mut first=crate::Recipe::default();first.local_curves.insert(2,first.curves.clone());first.local_curves.insert(1,first.curves.clone());
        let mut second=crate::Recipe::default();second.local_curves.insert(1,second.curves.clone());second.local_curves.insert(2,second.curves.clone());
        assert_eq!(recipe_hash(&first).unwrap(),recipe_hash(&second).unwrap());
        second.params.exposure=0.5;assert_ne!(recipe_hash(&first).unwrap(),recipe_hash(&second).unwrap());
    }

    #[test]
    fn typed_boundaries_and_float_bits_do_not_alias() {
        assert_ne!(
            structured_hash(&["ab", "c"]).unwrap(),
            structured_hash(&["a", "bc"]).unwrap()
        );
        assert_ne!(
            structured_hash(&0f32).unwrap(),
            structured_hash(&(-0f32)).unwrap()
        );
        assert_ne!(
            structured_hash(&None::<u32>).unwrap(),
            structured_hash(&Some(0u32)).unwrap()
        );
        let params = crate::AdjustParams::default();
        assert_eq!(
            structured_hash(&params).unwrap(),
            structured_hash(&params).unwrap()
        );
        let mut changed = params;
        changed.skin_temperature = 12.;
        assert_ne!(
            structured_hash(&params).unwrap(),
            structured_hash(&changed).unwrap()
        );
    }
}
