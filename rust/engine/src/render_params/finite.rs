//! Check the scalar control surface without building a JSON tree. Walking
//! Serialize keeps optional fields, sparse per-face edits and new fields in
//! scope automatically. Crop owns its separate, source-dependent validation.

use serde::ser::{self, Error, Serialize, Serializer};

type Result<T> = std::result::Result<T, serde_json::Error>;

pub(super) fn check(params: &crate::AdjustParams) -> Result<()> {
    params.serialize(Finite)
}

struct Finite;
struct Fields {
    recipe: bool,
}

#[cold]
fn unexpected<T>() -> Result<T> {
    Err(serde_json::Error::custom(
        "render parameters contain a non-finite or unexpected value",
    ))
}

macro_rules! finite_by_type {
    ($($method:ident: $ty:ty),* $(,)?) => {$(
        fn $method(self, _: $ty) -> Result<()> { Ok(()) }
    )*};
}

impl Serializer for Finite {
    type Ok = ();
    type Error = serde_json::Error;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Fields;
    type SerializeStructVariant = Self;

    finite_by_type! {
        serialize_bool: bool, serialize_bytes: &[u8],
        serialize_u8: u8, serialize_u16: u16, serialize_u32: u32, serialize_u64: u64,
        serialize_i8: i8, serialize_i16: i16, serialize_i32: i32, serialize_i64: i64,
    }

    fn serialize_f32(self, value: f32) -> Result<()> {
        if value.is_finite() {
            Ok(())
        } else {
            unexpected()
        }
    }
    fn serialize_f64(self, value: f64) -> Result<()> {
        if value.is_finite() {
            Ok(())
        } else {
            unexpected()
        }
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<()> {
        value.serialize(self)
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        value: &T,
    ) -> Result<()> {
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        value: &T,
    ) -> Result<()> {
        value.serialize(self)
    }
    fn serialize_struct(self, name: &'static str, _: usize) -> Result<Fields> {
        Ok(Fields {
            recipe: name == "AdjustParams",
        })
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Self> {
        Ok(self)
    }
    fn serialize_tuple(self, _: usize) -> Result<Self> {
        Ok(self)
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self> {
        Ok(self)
    }
    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<Self> {
        Ok(self)
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self> {
        Ok(self)
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self> {
        Ok(self)
    }

    // Omitted optional fields never reach this point. Explicit null and
    // string values continue to be rejected by the numeric contract.
    fn serialize_none(self) -> Result<()> {
        unexpected()
    }
    fn serialize_unit(self) -> Result<()> {
        unexpected()
    }
    fn serialize_char(self, _: char) -> Result<()> {
        unexpected()
    }
    fn serialize_str(self, _: &str) -> Result<()> {
        unexpected()
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<()> {
        unexpected()
    }
    fn serialize_unit_variant(self, _: &'static str, _: u32, _: &'static str) -> Result<()> {
        unexpected()
    }
}

impl ser::SerializeStruct for Fields {
    type Ok = ();
    type Error = serde_json::Error;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<()> {
        if self.recipe && key == "crop" {
            return Ok(());
        }
        value.serialize(Finite)
    }
    fn end(self) -> Result<()> {
        Ok(())
    }
}

macro_rules! visit_elements {
    ($container:ident, $method:ident) => {
        impl ser::$container for Finite {
            type Ok = ();
            type Error = serde_json::Error;
            fn $method<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<()> {
                value.serialize(Finite)
            }
            fn end(self) -> Result<()> {
                Ok(())
            }
        }
    };
}
visit_elements!(SerializeSeq, serialize_element);
visit_elements!(SerializeTuple, serialize_element);
visit_elements!(SerializeTupleStruct, serialize_field);
visit_elements!(SerializeTupleVariant, serialize_field);

impl ser::SerializeMap for Finite {
    type Ok = ();
    type Error = serde_json::Error;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<()> {
        Ok(())
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<()> {
        value.serialize(Finite)
    }
    fn end(self) -> Result<()> {
        Ok(())
    }
}

impl ser::SerializeStructVariant for Finite {
    type Ok = ();
    type Error = serde_json::Error;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, _: &'static str, value: &T) -> Result<()> {
        value.serialize(Finite)
    }
    fn end(self) -> Result<()> {
        Ok(())
    }
}
