use serde::{de::Error as _, Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

/// Opaque persistent entity identity. JSON uses exactly one canonical lowercase UUID string.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InstanceId([u8; 16]);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstanceIdError {
    Nil,
    Invalid,
    NonCanonical,
}

impl InstanceId {
    pub fn new_v4() -> Self {
        Self(*uuid::Uuid::new_v4().as_bytes())
    }

    pub fn from_bytes(bytes: [u8; 16]) -> Result<Self, InstanceIdError> {
        if bytes == [0; 16] {
            Err(InstanceIdError::Nil)
        } else {
            Ok(Self(bytes))
        }
    }

    pub fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    pub fn parse(value: &str) -> Result<Self, InstanceIdError> {
        let uuid = uuid::Uuid::parse_str(value).map_err(|_| InstanceIdError::Invalid)?;
        if uuid.is_nil() {
            return Err(InstanceIdError::Nil);
        }
        let mut buffer = uuid::Uuid::encode_buffer();
        let canonical: &str = uuid.hyphenated().encode_lower(&mut buffer);
        if canonical != value {
            return Err(InstanceIdError::NonCanonical);
        }
        Ok(Self(*uuid.as_bytes()))
    }
}

impl fmt::Debug for InstanceId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, formatter)
    }
}

impl fmt::Display for InstanceId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        uuid::Uuid::from_bytes(self.0).hyphenated().fmt(formatter)
    }
}

impl fmt::Display for InstanceIdError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nil => formatter.write_str("instance id must not be nil"),
            Self::Invalid => formatter.write_str("instance id must be a UUID"),
            Self::NonCanonical => {
                formatter.write_str("instance id must be canonical lowercase UUID")
            }
        }
    }
}

impl std::error::Error for InstanceIdError {}

impl Serialize for InstanceId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut buffer = uuid::Uuid::encode_buffer();
        let uuid = uuid::Uuid::from_bytes(self.0);
        serializer.serialize_str(uuid.hyphenated().encode_lower(&mut buffer))
    }
}

impl<'de> Deserialize<'de> for InstanceId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::parse(&value).map_err(D::Error::custom)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum InstanceRetirementReason {
    NotDetected,
    UserDeleted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "camelCase")]
pub enum InstanceState {
    Active,
    Retired { reason: InstanceRetirementReason },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InstanceNode {
    pub id: InstanceId,
    pub state: InstanceState,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_uuid_roundtrip_is_a_string() {
        let id = InstanceId::from_bytes([1; 16]).unwrap();
        let json = serde_json::to_string(&id).unwrap();
        assert_eq!(json, format!("\"{id}\""));
        assert_eq!(serde_json::from_str::<InstanceId>(&json).unwrap(), id);
        assert_eq!(id.to_string(), "01010101-0101-0101-0101-010101010101");
    }

    #[test]
    fn invalid_noncanonical_and_nil_ids_are_rejected() {
        for json in [
            "\"not-a-uuid\"",
            "\"01010101010101010101010101010101\"",
            "\"01010101-0101-0101-0101-01010101010A\"",
            "\"00000000-0000-0000-0000-000000000000\"",
            "1",
        ] {
            assert!(serde_json::from_str::<InstanceId>(json).is_err(), "{json}");
        }
        assert_eq!(InstanceId::from_bytes([0; 16]), Err(InstanceIdError::Nil));
    }
}
