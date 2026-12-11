use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::{self, Write};

pub const FEATURE_APP_EVENTS: &str = "app.events";
pub const MAX_APP_EVENT_BYTES: usize = 16 * 1024;
pub const MAX_APP_EVENT_TOPIC_BYTES: usize = 64;

/// Explicit application publication. Private context is never automatically exposed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AppEvent {
    pub topic: String,
    pub data: Value,
    pub context_version: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<u64>,
}

/// Checks the serialized payload size without allocating a copy of an oversized value.
pub fn valid_app_event(topic: &str, data: &Value) -> bool {
    let bytes = topic.as_bytes();
    if bytes.is_empty()
        || bytes.len() > MAX_APP_EVENT_TOPIC_BYTES
        || !bytes[0].is_ascii_alphabetic()
        || !bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || b"._/-".contains(b))
    {
        return false;
    }
    struct Bound(usize);
    impl Write for Bound {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if buf.len() > MAX_APP_EVENT_BYTES.saturating_sub(self.0) {
                return Err(io::Error::other("app event payload limit"));
            }
            self.0 += buf.len();
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    serde_json::to_writer(Bound(0), data).is_ok()
}
