//! A live session, as seen by agent code.

use crate::{parse_json, runtime_err, value_err};
use napi::bindgen_prelude::Buffer;
use napi_derive::napi;
use semafore_core::reducer::TaskSpec;
use semafore_server::SessionHandle;
use serde_json::Value;

#[napi]
pub struct Session {
    inner: SessionHandle,
}

/// A camera still kept as `obs.<track_id>`.
#[napi(object)]
pub struct Image {
    pub seq: i64,
    pub captured_at_ms: i64,
    pub codec: String,
    pub data: Buffer,
}

impl Session {
    pub fn new(inner: SessionHandle) -> Self {
        Self { inner }
    }
}

#[napi]
impl Session {
    #[napi(getter)]
    pub fn session_id(&self) -> String {
        self.inner.session_id().to_owned()
    }

    #[napi(getter)]
    pub fn request_context(&self) -> String {
        serde_json::to_string(&self.inner.request_context()).unwrap_or_else(|_| "null".into())
    }

    /// Explicit, negotiated, bounded application publication through the reducer.
    #[napi]
    pub fn publish(
        &self,
        topic: String,
        data_json: String,
        task_id: Option<String>,
    ) -> napi::Result<()> {
        if data_json.len() > semafore_core::protocol::MAX_APP_EVENT_BYTES {
            return Err(value_err("application event exceeds 16 KiB"));
        }
        let id = match task_id {
            Some(id) => Some(
                semafore_core::task::parse_task_id(&id)
                    .ok_or_else(|| value_err("invalid native task ID"))?,
            ),
            None => None,
        };
        self.inner
            .publish(topic, parse_json(&data_json)?, id)
            .map_err(runtime_err)
    }

    /// Requests a task. Never blocks; throws if the session ended or its inbox is full.
    #[napi]
    pub fn spawn(
        &self,
        name: String,
        reads: Vec<String>,
        lane: String,
        survives: String,
        deadline_ms: Option<u32>,
        args_json: Option<String>,
    ) -> napi::Result<()> {
        let spec = TaskSpec {
            name,
            reads,
            lane: serde_json::from_value(Value::String(lane)).map_err(value_err)?,
            deadline_ms: deadline_ms.map(u64::from),
            survives: serde_json::from_value(Value::String(survives)).map_err(value_err)?,
            args: match args_json {
                Some(s) => parse_json(&s)?,
                None => Value::Null,
            },
        };
        self.inner.spawn(spec).map_err(runtime_err)
    }

    /// Unconditional context write.
    #[napi]
    pub fn commit(&self, key: String, value_json: String) -> napi::Result<()> {
        self.inner
            .commit(key, parse_json(&value_json)?)
            .map_err(runtime_err)
    }

    #[napi]
    pub fn get(&self, key: String) -> Option<String> {
        self.inner.get(&key).map(|v| v.to_string())
    }

    #[napi]
    pub fn snapshot(&self) -> String {
        serde_json::to_string(&self.inner.snapshot()).unwrap_or_else(|_| "{}".into())
    }

    /// The newest camera still of `track_id`, while kept.
    #[napi]
    pub fn image(&self, track_id: String) -> Option<Image> {
        let image = self.inner.image(&track_id)?;
        Some(Image {
            seq: i64::try_from(image.seq).unwrap_or(i64::MAX),
            captured_at_ms: i64::try_from(image.captured_at_ms).unwrap_or(i64::MAX),
            codec: image.codec.as_str().to_owned(),
            data: image.data.to_vec().into(),
        })
    }
}
