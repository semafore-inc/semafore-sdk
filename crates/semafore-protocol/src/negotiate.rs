//! `runtime.hello` → `runtime.welcome` negotiation (Plan 29 D2).

use crate::{ErrorCode, RetryScope, RuntimeError, RuntimeHello};

/// What a runtime can speak.
#[derive(Clone, Debug, Default)]
pub struct Supported {
    /// Protocol versions, for example `["1.0"]`.
    pub versions: Vec<String>,
    /// Features the runtime implements.
    pub features: Vec<String>,
}

/// Chosen version and negotiated feature list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Negotiated {
    pub version: String,
    pub features: Vec<String>,
}

/// Picks the highest common version and the negotiated features.
///
/// Unsupported required features and incompatible versions fail before any user input.
/// The result's features are every required feature plus the supported optional ones,
/// sorted and deduplicated.
pub fn negotiate(hello: &RuntimeHello, supported: &Supported) -> Result<Negotiated, RuntimeError> {
    let version = hello
        .versions
        .iter()
        .filter(|v| supported.versions.contains(v))
        .max_by_key(|v| parse_version(v))
        .cloned()
        .ok_or_else(|| RuntimeError {
            code: ErrorCode::UnsupportedVersion,
            message: format!(
                "no common protocol version: client offers {:?}, runtime supports {:?}",
                hello.versions, supported.versions
            ),
            retry: RetryScope::None,
        })?;

    let missing: Vec<&String> = hello
        .required
        .iter()
        .filter(|f| !supported.features.contains(f))
        .collect();
    if !missing.is_empty() {
        return Err(RuntimeError {
            code: ErrorCode::UnsupportedRequiredFeature,
            message: format!("unsupported required features: {missing:?}"),
            retry: RetryScope::None,
        });
    }

    let mut features: Vec<String> = hello
        .required
        .iter()
        .chain(
            hello
                .optional
                .iter()
                .filter(|f| supported.features.contains(f)),
        )
        .cloned()
        .collect();
    features.sort();
    features.dedup();
    Ok(Negotiated { version, features })
}

fn parse_version(v: &str) -> (u64, u64) {
    let mut parts = v.split('.').map(|p| p.parse::<u64>().unwrap_or(0));
    (parts.next().unwrap_or(0), parts.next().unwrap_or(0))
}
