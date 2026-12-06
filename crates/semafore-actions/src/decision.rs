//! One-use decisions signed by the customer backend (Ed25519).
//!
//! The backend decides whether a proposed action may run and signs that decision with a
//! private key it keeps. The client relays the token over the session; the runtime holds only
//! the public keys, so it can check a decision but never make one. A token is
//!
//! ```text
//! sfd1.<key_id>.<base64url(payload JSON)>.<base64url(signature)>
//! ```
//!
//! where the signature covers `semafore-decision-v1\n` followed by the payload bytes. The
//! payload binds the decision to one proposal, its exact argument digest, the principal, the
//! tenant, app and revision, the policy version and an expiry. [`crate::store`] checks that
//! binding against the stored proposal and consumes the decision ID exactly once.

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use ed25519_dalek::{Signature, VerifyingKey};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const PREFIX: &str = "sfd1";
const DOMAIN: &[u8] = b"semafore-decision-v1\n";
/// Largest token accepted, so a client cannot make the runtime parse megabytes.
pub const MAX_TOKEN_BYTES: usize = 4096;

/// Approve or reject.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Approve,
    Reject,
}

/// What the backend decided, as signed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Decision {
    pub decision_id: String,
    pub proposal_id: String,
    /// The proposal's `sha256:<hex>` argument digest.
    pub digest: String,
    /// Who decided (the backend's authenticated user or service).
    pub principal: String,
    pub tenant: String,
    pub app: String,
    pub revision: String,
    pub policy_version: String,
    pub verdict: Verdict,
    pub expires_at_ms: u64,
}

/// Why a token was refused. Messages never include the token or key material.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum DecisionError {
    #[error("decision token is malformed")]
    Malformed,
    #[error("decision token is too large")]
    TooLarge,
    #[error("decision is signed by an unknown key")]
    UnknownKey,
    #[error("decision signature does not verify")]
    BadSignature,
    #[error("decision has expired")]
    Expired,
}

impl DecisionError {
    /// Stable code for `runtime.error` and `action.status`.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Malformed | Self::TooLarge => "decision_malformed",
            Self::UnknownKey => "decision_unknown_key",
            Self::BadSignature => "decision_bad_signature",
            Self::Expired => "decision_expired",
        }
    }
}

/// The backend's public keys, by key ID (so keys can be rotated).
#[derive(Clone, Debug, Default)]
pub struct DecisionVerifier {
    keys: BTreeMap<String, VerifyingKey>,
}

impl DecisionVerifier {
    /// No keys: every decision is refused.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a 32-byte Ed25519 public key under `key_id`.
    pub fn with_key(mut self, key_id: &str, public_key: &[u8]) -> Result<Self, String> {
        if !valid_key_id(key_id) {
            return Err("key IDs are 1-64 letters, digits, '-' or '_'".into());
        }
        let bytes: [u8; 32] = public_key
            .try_into()
            .map_err(|_| "an Ed25519 public key is 32 bytes".to_owned())?;
        let key = VerifyingKey::from_bytes(&bytes).map_err(|_| "not an Ed25519 public key")?;
        self.keys.insert(key_id.to_owned(), key);
        Ok(self)
    }

    /// Parses `kid=<base64url key>[,kid=<key>...]`, the form of `$SEMAFORE_DECISION_KEYS`.
    pub fn from_config(config: &str) -> Result<Self, String> {
        config
            .split(',')
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .try_fold(Self::new(), |v, pair| {
                let (kid, key) = pair
                    .split_once('=')
                    .ok_or_else(|| "decision keys are kid=<base64url key>".to_owned())?;
                let key = URL_SAFE_NO_PAD
                    .decode(key.trim())
                    .map_err(|_| format!("decision key {kid} is not base64url"))?;
                v.with_key(kid.trim(), &key)
            })
    }

    /// Whether any key is configured.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Checks the signature and expiry and returns the decision. Binding to a proposal is
    /// checked by the store, against the stored record.
    pub fn verify(&self, token: &str, now_ms: u64) -> Result<Decision, DecisionError> {
        if token.len() > MAX_TOKEN_BYTES {
            return Err(DecisionError::TooLarge);
        }
        let mut parts = token.split('.');
        let (Some(PREFIX), Some(kid), Some(payload), Some(sig), None) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            return Err(DecisionError::Malformed);
        };
        let key = self.keys.get(kid).ok_or(DecisionError::UnknownKey)?;
        let payload = URL_SAFE_NO_PAD
            .decode(payload)
            .map_err(|_| DecisionError::Malformed)?;
        let sig: [u8; 64] = URL_SAFE_NO_PAD
            .decode(sig)
            .map_err(|_| DecisionError::Malformed)?
            .try_into()
            .map_err(|_| DecisionError::Malformed)?;
        key.verify_strict(&signed_message(&payload), &Signature::from_bytes(&sig))
            .map_err(|_| DecisionError::BadSignature)?;
        let decision: Decision =
            serde_json::from_slice(&payload).map_err(|_| DecisionError::Malformed)?;
        if now_ms > decision.expires_at_ms {
            return Err(DecisionError::Expired);
        }
        Ok(decision)
    }
}

fn signed_message(payload: &[u8]) -> Vec<u8> {
    [DOMAIN, payload].concat()
}

fn valid_key_id(kid: &str) -> bool {
    (1..=64).contains(&kid.len())
        && kid
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Signs a decision: for customer backends, tests and the Python helper. The runtime never
/// needs this.
#[cfg(any(test, feature = "sign"))]
pub fn sign(decision: &Decision, key_id: &str, secret_key: &[u8; 32]) -> Result<String, String> {
    use ed25519_dalek::{Signer, SigningKey};
    if !valid_key_id(key_id) {
        return Err("key IDs are 1-64 letters, digits, '-' or '_'".into());
    }
    let payload = serde_json::to_vec(decision).map_err(|e| e.to_string())?;
    let sig = SigningKey::from_bytes(secret_key).sign(&signed_message(&payload));
    Ok(format!(
        "{PREFIX}.{key_id}.{}.{}",
        URL_SAFE_NO_PAD.encode(&payload),
        URL_SAFE_NO_PAD.encode(sig.to_bytes())
    ))
}

/// The public key of a secret key, base64url, for `$SEMAFORE_DECISION_KEYS`.
#[cfg(any(test, feature = "sign"))]
pub fn public_key(secret_key: &[u8; 32]) -> String {
    let key = ed25519_dalek::SigningKey::from_bytes(secret_key).verifying_key();
    URL_SAFE_NO_PAD.encode(key.to_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECRET: [u8; 32] = [7; 32];

    fn decision() -> Decision {
        Decision {
            decision_id: "dec_1".into(),
            proposal_id: "prop_1".into(),
            digest: "sha256:00".into(),
            principal: "user_9".into(),
            tenant: "t".into(),
            app: "a".into(),
            revision: "r1".into(),
            policy_version: "p1".into(),
            verdict: Verdict::Approve,
            expires_at_ms: 1_000,
        }
    }

    fn verifier() -> DecisionVerifier {
        DecisionVerifier::from_config(&format!("k1={}", public_key(&SECRET))).unwrap()
    }

    #[test]
    fn round_trip_and_expiry() {
        let token = sign(&decision(), "k1", &SECRET).unwrap();
        assert_eq!(verifier().verify(&token, 1_000).unwrap(), decision());
        assert_eq!(
            verifier().verify(&token, 1_001),
            Err(DecisionError::Expired)
        );
    }

    #[test]
    fn refusals() {
        let token = sign(&decision(), "k1", &SECRET).unwrap();
        let other = sign(&decision(), "k1", &[8; 32]).unwrap();
        assert_eq!(
            verifier().verify(&other, 0),
            Err(DecisionError::BadSignature)
        );
        let unknown = sign(&decision(), "k2", &SECRET).unwrap();
        assert_eq!(
            verifier().verify(&unknown, 0),
            Err(DecisionError::UnknownKey)
        );
        // Changing one payload byte breaks the signature.
        let mut parts: Vec<String> = token.split('.').map(str::to_owned).collect();
        let mut payload = URL_SAFE_NO_PAD.decode(&parts[2]).unwrap();
        let at = payload.iter().position(|b| *b == b'9').unwrap();
        payload[at] = b'8';
        parts[2] = URL_SAFE_NO_PAD.encode(payload);
        assert_eq!(
            verifier().verify(&parts.join("."), 0),
            Err(DecisionError::BadSignature)
        );
        for bad in [
            "",
            "sfd1.k1.x",
            "sfd2.k1.a.b",
            "sfd1.k1.!!.b",
            "sfd1.k1.a.b.c",
        ] {
            assert!(verifier().verify(bad, 0).is_err(), "{bad}");
        }
        let big = "a".repeat(MAX_TOKEN_BYTES + 1);
        assert_eq!(verifier().verify(&big, 0), Err(DecisionError::TooLarge));
        assert_eq!(
            DecisionVerifier::new().verify(&token, 0),
            Err(DecisionError::UnknownKey)
        );
    }

    #[test]
    fn config_rejects_bad_keys() {
        assert!(DecisionVerifier::from_config("k1").is_err());
        assert!(DecisionVerifier::from_config("k1=abc").is_err());
        assert!(DecisionVerifier::from_config("bad id=AAAA").is_err());
        assert!(DecisionVerifier::from_config("").unwrap().is_empty());
    }
}
