//! Camera stills (`video.input`): the packets the transport hands in, and the per-session store
//! of accepted stills that agent code and vision models read.
//!
//! The reducer decides which stills are accepted (sampling budget, sequence order) and records
//! only their metadata as `obs.<track_id>`. Image bytes never enter the context store or the
//! rendered prompt text; they live here, bounded per track.

use semafore_core::protocol::ImageCodec;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use tokio::time::Instant;

/// One image frame from the transport, before the reducer has seen it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImagePacket {
    pub binary_id: u16,
    pub seq: u32,
    pub captured_at_ms: u64,
    pub payload: Vec<u8>,
}

/// An accepted camera still.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub track_id: String,
    pub seq: u64,
    /// Capture time on the client's clock for this track, in milliseconds.
    pub captured_at_ms: u64,
    pub codec: ImageCodec,
    pub data: Arc<[u8]>,
    /// When the runtime received it.
    pub received_at: Instant,
}

impl Image {
    /// The still as a model input.
    pub fn input(&self) -> semafore_models::ImageInput {
        semafore_models::ImageInput {
            media_type: self.codec.media_type().to_owned(),
            data: self.data.clone(),
        }
    }
}

/// Accepted stills per open camera track, newest last, at most `depth` per track.
#[derive(Debug, Default)]
pub struct ImageStore {
    depth: usize,
    tracks: BTreeMap<String, VecDeque<Image>>,
}

impl ImageStore {
    pub fn new(depth: usize) -> Self {
        Self {
            depth: depth.max(1),
            tracks: BTreeMap::new(),
        }
    }

    pub(crate) fn open(&mut self, track_id: &str) {
        self.tracks.entry(track_id.to_owned()).or_default();
    }

    pub(crate) fn close(&mut self, track_id: &str) {
        self.tracks.remove(track_id);
    }

    pub(crate) fn keep(&mut self, image: Image) {
        let Some(stills) = self.tracks.get_mut(&image.track_id) else {
            return;
        };
        stills.push_back(image);
        while stills.len() > self.depth {
            stills.pop_front();
        }
    }

    /// The newest accepted still of a track.
    pub fn latest(&self, track_id: &str) -> Option<&Image> {
        self.tracks.get(track_id).and_then(VecDeque::back)
    }

    /// A specific accepted still, while it is still kept.
    pub fn get(&self, track_id: &str, seq: u64) -> Option<&Image> {
        self.tracks
            .get(track_id)?
            .iter()
            .rev()
            .find(|i| i.seq == seq)
    }

    /// The newest still of every open track.
    pub fn latest_all(&self) -> impl Iterator<Item = &Image> {
        self.tracks.values().filter_map(VecDeque::back)
    }
}

/// Image frames that arrived but that the reducer has not yet accepted, keyed by track and
/// sequence number. Cleared after every event, so a dropped still never lingers.
#[derive(Debug, Default)]
pub(crate) struct Pending(HashMap<(String, u64), Image>);

impl Pending {
    pub(crate) fn hold(&mut self, image: Image) {
        self.0.insert((image.track_id.clone(), image.seq), image);
    }

    pub(crate) fn take(&mut self, track_id: &str, seq: u64) -> Option<Image> {
        self.0.remove(&(track_id.to_owned(), seq))
    }

    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn still(track: &str, seq: u64) -> Image {
        Image {
            track_id: track.into(),
            seq,
            captured_at_ms: seq * 1000,
            codec: ImageCodec::Jpeg,
            data: Arc::from(vec![0xFF, 0xD8, 0xFF, seq as u8]),
            received_at: Instant::now(),
        }
    }

    #[test]
    fn store_keeps_the_newest_per_track_and_only_for_open_tracks() {
        let mut store = ImageStore::new(2);
        store.keep(still("camera", 1));
        assert!(
            store.latest("camera").is_none(),
            "closed track keeps nothing"
        );
        store.open("camera");
        for seq in 1..=3 {
            store.keep(still("camera", seq));
        }
        assert_eq!(store.latest("camera").map(|i| i.seq), Some(3));
        assert!(store.get("camera", 1).is_none(), "evicted past depth");
        assert_eq!(store.get("camera", 2).map(|i| i.seq), Some(2));
        assert_eq!(store.latest_all().count(), 1);
        store.close("camera");
        assert!(store.latest("camera").is_none());
    }

    #[test]
    fn input_is_a_data_url_of_the_codec() {
        let url = still("camera", 1).input().data_url();
        assert!(url.starts_with("data:image/jpeg;base64,/9j/"), "{url}");
    }
}
