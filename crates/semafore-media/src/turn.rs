//! Turn detection: endpointing and barge-in from per-frame speech probabilities.
//!
//! The detector is a pure state machine over stream time (microseconds of audio consumed), so
//! the same input always yields the same events. It uses hysteresis: a frame counts as speech
//! above `start_threshold` and as silence below `end_threshold`; frames in between continue the
//! current state. A turn starts after `min_speech_us` of speech and ends after `end_silence_us`
//! of silence. While the agent is speaking, a barge-in needs `barge_in_us` of speech, which
//! filters short backchannels ("mm-hm") and echo blips that a plain start would accept.

/// Tunables for [`TurnDetector`].
#[derive(Clone, Debug, PartialEq)]
pub struct TurnConfig {
    pub start_threshold: f32,
    pub end_threshold: f32,
    pub min_speech_us: u64,
    pub end_silence_us: u64,
    pub barge_in_us: u64,
    /// Ends a turn that runs this long without a pause. `None` never forces an end.
    pub max_turn_us: Option<u64>,
}

impl Default for TurnConfig {
    fn default() -> Self {
        Self {
            start_threshold: 0.6,
            end_threshold: 0.35,
            min_speech_us: 120_000,
            end_silence_us: 600_000,
            barge_in_us: 250_000,
            max_turn_us: Some(60_000_000),
        }
    }
}

/// Why a turn ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndReason {
    Silence,
    MaxDuration,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnEvent {
    /// The user started a turn. `at_us` is where the speech run began.
    SpeechStarted { at_us: u64 },
    /// The user spoke over the agent long enough to interrupt it.
    BargeIn { at_us: u64 },
    /// The turn ended. `end_us` is the end of the last speech frame.
    SpeechEnded {
        start_us: u64,
        end_us: u64,
        reason: EndReason,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Idle,
    /// Speech run that has not reached `min_speech_us` yet.
    Onset {
        start_us: u64,
    },
    Speaking {
        start_us: u64,
        last_speech_end_us: u64,
        barged_in: bool,
    },
}

#[derive(Clone, Debug)]
pub struct TurnDetector {
    cfg: TurnConfig,
    state: State,
    now_us: u64,
    agent_speaking: bool,
}

impl TurnDetector {
    pub fn new(cfg: TurnConfig) -> Self {
        assert!(
            cfg.end_threshold <= cfg.start_threshold,
            "end_threshold must not exceed start_threshold"
        );
        Self {
            cfg,
            state: State::Idle,
            now_us: 0,
            agent_speaking: false,
        }
    }

    /// Stream time consumed so far.
    pub fn now_us(&self) -> u64 {
        self.now_us
    }

    /// True while a user turn is open.
    pub fn in_turn(&self) -> bool {
        matches!(self.state, State::Speaking { .. })
    }

    /// Tells the detector whether agent output is playing. Barge-in applies only then.
    pub fn set_agent_speaking(&mut self, speaking: bool) {
        self.agent_speaking = speaking;
    }

    /// Consumes one scored frame of `duration_us` and returns the events it causes, in order.
    pub fn push(&mut self, probability: f32, duration_us: u64) -> Vec<TurnEvent> {
        let start = self.now_us;
        let end = start + duration_us;
        self.now_us = end;
        let speech = probability >= self.cfg.start_threshold;
        let silence = probability < self.cfg.end_threshold;
        let mut events = Vec::new();

        self.state = match self.state {
            State::Idle if speech => self.onset(start, end, &mut events),
            State::Idle => State::Idle,
            State::Onset { .. } if silence => State::Idle,
            State::Onset { start_us } => self.onset(start_us, end, &mut events),
            State::Speaking {
                start_us,
                last_speech_end_us,
                barged_in,
            } => {
                let last = if silence { last_speech_end_us } else { end };
                let barged = barged_in || self.barge_in(start_us, last, barged_in, &mut events);
                if end - last >= self.cfg.end_silence_us {
                    events.push(TurnEvent::SpeechEnded {
                        start_us,
                        end_us: last,
                        reason: EndReason::Silence,
                    });
                    State::Idle
                } else if self.cfg.max_turn_us.is_some_and(|m| end - start_us >= m) {
                    events.push(TurnEvent::SpeechEnded {
                        start_us,
                        end_us: last,
                        reason: EndReason::MaxDuration,
                    });
                    State::Idle
                } else {
                    State::Speaking {
                        start_us,
                        last_speech_end_us: last,
                        barged_in: barged,
                    }
                }
            }
        };
        events
    }

    /// Ends an open turn now, for example when the audio track closes.
    pub fn finish(&mut self) -> Option<TurnEvent> {
        let state = std::mem::replace(&mut self.state, State::Idle);
        match state {
            State::Speaking {
                start_us,
                last_speech_end_us,
                ..
            } => Some(TurnEvent::SpeechEnded {
                start_us,
                end_us: last_speech_end_us,
                reason: EndReason::Silence,
            }),
            _ => None,
        }
    }

    fn onset(&self, start_us: u64, end: u64, events: &mut Vec<TurnEvent>) -> State {
        if end - start_us < self.cfg.min_speech_us {
            return State::Onset { start_us };
        }
        events.push(TurnEvent::SpeechStarted { at_us: start_us });
        let barged_in = self.barge_in(start_us, end, false, events);
        State::Speaking {
            start_us,
            last_speech_end_us: end,
            barged_in,
        }
    }

    /// Emits `BargeIn` once per turn when the agent is speaking and the user has spoken long
    /// enough. Returns whether it fired.
    fn barge_in(
        &self,
        start_us: u64,
        end: u64,
        already: bool,
        events: &mut Vec<TurnEvent>,
    ) -> bool {
        if already || !self.agent_speaking || end - start_us < self.cfg.barge_in_us {
            return false;
        }
        events.push(TurnEvent::BargeIn { at_us: start_us });
        true
    }
}

impl Default for TurnDetector {
    fn default() -> Self {
        Self::new(TurnConfig::default())
    }
}
