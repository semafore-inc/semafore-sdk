use super::*;
use semafore_protocol::{AppEvent, FEATURE_APP_EVENTS, valid_app_event};

impl SessionReducer {
    pub(super) fn on_publish(
        &mut self,
        now_ms: u64,
        topic: String,
        data: Value,
        task_id: Option<TaskId>,
        generation: Option<u64>,
    ) {
        if !self.cfg.features.iter().any(|f| f == FEATURE_APP_EVENTS)
            || !valid_app_event(&topic, &data)
        {
            return;
        }
        if generation.is_some_and(|g| g != self.generation || self.detached) {
            self.counters.fenced_results += 1;
            return;
        }
        if let Some(id) = task_id {
            let valid = self.tasks.get(&id).is_some_and(|t| {
                t.state == TaskState::Running
                    && !t.deadline_ms.is_some_and(|d| now_ms > d)
                    && !(t.survives == Survives::Turn && t.origin_generation < self.generation)
                    && self.context.validate(&t.deps).is_ok()
            });
            if !valid {
                self.counters.fenced_results += 1;
                return;
            }
        }
        let body = ServerMessage::AppEvent(AppEvent {
            topic,
            data,
            context_version: self.context.seq(),
            generation,
        });
        // The whole envelope must also fit the negotiated control-frame bound. Do this
        // before advancing server_seq or retaining anything for replay.
        let frame = ServerFrame {
            v: self.cfg.version.clone(),
            session_id: self.cfg.session_id.clone(),
            attachment_epoch: self.gate.epoch(),
            server_seq: self.server_seq + 1,
            reply_to: None,
            body: body.clone(),
        };
        if serde_json::to_vec(&frame).map_or(true, |v| {
            v.len() > self.cfg.limits.max_control_frame_bytes as usize
        }) {
            return;
        }
        self.send(body);
    }
}
