//! Durable actions in a session (Plan 29 D4, feature `action.proposal`).
//!
//! The model sees each [`ActionSpec`] as a tool. Calling it validates the arguments and writes
//! an immutable proposal to the action store; nothing runs yet. Under a scoped permit policy
//! the action is dispatched at once; otherwise it waits for a decision the customer backend
//! signed, relayed by the client with `action.decide`. Every state change becomes an
//! `action.status` event and the context key `action.<action_id>`.
//!
//! The store is the single authority: claims, decisions, intent fences and session end are
//! all atomic there, so a stale spoken result can be fenced while durable reconciliation goes on.

use crate::hooks::{AgentHooks, Change, SessionHandle, TaskRun};
use semafore_actions::decision::DecisionVerifier;
use semafore_actions::{
    ActionRecord, ActionStore, EffectError, EffectOutcome, EffectRequest, Engine, Executor,
    Idempotency, Policy, Readback, Scope, StoreError,
};
use semafore_core::protocol::{ActionProposed, ActionStatus, ErrorCode};
use semafore_core::reducer::{Event, TaskOutcome};
use semafore_models::{BoxFuture, ToolCall, ToolSpec};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{OnceCell, mpsc};

mod schema;

/// One action the model may propose.
#[derive(Clone, Debug, PartialEq)]
pub struct ActionSpec {
    pub name: String,
    /// What the model reads. Separate from the executor's own contract.
    pub description: String,
    /// JSON Schema of the arguments (objects of scalars, arrays and nested objects).
    pub parameters: Value,
    pub schema_version: u32,
    pub policy: Policy,
    /// Context keys the action depends on: a newer version of any of them before the claim
    /// cancels it (`intent_changed`).
    pub depends_on: Vec<String>,
    /// What the executor's provider has shown about repeating a request.
    pub idempotency: Idempotency,
}

/// The runtime's action store and decision keys.
pub struct Actions {
    store: Arc<dyn ActionStore>,
    verifier: DecisionVerifier,
    scope: Scope,
    owner: String,
    reconciliation_owner: String,
    ttl_ms: u64,
}

impl std::fmt::Debug for Actions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Actions")
            .field("scope", &self.scope)
            .field("owner", &self.owner)
            .field("ttl_ms", &self.ttl_ms)
            .finish_non_exhaustive()
    }
}

impl Actions {
    /// Actions in `store`, with decisions checked against `verifier`'s public keys and bound
    /// to `scope`. Proposals expire after 5 minutes unless changed with [`Actions::with_ttl`].
    pub fn new(store: Arc<dyn ActionStore>, verifier: DecisionVerifier, scope: Scope) -> Self {
        Self {
            store,
            verifier,
            scope,
            owner: runtime_owner(),
            reconciliation_owner: "customer".into(),
            ttl_ms: 5 * 60 * 1000,
        }
    }

    pub fn with_ttl(mut self, ttl_ms: u64) -> Self {
        self.ttl_ms = ttl_ms.max(1);
        self
    }

    /// Who settles an `unknown` outcome (shown in the action record).
    pub fn with_reconciliation_owner(mut self, owner: impl Into<String>) -> Self {
        self.reconciliation_owner = owner.into();
        self
    }

    /// This runtime instance's owner ID (unique per process by default).
    pub fn with_owner(mut self, owner: impl Into<String>) -> Self {
        self.owner = owner.into();
        self
    }

    pub fn store(&self) -> &Arc<dyn ActionStore> {
        &self.store
    }

    fn engine(&self) -> Engine {
        Engine::new(
            self.store.clone(),
            self.owner.clone(),
            self.reconciliation_owner.clone(),
        )
    }
}

fn runtime_owner() -> String {
    format!("rt_{}_{:x}", std::process::id(), now_ms())
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// The status event for a stored action.
pub fn status_of(record: &ActionRecord) -> ActionStatus {
    ActionStatus {
        action_id: record.proposal.action_id.clone(),
        proposal_id: record.proposal.proposal_id.clone(),
        state: record.state.as_str().to_owned(),
        reason: record.reason.clone(),
        result: record.result.clone(),
        revoke_requested: record.revoke_requested,
    }
}

/// One session's view of the action store.
pub(crate) struct SessionActions {
    actions: Arc<Actions>,
    engine: Engine,
    hooks: Arc<dyn AgentHooks>,
    handle: SessionHandle,
    inbox: mpsc::Sender<Event>,
    session_id: String,
    specs: BTreeMap<String, ActionSpec>,
    versions: Mutex<HashMap<String, u64>>,
    generation: AtomicU64,
    counter: AtomicU64,
    owned: OnceCell<()>,
}

impl SessionActions {
    pub(crate) fn new(
        actions: Arc<Actions>,
        hooks: Arc<dyn AgentHooks>,
        handle: SessionHandle,
        inbox: mpsc::Sender<Event>,
    ) -> Option<Arc<Self>> {
        let specs: BTreeMap<_, _> = hooks
            .actions()
            .into_iter()
            .map(|s| (s.name.clone(), s))
            .collect();
        if specs.is_empty() {
            return None;
        }
        Some(Arc::new(Self {
            engine: actions.engine(),
            session_id: handle.session_id().to_owned(),
            actions,
            hooks,
            handle,
            inbox,
            specs,
            versions: Mutex::default(),
            generation: AtomicU64::new(0),
            counter: AtomicU64::new(0),
            owned: OnceCell::new(),
        }))
    }

    fn tool_specs(&self) -> Vec<ToolSpec> {
        self.specs
            .values()
            .map(|s| ToolSpec {
                name: s.name.clone(),
                description: s.description.clone(),
                parameters: s.parameters.clone(),
            })
            .collect()
    }

    pub(crate) fn set_generation(&self, generation: u64) {
        self.generation.store(generation, Ordering::Relaxed);
    }

    /// Takes ownership of the session in the store once; later owners fence this one.
    async fn own(&self) -> Result<(), StoreError> {
        let store = self.actions.store.clone();
        let (session, owner) = (self.session_id.clone(), self.actions.owner.clone());
        self.owned
            .get_or_try_init(|| async move {
                blocking(move || store.take_ownership(&session, &owner, now_ms()).map(drop)).await
            })
            .await
            .copied()
    }

    /// The model called an action: validate, propose, and dispatch at once under a permit.
    async fn propose(self: Arc<Self>, call: ToolCall) -> Result<Value, String> {
        let spec = self
            .specs
            .get(&call.name)
            .cloned()
            .ok_or("unknown action")?;
        let arguments: Value = serde_json::from_str(&call.arguments)
            .map_err(|e| format!("arguments are not JSON: {e}"))?;
        schema::validate(&spec.parameters, &arguments)?;
        self.own().await.map_err(|e| e.code().to_owned())?;
        let n = self.counter.fetch_add(1, Ordering::Relaxed) + 1;
        let deps = {
            let versions = self.versions.lock().unwrap_or_else(|e| e.into_inner());
            spec.depends_on
                .iter()
                .map(|k| (k.clone(), versions.get(k).copied().unwrap_or(0)))
                .collect()
        };
        let proposal = semafore_actions::propose(
            format!("prop_{}_{n}", self.session_id),
            format!("act_{}_{n}", self.session_id),
            &self.session_id,
            self.actions.scope.clone(),
            &spec.name,
            spec.schema_version,
            &arguments,
            deps,
            self.generation.load(Ordering::Relaxed),
            now_ms(),
            self.actions.ttl_ms,
        );
        let store = self.actions.store.clone();
        let (p, policy) = (proposal.clone(), spec.policy.clone());
        let t = blocking(move || store.insert(&p, &policy, now_ms()))
            .await
            .map_err(|e| e.code().to_owned())?;
        self.emit(Event::ActionProposed(ActionProposed {
            proposal_id: proposal.proposal_id.clone(),
            action_id: proposal.action_id.clone(),
            name: proposal.name.clone(),
            schema_version: proposal.schema_version,
            arguments: proposal.arguments.clone(),
            argument_digest: proposal.digest.clone(),
            policy: match spec.policy {
                Policy::Confirm => "confirm".into(),
                Policy::Permit { .. } => "permit".into(),
            },
            generation: proposal.generation,
            expires_at_ms: proposal.expires_at_ms,
        }))
        .await;
        self.emit_record(&t.record).await;
        if matches!(spec.policy, Policy::Confirm) {
            return Ok(json!({
                "action_id": proposal.action_id,
                "state": "awaiting_confirmation",
                "note": "Nothing has happened yet: the user must confirm first. Say so; do not \
                         claim it is done.",
            }));
        }
        let record = self.dispatch(&proposal.action_id, &spec).await?;
        Ok(model_view(&record))
    }

    async fn dispatch(&self, action_id: &str, spec: &ActionSpec) -> Result<ActionRecord, String> {
        let executor = HookExecutor {
            hooks: self.hooks.clone(),
            handle: self.handle.clone(),
            name: spec.name.clone(),
            idempotency: spec.idempotency,
        };
        match self.engine.dispatch(action_id, &executor).await {
            Ok(record) => {
                self.emit_record(&record).await;
                Ok(record)
            }
            Err(StoreError::Refused {
                code,
                record: Some(record),
            }) => {
                self.emit_record(&record).await;
                Err(code.to_owned())
            }
            Err(e) => Err(e.code().to_owned()),
        }
    }

    /// Applies a relayed decision: verify, bind to this session's proposal, then dispatch.
    pub(crate) fn decide(self: &Arc<Self>, token: String) {
        let this = self.clone();
        tokio::spawn(async move {
            if let Err(message) = this.apply_decision(token).await {
                this.emit(Event::Reject {
                    code: ErrorCode::InvalidDecision,
                    message,
                })
                .await;
            }
        });
    }

    async fn apply_decision(&self, token: String) -> Result<(), String> {
        let decision = self
            .actions
            .verifier
            .verify(&token, now_ms())
            .map_err(|e| e.code().to_owned())?;
        let store = self.actions.store.clone();
        let proposal_id = decision.proposal_id.clone();
        let record = blocking(move || store.by_proposal(&proposal_id))
            .await
            .map_err(|e| e.code().to_owned())?
            .filter(|r| r.proposal.session_id == self.session_id)
            .ok_or("decision_unknown_proposal")?;
        self.own().await.map_err(|e| e.code().to_owned())?;
        let store = self.actions.store.clone();
        let applied = blocking(move || store.decide(&decision, now_ms())).await;
        let t = match applied {
            Ok(t) => t,
            Err(StoreError::Refused { code, record }) => {
                // Report the action's state as it now stands (an expired one was cancelled).
                if let Some(r) = record {
                    self.emit_record(&r).await;
                }
                return Err(format!("decision refused: {code}"));
            }
            Err(e) => return Err(e.code().to_owned()),
        };
        self.emit_record(&t.record).await;
        if t.duplicate || t.record.state != semafore_actions::ActionState::Authorized {
            return Ok(());
        }
        let spec = self
            .specs
            .get(&record.proposal.name)
            .cloned()
            .ok_or("action_no_longer_registered")?;
        // Refusals at the claim (expired, intent changed) are reported as the action's status.
        let _ = self.dispatch(&record.proposal.action_id, &spec).await;
        Ok(())
    }

    /// A context key reached `version`: cancel unclaimed actions that read an older one.
    pub(crate) fn context_changed(self: &Arc<Self>, key: &str, version: u64) {
        self.versions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key.to_owned(), version);
        if !self
            .specs
            .values()
            .any(|s| s.depends_on.iter().any(|k| k == key))
        {
            return;
        }
        let this = self.clone();
        let key = key.to_owned();
        tokio::spawn(async move {
            let store = this.actions.store.clone();
            let session = this.session_id.clone();
            match blocking(move || store.bump_intent(&session, &key, version, now_ms())).await {
                Ok(cancelled) => {
                    for r in cancelled {
                        this.emit_record(&r).await;
                    }
                }
                Err(e) => tracing::warn!(error = %e, "intent fence not recorded"),
            }
        });
    }

    /// The session ended: fence every unclaimed action. Claimed ones keep reconciling.
    pub(crate) fn end(self: &Arc<Self>) {
        let store = self.actions.store.clone();
        let session = self.session_id.clone();
        tokio::spawn(async move {
            if let Err(e) =
                blocking(move || store.end_session(&session, "session_ended", now_ms())).await
            {
                tracing::warn!(error = %e, "session end not recorded in the action store");
            }
        });
    }

    async fn emit_record(&self, record: &ActionRecord) {
        self.emit(Event::ActionStatus(status_of(record))).await;
    }

    async fn emit(&self, event: Event) {
        let _ = self.inbox.send(event).await;
    }
}

/// What the model is told about an action's outcome.
fn model_view(record: &ActionRecord) -> Value {
    let mut v = json!({
        "action_id": record.proposal.action_id,
        "state": record.state.as_str(),
    });
    if let Some(r) = &record.result {
        v["result"] = r.clone();
    }
    if let Some(r) = &record.reason {
        v["reason"] = Value::String(r.clone());
    }
    v
}

struct HookExecutor {
    hooks: Arc<dyn AgentHooks>,
    handle: SessionHandle,
    name: String,
    idempotency: Idempotency,
}

impl Executor for HookExecutor {
    fn execute(
        &self,
        request: EffectRequest,
    ) -> semafore_actions::engine::BoxFuture<'_, Result<EffectOutcome, EffectError>> {
        self.hooks.execute_action(request, self.handle.clone())
    }

    fn readback(&self, effect_key: &str) -> semafore_actions::engine::BoxFuture<'_, Readback> {
        self.hooks.readback_action(
            self.name.clone(),
            effect_key.to_owned(),
            self.handle.clone(),
        )
    }

    fn idempotency(&self) -> Idempotency {
        self.idempotency
    }
}

/// Agent hooks with the session's actions offered as tools.
pub(crate) struct ActionHooks {
    pub(crate) inner: Arc<dyn AgentHooks>,
    pub(crate) actions: Arc<SessionActions>,
}

impl AgentHooks for ActionHooks {
    fn system_prompt(&self) -> String {
        self.inner.system_prompt()
    }

    fn tools(&self) -> Vec<ToolSpec> {
        let mut tools = self.inner.tools();
        tools.extend(self.actions.tool_specs());
        tools
    }

    fn watched(&self) -> Vec<String> {
        self.inner.watched()
    }

    fn call_tool(
        &self,
        call: ToolCall,
        session: SessionHandle,
    ) -> BoxFuture<Result<Value, String>> {
        if self.actions.specs.contains_key(&call.name) {
            return Box::pin(self.actions.clone().propose(call));
        }
        self.inner.call_tool(call, session)
    }

    fn on_change(&self, change: Change, session: SessionHandle) -> BoxFuture<()> {
        self.inner.on_change(change, session)
    }

    fn transcribe(
        &self,
        utterance: crate::audio::Utterance,
        session: SessionHandle,
    ) -> BoxFuture<Result<Option<String>, String>> {
        self.inner.transcribe(utterance, session)
    }

    fn run_task(&self, task: TaskRun, session: SessionHandle) -> BoxFuture<TaskOutcome> {
        self.inner.run_task(task, session)
    }

    fn actions(&self) -> Vec<ActionSpec> {
        self.inner.actions()
    }

    fn execute_action(
        &self,
        request: EffectRequest,
        session: SessionHandle,
    ) -> BoxFuture<Result<EffectOutcome, EffectError>> {
        self.inner.execute_action(request, session)
    }

    fn readback_action(
        &self,
        name: String,
        effect_key: String,
        session: SessionHandle,
    ) -> BoxFuture<Readback> {
        self.inner.readback_action(name, effect_key, session)
    }
}

async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, StoreError> + Send + 'static,
) -> Result<T, StoreError> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| StoreError::Unavailable(format!("store task failed: {e}")))?
}
