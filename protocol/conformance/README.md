# Runtime conformance transcripts

Language-neutral scripts for the Semafore Runtime reducer. Every binding (Rust, Python, TypeScript) must pass all of them.
Each step is a timed reducer event with the ordered wire `type`s it must send (`expect`) and,
optionally, the non-send effects it must produce (`expect_effects`) and, per sent frame, an object
its `payload` must contain (`expect_payloads`, `null` skips a frame). `session.features` sets the
negotiated features. Every run also checks the
global invariants: no `output.delta` for a closed generation and a gap-free `server_seq`.

Rust runs them in `sdk/crates/semafore-core/tests/conformance.rs`. Python and TypeScript bindings
must pass the same files.

Reducer events in a step (`event`): `client` (a wire frame), `output_chunk`, `output_done`,
`output_failed`, `spawn_task`, `task_finished`, `commit`, `tick`, `reject`, and from media
processing `speech` (`signal.kind`: `started`, `barge_in`, `ended`), `utterance` and `media_gap`.
Spoken output adds `output_audio` (`output_id`, `generation`, `chunk_seq`, `last`, `payload` bytes);
`session.audio_output` sets the output format, and accepted audio shows up as the `send_media`
effect. The invariants also reject output audio for a closed or non-current generation, audio
for a chunk whose text was not yet sent, and gaps in the output frame sequence.

World streams (`world.stream`): `session.world` sets the stream format announced in the welcome.
The world model reports `world_failed` (`episode`, `reason`) and `world_closed` (`reason`);
accepted client commands show up as the `world_action`, `world_reset` and `world_pause` effects.
Frames never pass through the reducer, so no transcript carries them; the server and binding
tests check frame delivery and episode fencing.

Application events (`app.events`): `publish` takes `topic`, `data`, optional `task_id` and
`generation`. Only explicit publication sends `app.event`; context commits stay private. Topic,
JSON size and complete negotiated frame bounds apply before sequence/replay retention. Task and
responsive-generation scopes are checked at publication. Delivery uses the ordinary reliable
sequence, replay and slow-client overflow behavior. These identifiers do not authorize access.
