/**
 * `@semafore/client`: talk to a Semafore agent from a browser (or Node 22+).
 *
 * ```ts
 * import { connectAgent, Microphone, ReplyPlayer, webAudioSink } from "@semafore/client";
 *
 * const conn = await connectAgent(url, { optional: ["audio.input", "audio.output", "playback.ack"] });
 * const mic = await Microphone.open(conn);
 * const player = ReplyPlayer.for(conn, webAudioSink(mic.context));
 * setInterval(() => player.tick(), 50);
 * for await (const frame of conn) {
 *   player.handle(frame);
 *   if (frame.type === "output.delta") show(frame.payload.text);
 * }
 * ```
 */

export {
  AgentConnection,
  AudioTrack,
  type AudioTrackOptions,
  type ConnectOptions,
  connectAgent,
  type Frame,
  RuntimeRefused,
  type WebSocketLike,
} from "./connection.ts";
export { Framer, Microphone, type MicrophoneOptions } from "./microphone.ts";
export { type AckSink, type AudioSink, type PlayerOptions, ReplyPlayer, webAudioSink } from "./player.ts";
export {
  type AudioCodec,
  type AudioOutputFormat,
  decodeOutputAudio,
  encodeAudioFrame,
  type Envelope,
  Feature,
  floatToPcm16,
  type InputSpeech,
  type OutputAudio,
  type OutputCompleted,
  type OutputDelta,
  type OutputInvalidated,
  PROTOCOL_VERSION,
  ProtocolError,
  pcm16ToFloat,
  Resampler,
  type RuntimeErrorPayload,
  type ServerFrame,
  type Welcome,
} from "./protocol.ts";
