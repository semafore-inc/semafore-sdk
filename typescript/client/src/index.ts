/**
 * `@semafore-inc/client`: talk to a Semafore agent from a browser (or Node 22+).
 *
 * ```ts
 * import { connectAgent, Microphone, ReplyPlayer, webAudioSink } from "@semafore-inc/client";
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
  CameraTrack,
  type ConnectOptions,
  connectAgent,
  type Frame,
  negotiate,
  RuntimeRefused,
  type Transport,
  type WebSocketLike,
  webSocketTransport,
} from "./connection.ts";
export { Camera, type CameraOptions, scaledSize, type StillSource, videoSource } from "./camera.ts";
export {
  type LatencySummary,
  LatencyMeter,
  METRICS,
  type Metric,
  OnsetDetector,
  percentile,
} from "./metrics.ts";
export { Framer, Microphone, type MicrophoneOptions } from "./microphone.ts";
export {
  type DecodedAudio,
  OPUS_RATES,
  type OpusEncoderOptions,
  opusSupported,
  type PacketDecoder,
  type PacketEncoder,
  type WebCodecs,
  WebCodecsOpusDecoder,
  WebCodecsOpusEncoder,
} from "./opus.ts";
export { type AckSink, type AudioSink, type PlayerOptions, ReplyPlayer, webAudioSink } from "./player.ts";
export {
  type ActionProposed,
  type ActionState,
  type ActionStatus,
  type AudioCodec,
  type AudioOutputFormat,
  binaryKind,
  decodeOutputAudio,
  decodeWorldFrame,
  encodeAudioFrame,
  encodeImageFrame,
  encodeWorldFrame,
  type Envelope,
  Feature,
  floatToPcm16,
  IMAGE_HEADER_LEN,
  type ImageCodec,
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
  WORLD_HEADER_LEN,
  type WorldCodec,
  type WorldFrame,
  type WorldOutputFormat,
  type WorldState,
  type WorldStatus,
  type AppEvent,
} from "./protocol.ts";
export {
  CONTROL_CHANNEL,
  connectAgentWebRtc,
  dataChannelTransport,
  parseSignal,
  type AttachTarget,
  attachWebRtc,
  type HostedSession,
  type PeerConnectionLike,
  SIGNAL_PATH,
  signalUrl,
  type WebRtcConnectOptions,
  WebRtcConnection,
} from "./webrtc.ts";
export { rgb24ToRgba, WorldView } from "./world.ts";
export {
  type Admission,
  AdmissionRefused,
  admitWebRtc,
  connectHostedWebRtc,
  type FetchLike,
  gatewayOrigin,
  type HostedTarget,
  type HostedWebRtcOptions,
  parseAdmission,
  type ResumeOptions,
  resumeHostedWebRtc,
} from "./hosted.ts";
