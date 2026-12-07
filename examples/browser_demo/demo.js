// Browser voice + vision demo on @semafore-inc/client. Served by serve.py from the SDK directory.
import {
  Camera,
  connectAgent,
  connectAgentWebRtc,
  WorldView,
  LatencyMeter,
  METRICS,
  Microphone,
  OnsetDetector,
  opusSupported,
  ReplyPlayer,
  webAudioSink,
} from "../../typescript/client/dist/index.js";

/** Agreed targets (p95, ms; 2026-12-05), shown beside the measurements. */
const TARGETS = {
  interrupt_to_invalidation: 250,
  barge_in_to_invalidation: 500,
  barge_in_to_next_output: null,
  speech_end_to_first_audio: 1000,
  typed_to_first_output: 800,
  typed_to_first_audio: 1200,
};

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const agentUrl = params.get("agent") ?? "ws://127.0.0.1:8765/agent";
// ?transport=webrtc attaches over WebRTC (serve.py --webrtc): the protocol on a data channel,
// microphone and spoken replies as Opus RTP. The microphone is captured at connect time.
const webrtc = params.get("transport") === "webrtc";

let conn;
let audio;
let player;
let mic;
let camera;
const meter = new LatencyMeter();
const onsets = new OnsetDetector();
let rtcMic;
let world;
let replyText = "";
let replyEl;

function log(text, cls = "event") {
  const el = document.createElement("div");
  el.className = cls;
  el.textContent = text;
  $("log").append(el);
  $("log").scrollTop = $("log").scrollHeight;
  return el;
}

function setState(text) {
  $("state").textContent = text;
}

function enable(on) {
  for (const id of ["mic", "camera", "interrupt", "text", "send", "download", "world-reset", "world-pause"]) {
    $(id).disabled = !on;
  }
}

function renderMetrics() {
  const summary = meter.summary();
  $("metrics").replaceChildren(
    ...METRICS.map((m) => {
      const s = summary[m];
      const row = document.createElement("tr");
      const cells = [m, s.count, s.p50, s.p95, s.max, TARGETS[m] === null ? "–" : `≤ ${TARGETS[m]}`];
      for (const v of cells) {
        const td = document.createElement("td");
        td.textContent = v === null ? "–" : typeof v === "number" ? String(Math.round(v)) : v;
        row.append(td);
      }
      return row;
    }),
  );
}

async function connect() {
  $("connect").disabled = true;
  setState("connecting");
  try {
    // One AudioContext for playback and the microphone: they share a clock. Made in this click.
    audio = new AudioContext();
    // Opus (about a tenth of PCM's bandwidth) where WebCodecs can decode it; ?codec=pcm opts out.
    const opus = params.get("codec") !== "pcm" && (await opusSupported());
    const optional = ["task.status", "audio.input", "audio.output", "video.input", "world.stream"];
    if (webrtc) {
      // RTP playback has no per-chunk clock, so playback.ack is not requested over WebRTC.
      try {
        const media = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        });
        rtcMic = media.getAudioTracks()[0];
      } catch (e) {
        // Still attach: replies play, and typing and the camera work without a microphone.
        log(`no microphone (${e.message}); attaching without one`);
      }
      conn = await connectAgentWebRtc(agentUrl, {
        required: ["text.control"],
        optional: [...optional, "audio.opus"],
        microphone: rtcMic,
      });
      if (conn.remoteAudio !== undefined) {
        $("rtc-audio").srcObject = conn.remoteAudio;
      }
    } else {
      conn = await connectAgent(agentUrl, {
        required: ["text.control"],
        optional: [...optional, "playback.ack", ...(opus ? ["audio.opus"] : [])],
      });
    }
  } catch (e) {
    setState(`failed: ${e.message}`);
    $("connect").disabled = false;
    return;
  }
  const out = conn.audioOutput;
  $("features").textContent =
    `Transport: ${webrtc ? "WebRTC (Opus RTP audio)" : "WebSocket"}. Negotiated: ${conn.features.join(", ")}` +
    (out ? `. Replies: ${out.codec} ${out.sample_rate} Hz.` : "");
  if (out !== undefined && !webrtc) {
    player = ReplyPlayer.for(conn, webAudioSink(audio), { onError: (e) => log(`reply audio: ${e.message}`) });
    setInterval(() => player.tick(), 50);
  }
  enable(true);
  $("mic").disabled = !conn.has("audio.input");
  $("camera").disabled = !conn.has("video.input");
  if (webrtc && conn.microphoneTrack !== undefined) {
    $("mic").textContent = "Microphone off";
    log("microphone on (Opus RTP 48000 Hz)");
  }
  startWorld();
  setState("connected");
  setInterval(renderMetrics, 500);
  renderMetrics();
  void receive();
}

async function receive() {
  for await (const frame of conn) {
    meter.observe(frame);
    player?.handle(frame);
    switch (frame.type) {
      case "output.delta":
        if (replyEl === undefined) {
          replyText = "";
          replyEl = log("", "agent");
        }
        replyText += frame.payload.text;
        replyEl.textContent = `Agent: ${replyText}`;
        setState("replying");
        break;
      case "output.completed":
        replyEl = undefined;
        setState("listening");
        break;
      case "output.invalidated":
        replyEl = undefined;
        log(`interrupted (${frame.payload.reason}); heard through chunk ${frame.payload.last_played_chunk_seq ?? "?"}`);
        setState("listening");
        break;
      case "input.speech":
        log(`speech ${frame.payload.state}`);
        break;
      case "observation.gap":
        log(`gap on ${frame.payload.track_id}: ${frame.payload.from_seq}..${frame.payload.to_seq} (${frame.payload.reason})`);
        break;
      case "world.status":
        $("world-state").textContent = `episode ${frame.payload.episode}, ${frame.payload.state}`;
        $("world-pause").textContent = frame.payload.state === "paused" ? "Resume" : "Pause";
        break;
      case "runtime.error":
        log(`error ${frame.payload.code}: ${frame.payload.message}`);
        break;
      default:
        break;
    }
  }
  setState("disconnected");
  enable(false);
}

async function toggleMic() {
  if (webrtc) {
    // One offer per attachment: the RTP track stays, muting sends silence.
    if (rtcMic !== undefined) {
      rtcMic.enabled = !rtcMic.enabled;
      $("mic").textContent = rtcMic.enabled ? "Microphone off" : "Microphone on";
    }
    return;
  }
  if (mic !== undefined) {
    mic.close();
    mic = undefined;
    $("mic").textContent = "Microphone on";
    return;
  }
  mic = await Microphone.open(conn, {
    context: audio,
    onFrame: (frame) => {
      if (onsets.push(frame)) {
        meter.speechOnset((player?.buffered ?? 0) > 0.05);
      }
    },
  });
  $("mic").textContent = "Microphone off";
  log(`microphone on (${mic.track.codec} ${mic.track.sampleRate} Hz)`);
}

async function toggleCamera() {
  if (camera !== undefined) {
    camera.close();
    camera = undefined;
    $("camera").textContent = "Camera on";
    $("stills").textContent = "Camera off.";
    return;
  }
  camera = await Camera.open(conn, { video: $("preview"), maxWidth: 640, quality: 0.7 });
  $("camera").textContent = "Camera off";
  const tick = setInterval(() => {
    if (camera === undefined) {
      clearInterval(tick);
      return;
    }
    $("stills").textContent = `${camera.sent} stills sent at ${camera.sampleHz}/s, ${camera.skipped} skipped.`;
  }, 500);
}

function send() {
  const text = $("text").value.trim();
  if (text === "") return;
  log(`You: ${text}`, "agent");
  meter.turnSent();
  conn.sendText(text);
  $("text").value = "";
}

function interrupt() {
  meter.interruptSent();
  conn.interrupt();
}

function download() {
  const body = JSON.stringify(
    {
      at: new Date().toISOString(),
      agent: agentUrl,
      userAgent: navigator.userAgent,
      features: conn?.features ?? [],
      summary: meter.summary(),
      samples: meter.samples(),
      targets: TARGETS,
    },
    null,
    2,
  );
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([body], { type: "application/json" }));
  a.download = `semafore-latency-${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
}

/** Keys held now; their sum is the world action, sent on every change. */
const held = new Set();
const KEYS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

function startWorld() {
  if (conn.world === undefined) {
    $("world-state").textContent = "The agent has no world model.";
    return;
  }
  world = new WorldView($("world"), conn.world);
  conn.onWorldFrame = (frame) => world.show(frame);
  let last = 0;
  const tick = setInterval(() => {
    if (conn.closeReason !== undefined) {
      clearInterval(tick);
      return;
    }
    const f = conn.latestWorldFrame;
    const fps = (world.drawn - last) * 2;
    last = world.drawn;
    $("world-stats").textContent = f
      ? `${conn.world.model} ${conn.world.width}x${conn.world.height} ${conn.world.codec}: frame ${f.seq}, ${fps} fps drawn, ${world.skipped} skipped`
      : "waiting for frames";
  }, 500);
}

function steer() {
  if (conn?.world === undefined) return;
  let dx = 0;
  let dy = 0;
  for (const k of held) {
    dx += KEYS[k][0];
    dy += KEYS[k][1];
  }
  conn.worldAction({ dx, dy });
}

$("world").onkeydown = (e) => {
  if (KEYS[e.key] === undefined || held.has(e.key)) return;
  e.preventDefault();
  held.add(e.key);
  steer();
};
$("world").onkeyup = (e) => {
  if (!held.delete(e.key)) return;
  steer();
};
$("world").onblur = () => {
  if (held.size > 0) {
    held.clear();
    steer();
  }
};
$("world-reset").onclick = () => conn.worldReset({ seed: Math.floor(Math.random() * 1000) });
$("world-pause").onclick = () => ($("world-pause").textContent === "Resume" ? conn.worldResume() : conn.worldPause());

$("connect").onclick = connect;
$("mic").onclick = () => toggleMic().catch((e) => log(`microphone: ${e.message}`));
$("camera").onclick = () => toggleCamera().catch((e) => log(`camera: ${e.message}`));
$("interrupt").onclick = interrupt;
$("send").onclick = send;
$("text").onkeydown = (e) => {
  if (e.key === "Enter") send();
};
$("download").onclick = download;
renderMetrics();
