//! WebRTC end to end over localhost UDP: a real str0m client peer (not ICE lite) dials the
//! runtime's `/signal`, then speaks the runtime protocol on the `control` data channel, sends
//! Opus microphone RTP and plays the runtime's spoken Opus RTP. Resident reattach works over
//! WebRTC as over WebSocket (ADR-078).
#![cfg(feature = "webrtc")]

use futures_util::{SinkExt, StreamExt};
use semafore_media::opus::{OpusDecoder, OpusEncoder};
use semafore_media::pcm::AudioFormat;
use semafore_models::{BoxFuture, FakeModel, FakeSpeech, FakeStep};
use semafore_server::webrtc::{CONTROL_CHANNEL, SIGNAL_PATH, WebRtc, WebRtcConfig};
use semafore_server::*;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use str0m::change::SdpAnswer;
use str0m::format::Codec;
use str0m::media::{Direction, Frequency, MediaKind, MediaTime, Mid};
use str0m::net::{Protocol, Receive};
use str0m::{Candidate, Event, Input, Output, Rtc, RtcConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UdpSocket;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::{self, client::IntoClientRequest};

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

const SID: &str = "fedcba9876543210fedcba9876543210";
const MIC: AudioFormat = AudioFormat {
    sample_rate: 48_000,
    channels: 2,
};

/// What the client peer heard.
#[derive(Debug)]
enum Heard {
    Text(String),
    Binary(Vec<u8>),
    /// One Opus RTP packet and when it arrived.
    Audio(Vec<u8>, Instant),
}

enum Say {
    Text(String),
    /// One 20 ms Opus packet on the microphone.
    Audio(Vec<u8>),
}

/// A client peer: the signaling socket plus a task driving its `Rtc` on its own UDP socket.
struct Client {
    signal: Ws,
    say: mpsc::Sender<Say>,
    heard: mpsc::Receiver<Heard>,
}

impl Client {
    async fn send(&mut self, v: Value) {
        self.say.send(Say::Text(v.to_string())).await.unwrap();
    }

    /// The next control frame, skipping audio.
    async fn recv(&mut self) -> Value {
        loop {
            let got = tokio::time::timeout(Duration::from_secs(10), self.heard.recv())
                .await
                .expect("timed out")
                .expect("peer ended");
            match got {
                Heard::Text(t) => return serde_json::from_str(&t).unwrap(),
                Heard::Binary(b) => panic!("unexpected binary control message ({} bytes)", b.len()),
                Heard::Audio(..) => {}
            }
        }
    }

    async fn recv_type(&mut self, kind: &str) -> Value {
        loop {
            let f = self.recv().await;
            if f["type"] == kind {
                return f;
            }
            assert_ne!(f["type"], "runtime.error", "{f}");
        }
    }
}

/// Serves `runtime` with WebRTC on localhost; returns the HTTP address.
async fn start(runtime: Runtime) -> String {
    let webrtc = WebRtc::bind(WebRtcConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        advertised: "127.0.0.1:0".parse().unwrap(),
    })
    .await
    .unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(serve(
        listener,
        Arc::new(runtime.with_webrtc(webrtc)),
        tokio_util::sync::CancellationToken::new(),
    ));
    addr.to_string()
}

/// Dials `/signal`, negotiates, and waits until the control channel is open.
async fn dial(addr: &str, audio: bool, resident: Option<u64>) -> Client {
    let udp = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let local = udp.local_addr().unwrap();
    let mut rtc = RtcConfig::new()
        .clear_codecs()
        .enable_opus(true, false)
        .build(Instant::now());
    rtc.add_local_candidate(Candidate::host(local, "udp").unwrap());
    let mut change = rtc.sdp_api();
    let cid = change.add_channel(CONTROL_CHANNEL.into());
    let mid =
        audio.then(|| change.add_media(MediaKind::Audio, Direction::SendRecv, None, None, None));
    let (offer, pending) = change.apply().unwrap();

    let mut req = format!("ws://{addr}{SIGNAL_PATH}")
        .into_client_request()
        .unwrap();
    if let Some(epoch) = resident {
        req.headers_mut()
            .insert(RESIDENT_SESSION_HEADER, SID.parse().unwrap());
        req.headers_mut()
            .insert(RESIDENT_EPOCH_HEADER, epoch.to_string().parse().unwrap());
    }
    let mut signal = tokio_tungstenite::connect_async(req).await.unwrap().0;
    let offer_msg = json!({"type": "offer", "sdp": offer.to_sdp_string()});
    signal
        .send(tungstenite::Message::Text(offer_msg.to_string().into()))
        .await
        .unwrap();
    let answer = loop {
        match signal.next().await.unwrap().unwrap() {
            tungstenite::Message::Text(t) => {
                break serde_json::from_str::<Value>(t.as_str()).unwrap();
            }
            _ => continue,
        }
    };
    assert_eq!(answer["type"], "answer", "{answer}");
    let sdp = answer["sdp"].as_str().unwrap();
    // ICE lite, one candidate: the advertised one.
    assert!(sdp.contains("a=ice-lite"), "{sdp}");
    assert_eq!(sdp.matches("a=candidate:").count(), 1, "{sdp}");
    let answer = SdpAnswer::from_sdp_string(sdp).unwrap();
    rtc.sdp_api().accept_answer(pending, answer).unwrap();

    let (say, say_rx) = mpsc::channel(256);
    let (heard_tx, mut heard) = mpsc::channel(4096);
    tokio::spawn(drive(rtc, udp, cid, mid, say_rx, heard_tx));
    // The first thing heard is the channel opening (an empty binary marker).
    let first = tokio::time::timeout(Duration::from_secs(10), heard.recv())
        .await
        .expect("control channel did not open")
        .unwrap();
    assert!(matches!(first, Heard::Binary(ref b) if b.is_empty()));
    Client { signal, say, heard }
}

/// Drives the client's `Rtc`: UDP in and out, timers, and what the test says.
async fn drive(
    mut rtc: Rtc,
    udp: UdpSocket,
    cid: str0m::channel::ChannelId,
    mid: Option<Mid>,
    mut say: mpsc::Receiver<Say>,
    heard: mpsc::Sender<Heard>,
) {
    let local = udp.local_addr().unwrap();
    let mut buf = vec![0u8; 2000];
    let mut rtp_time = 0u64;
    let mut open = false;
    loop {
        let timeout = loop {
            match rtc.poll_output() {
                Ok(Output::Timeout(t)) => break t,
                Ok(Output::Transmit(t)) => {
                    let _ = udp.send_to(&t.contents, t.destination).await;
                }
                Ok(Output::Event(e)) => {
                    let h = match e {
                        Event::ChannelOpen(id, _) if id == cid => {
                            open = true;
                            Some(Heard::Binary(Vec::new()))
                        }
                        Event::ChannelData(d) if d.binary => Some(Heard::Binary(d.data)),
                        Event::ChannelData(d) => {
                            Some(Heard::Text(String::from_utf8(d.data).unwrap()))
                        }
                        Event::MediaData(m) => {
                            assert_eq!(m.params.spec().codec, Codec::Opus);
                            Some(Heard::Audio(m.data.to_vec(), Instant::now()))
                        }
                        _ => None,
                    };
                    if let Some(h) = h
                        && heard.send(h).await.is_err()
                    {
                        return;
                    }
                }
                Err(_) => return,
            }
        };
        if !rtc.is_alive() {
            return;
        }
        let wait = timeout.saturating_duration_since(Instant::now());
        tokio::select! {
            got = udp.recv_from(&mut buf) => {
                let Ok((n, source)) = got else { return };
                let input = Input::Receive(Instant::now(), Receive {
                    proto: Protocol::Udp,
                    source,
                    destination: local,
                    contents: buf[..n].try_into().unwrap(),
                });
                if rtc.handle_input(input).is_err() {
                    return;
                }
            }
            s = say.recv(), if open => match s {
                Some(Say::Text(t)) => {
                    let mut ch = rtc.channel(cid).unwrap();
                    assert!(ch.write(false, t.as_bytes()).unwrap());
                }
                Some(Say::Audio(opus)) => {
                    let mid = mid.expect("audio needs an audio section");
                    let writer = rtc.writer(mid).unwrap();
                    let pt = writer.payload_params().find(|p| p.spec().codec == Codec::Opus).unwrap().pt();
                    let time = MediaTime::new(rtp_time, Frequency::FORTY_EIGHT_KHZ);
                    writer.write(pt, Instant::now(), time, opus).unwrap();
                    rtp_time += 960;
                }
                None => {
                    rtc.disconnect();
                    return;
                }
            },
            () = tokio::time::sleep(wait) => {
                if rtc.handle_input(Input::Timeout(Instant::now())).is_err() {
                    return;
                }
            }
        }
    }
}

fn hello(optional: &[&str]) -> Value {
    json!({"v": "1.0", "type": "runtime.hello", "payload": {"versions": ["1.0"],
        "required": ["text.control"], "optional": optional}})
}

fn frame(welcome: &Value, kind: &str, payload: Value, command: Option<&str>) -> Value {
    let mut f = json!({"v": "1.0", "type": kind, "session_id": welcome["session_id"],
        "attachment_epoch": welcome["attachment_epoch"], "payload": payload});
    if let Some(id) = command {
        f["command_window"] = welcome["payload"]["command_window"]["id"].clone();
        f["command_id"] = json!(id);
    }
    f
}

fn say(welcome: &Value, seq: u64, text: &str) -> Value {
    frame(
        welcome,
        "observation.submit",
        json!({"track_id": "user", "track_seq": seq, "captured_at": seq,
            "data": {"kind": "text", "text": text}}),
        None,
    )
}

/// Collects `output.delta` text until `output.completed`.
async fn reply(client: &mut Client) -> String {
    let mut text = String::new();
    loop {
        let f = client.recv().await;
        match f["type"].as_str().unwrap() {
            "output.delta" => text.push_str(f["payload"]["text"].as_str().unwrap()),
            "output.completed" => return text,
            "runtime.error" => panic!("{f}"),
            _ => {}
        }
    }
}

#[tokio::test]
async fn the_runtime_protocol_runs_on_the_control_data_channel() {
    let addr = start(Runtime::new(
        Arc::new(FakeModel::echo(0)),
        Arc::new(NoHooks),
    ))
    .await;
    let mut client = dial(&addr, false, None).await;
    client.send(hello(&["task.status"])).await;
    let welcome = client.recv().await;
    assert_eq!(welcome["type"], "runtime.welcome", "{welcome}");
    client.send(say(&welcome, 1, "hello over webrtc")).await;
    assert!(reply(&mut client).await.contains("hello over webrtc"));

    // A frame that is not JSON gets the same typed error as on WebSocket.
    client
        .say
        .send(Say::Text("{not json".into()))
        .await
        .unwrap();
    let err = client.recv_type_error().await;
    assert_eq!(err["payload"]["code"], "invalid_frame");
}

impl Client {
    async fn recv_type_error(&mut self) -> Value {
        loop {
            let f = self.recv().await;
            if f["type"] == "runtime.error" {
                return f;
            }
        }
    }
}

#[tokio::test]
async fn a_bad_offer_or_a_late_hello_is_refused() {
    let addr = start(Runtime::new(
        Arc::new(FakeModel::echo(0)),
        Arc::new(NoHooks),
    ))
    .await;
    let mut signal = tokio_tungstenite::connect_async(format!("ws://{addr}{SIGNAL_PATH}"))
        .await
        .unwrap()
        .0;
    let bad = json!({"type": "offer", "sdp": "v=0 nonsense"});
    signal
        .send(tungstenite::Message::Text(bad.to_string().into()))
        .await
        .unwrap();
    let msg = signal.next().await.unwrap().unwrap();
    let v: Value = serde_json::from_str(msg.to_text().unwrap()).unwrap();
    assert_eq!(v["type"], "error", "{v}");
    assert!(matches!(
        signal.next().await,
        Some(Ok(tungstenite::Message::Close(Some(f)))) if f.reason == "offer_refused"
    ));

    // Something other than runtime.hello first on the control channel ends the attachment.
    let mut client = dial(&addr, false, None).await;
    client.send(json!({"type": "observation.submit"})).await;
    let err = client.recv().await;
    assert_eq!(err["payload"]["code"], "invalid_frame", "{err}");
    let closed = tokio::time::timeout(Duration::from_secs(5), client.signal.next())
        .await
        .expect("signaling should close");
    assert!(
        matches!(closed, Some(Ok(tungstenite::Message::Close(Some(ref f)))) if f.reason == "hello_required"),
        "{closed:?}"
    );
}

#[tokio::test]
async fn spoken_output_is_opus_rtp_paced_in_real_time() {
    let model = FakeModel::new(vec![vec![FakeStep::Text {
        text: "One two three four five six seven eight.".into(),
        delay_ms: 5,
    }]]);
    let speech = FakeSpeech {
        ms_per_char: 30,
        ..FakeSpeech::default()
    };
    let spoken = speech.samples_for("One two three four five six seven eight.");
    let runtime =
        Runtime::new(Arc::new(model), Arc::new(NoHooks)).with_speech(Arc::new(speech.clone()));
    let addr = start(runtime).await;
    let mut client = dial(&addr, true, None).await;
    client.send(hello(&["audio.output", "audio.opus"])).await;
    let welcome = client.recv().await;
    let format = &welcome["payload"]["audio_output"];
    assert_eq!(format["codec"], "opus", "{welcome}");
    client.send(say(&welcome, 1, "speak")).await;

    // Every packet decodes; none arrive as binary control messages.
    let rate = format["sample_rate"].as_u64().unwrap() as u32;
    let mut decoder = OpusDecoder::new(AudioFormat {
        sample_rate: rate,
        channels: 1,
    })
    .unwrap();
    let (mut samples, mut first, mut last) = (0usize, None, None);
    let mut completed = false;
    loop {
        let got = tokio::time::timeout(Duration::from_millis(1500), client.heard.recv()).await;
        match got {
            Ok(Some(Heard::Audio(packet, at))) => {
                samples += decoder.decode(&packet).unwrap().samples().len();
                first.get_or_insert(at);
                last = Some(at);
            }
            Ok(Some(Heard::Text(t))) => {
                let v: Value = serde_json::from_str(&t).unwrap();
                completed |= v["type"] == "output.completed";
            }
            Ok(Some(Heard::Binary(_))) => panic!("output audio must go as RTP"),
            Ok(None) | Err(_) => break,
        }
    }
    assert!(completed);
    let audio = Duration::from_secs_f64(samples as f64 / f64::from(rate));
    // All of it arrives (Opus pads the last frame).
    let expected = spoken * rate as usize / speech.sample_rate as usize;
    assert!(
        samples >= expected,
        "{samples} samples, expected {expected}"
    );
    // Paced: the packets span about as long as the audio they carry, not a burst.
    let span = last.unwrap() - first.unwrap();
    assert!(
        span + Duration::from_millis(200) >= audio,
        "{audio:?} of audio arrived in {span:?}"
    );
}

/// Records what each utterance was heard as.
#[derive(Default)]
struct Transcriber {
    spans: Mutex<Vec<(u64, u64)>>,
}

impl AgentHooks for Transcriber {
    fn transcribe(
        &self,
        utterance: Utterance,
        _session: SessionHandle,
    ) -> BoxFuture<Result<Option<String>, String>> {
        self.spans
            .lock()
            .unwrap()
            .push((utterance.start_us, utterance.end_us));
        Box::pin(async { Ok(Some("heard you".to_owned())) })
    }
}

fn pcm(tone: bool, index: usize) -> Vec<i16> {
    let frames = MIC.sample_rate as usize / 50;
    (0..frames)
        .flat_map(|i| {
            let t = (index * frames + i) as f32 / MIC.sample_rate as f32;
            let v = if tone {
                (0.4 * (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 32767.0) as i16
            } else {
                0
            };
            [v, v]
        })
        .collect()
}

#[tokio::test]
async fn microphone_rtp_feeds_the_open_opus_track() {
    let hooks = Arc::new(Transcriber::default());
    let addr = start(Runtime::new(Arc::new(FakeModel::echo(1)), hooks.clone())).await;
    let mut client = dial(&addr, true, None).await;
    client.send(hello(&["audio.input", "audio.opus"])).await;
    let welcome = client.recv().await;
    let open = json!({"track_id": "mic", "binary_id": 7, "codec": "opus",
        "sample_rate": 48_000, "channels": 2});
    client
        .send(frame(&welcome, "track.open", open, Some("open")))
        .await;
    let ack = client.recv_type("command.ack").await;
    assert_eq!(ack["payload"]["result"]["status"], "opened", "{ack}");

    // 0.4 s silence, 0.8 s tone, 1 s silence, sent in real time.
    let mut enc = OpusEncoder::new(MIC, 20).unwrap();
    let mut tick = tokio::time::interval(Duration::from_millis(20));
    for i in 0..110 {
        tick.tick().await;
        let packets = enc.push(&pcm((20..60).contains(&i), i)).unwrap();
        client
            .say
            .send(Say::Audio(packets[0].clone()))
            .await
            .unwrap();
    }
    assert!(reply(&mut client).await.contains("heard you"));
    let spans = hooks.spans.lock().unwrap().clone();
    assert_eq!(spans.len(), 1, "{spans:?}");
    let (start, end) = spans[0];
    assert!((340_000..=480_000).contains(&start), "start {start}");
    assert!((1_140_000..=1_280_000).contains(&end), "end {end}");
}

async fn lifecycle(addr: &str, action: &str, epoch: u64) -> u16 {
    let body = json!({"action": action, "session_id": SID, "attachment_epoch": epoch}).to_string();
    let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST {RESIDENT_CONTROL_PATH} HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\n\
         content-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    sock.write_all(req.as_bytes()).await.unwrap();
    let mut buf = String::new();
    sock.read_to_string(&mut buf).await.unwrap();
    buf[9..12].parse().unwrap()
}

#[tokio::test]
async fn a_resident_session_reattaches_on_a_new_peer_and_replays() {
    let addr = start(Runtime::new(
        Arc::new(FakeModel::echo(0)),
        Arc::new(NoHooks),
    ))
    .await;
    assert_eq!(lifecycle(&addr, "start", 1).await, 200);
    let mut first = dial(&addr, false, Some(1)).await;
    first.send(hello(&["resident.reattach"])).await;
    let welcome = first.recv().await;
    assert_eq!(welcome["attachment_epoch"], 1);
    first.send(say(&welcome, 1, "before")).await;
    reply(&mut first).await;
    let cursor = welcome["server_seq"].as_u64().unwrap();

    // The signaling socket closes: the transport is lost and the session parks.
    first.signal.close(None).await.unwrap();
    drop(first);
    assert_eq!(lifecycle(&addr, "detach", 1).await, 200);
    assert_eq!(lifecycle(&addr, "reattach", 2).await, 200);

    let mut second = dial(&addr, false, Some(2)).await;
    second.send(hello(&["resident.reattach"])).await;
    let welcome = second.recv().await;
    assert_eq!(welcome["type"], "runtime.welcome", "{welcome}");
    assert_eq!(welcome["attachment_epoch"], 2);
    assert_eq!(welcome["session_id"], SID);
    let replay = frame(
        &welcome,
        "runtime.replay",
        json!({"after_server_seq": cursor}),
        Some("rp"),
    );
    second.send(replay).await;
    let mut replayed = Vec::new();
    let result = loop {
        let f = second.recv().await;
        if f["type"] == "command.ack" && f["reply_to"] == "rp" {
            break f["payload"]["result"].clone();
        }
        replayed.push(f);
    };
    assert_eq!(result["status"], "replayed", "{result}");
    assert!(replayed.iter().any(|f| f["type"] == "output.completed"));
    assert!(replayed.iter().all(|f| f["attachment_epoch"] == 2));
    assert_eq!(lifecycle(&addr, "end", 2).await, 200);
}

#[tokio::test]
async fn an_interrupt_drops_spoken_audio_still_queued() {
    let text = "This reply is long enough to queue several seconds of audio ahead of playback.";
    let model = FakeModel::new(vec![vec![FakeStep::Text {
        text: text.into(),
        delay_ms: 5,
    }]]);
    let speech = FakeSpeech {
        ms_per_char: 60,
        ..FakeSpeech::default()
    };
    let runtime = Runtime::new(Arc::new(model), Arc::new(NoHooks)).with_speech(Arc::new(speech));
    let addr = start(runtime).await;
    let mut client = dial(&addr, true, None).await;
    client.send(hello(&["audio.output", "audio.opus"])).await;
    let welcome = client.recv().await;
    client.send(say(&welcome, 1, "speak")).await;

    // Listen for half a second of playback, then interrupt.
    let mut generation = None;
    let mut packets = 0;
    let listen = Instant::now();
    while listen.elapsed() < Duration::from_millis(500) {
        let Ok(Some(heard)) =
            tokio::time::timeout(Duration::from_millis(500), client.heard.recv()).await
        else {
            break;
        };
        match heard {
            Heard::Audio(..) => packets += 1,
            Heard::Text(t) => {
                let v: Value = serde_json::from_str(&t).unwrap();
                if v["type"] == "output.delta" {
                    generation = v["payload"]["generation"].as_u64();
                }
            }
            Heard::Binary(_) => panic!("output audio must go as RTP"),
        }
    }
    assert!(packets > 5, "{packets} packets before the interrupt");
    let interrupt = frame(
        &welcome,
        "interaction.interrupt",
        json!({"generation": generation.unwrap()}),
        Some("stop"),
    );
    client.send(interrupt).await;
    client.recv_type("output.invalidated").await;

    // What was queued for the wire is dropped: only packets already in flight still arrive.
    let after = Instant::now();
    let mut late = 0;
    while let Ok(Some(h)) =
        tokio::time::timeout(Duration::from_millis(700), client.heard.recv()).await
    {
        if matches!(h, Heard::Audio(..)) && after.elapsed() > Duration::from_millis(150) {
            late += 1;
        }
    }
    assert_eq!(late, 0, "{late} packets played after the interrupt");
}
