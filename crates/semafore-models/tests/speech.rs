use semafore_models::{
    FakeSpeech, ModelError, OpenAiSpeech, PcmDecoder, SpeechModel, SpeechRequest,
};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

async fn collect(
    model: &dyn SpeechModel,
    text: &str,
    cancel: CancellationToken,
) -> (Vec<i16>, Result<(), ModelError>) {
    let (tx, mut rx) = mpsc::channel(64);
    let request = SpeechRequest {
        context: None,
        text: text.into(),
        voice: None,
    };
    let fut = model.synthesize(request, tx, cancel);
    let task = tokio::spawn(fut);
    let mut samples = Vec::new();
    while let Some(piece) = rx.recv().await {
        samples.extend(piece);
    }
    (samples, task.await.unwrap())
}

#[test]
fn pcm_decoder_handles_any_byte_split() {
    let samples: Vec<i16> = vec![0, 1, -1, i16::MAX, i16::MIN, 12345, -4321];
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    for split in 0..=bytes.len() {
        let mut d = PcmDecoder::default();
        let mut got = d.feed(&bytes[..split]);
        got.extend(d.feed(&bytes[split..]));
        assert_eq!(got, samples, "split at {split}");
        assert!(!d.has_odd_byte());
    }
    let mut d = PcmDecoder::default();
    for b in &bytes {
        let _ = d.feed(std::slice::from_ref(b));
    }
    assert!(!d.has_odd_byte());
    assert_eq!(d.feed(&[7]), Vec::<i16>::new());
    assert!(d.has_odd_byte());
}

/// Serves one speech request: raw PCM in chunks split mid-sample. Returns the request text.
async fn serve_pcm(chunks: Vec<Vec<u8>>) -> (String, tokio::task::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 65536];
        let mut req = String::new();
        loop {
            let n = sock.read(&mut buf).await.unwrap();
            req.push_str(&String::from_utf8_lossy(&buf[..n]));
            if let Some(h) = req.find("\r\n\r\n") {
                let len: usize = req[..h]
                    .lines()
                    .find_map(|l| {
                        l.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .map(|v| v.trim().parse().unwrap())
                    })
                    .unwrap_or(0);
                if req.len() >= h + 4 + len {
                    break;
                }
            }
        }
        let head =
            "HTTP/1.1 200 OK\r\ncontent-type: audio/pcm\r\ntransfer-encoding: chunked\r\n\r\n";
        sock.write_all(head.as_bytes()).await.unwrap();
        for chunk in chunks {
            tokio::time::sleep(Duration::from_millis(5)).await;
            sock.write_all(format!("{:x}\r\n", chunk.len()).as_bytes())
                .await
                .unwrap();
            sock.write_all(&chunk).await.unwrap();
            sock.write_all(b"\r\n").await.unwrap();
        }
        let _ = sock.write_all(b"0\r\n\r\n").await;
        req
    });
    (format!("http://{addr}/v1"), handle)
}

#[tokio::test]
async fn openai_speech_streams_pcm_split_mid_sample() {
    let samples: Vec<i16> = (0..1000).map(|i| (i * 37 % 2000 - 1000) as i16).collect();
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    let chunks = vec![
        bytes[..301].to_vec(),
        bytes[301..1001].to_vec(),
        bytes[1001..].to_vec(),
    ];
    let (base, server) = serve_pcm(chunks).await;
    let model = OpenAiSpeech::new("tts-1", "alloy", base, Some("sk-test".into())).unwrap();
    assert_eq!(model.format().sample_rate, 24_000);
    let (got, result) = collect(&model, "Hello there.", CancellationToken::new()).await;
    result.unwrap();
    assert_eq!(got, samples);
    let req = server.await.unwrap();
    assert!(req.starts_with("POST /v1/audio/speech"), "{req}");
    assert!(
        req.to_ascii_lowercase()
            .contains("authorization: bearer sk-test")
    );
    let body: serde_json::Value =
        serde_json::from_str(&req[req.find("\r\n\r\n").unwrap() + 4..]).unwrap();
    assert_eq!(
        body,
        serde_json::json!({"model": "tts-1", "input": "Hello there.", "voice": "alloy", "response_format": "pcm"})
    );
    assert!(!format!("{model:?}").contains("sk-test"));
}

#[tokio::test]
async fn openai_speech_reports_a_truncated_sample() {
    let (base, _server) = serve_pcm(vec![vec![1, 2, 3]]).await;
    let model = OpenAiSpeech::new("tts-1", "alloy", base, None).unwrap();
    let (got, result) = collect(&model, "x", CancellationToken::new()).await;
    assert_eq!(got, vec![i16::from_le_bytes([1, 2])]);
    assert!(matches!(result, Err(ModelError::Protocol(_))));
}

#[tokio::test(start_paused = true)]
async fn fake_speech_is_sized_by_text_and_honours_cancel() {
    let model = FakeSpeech {
        delay: Duration::from_millis(10),
        ..FakeSpeech::default()
    };
    let (got, result) = collect(&model, "hello", CancellationToken::new()).await;
    result.unwrap();
    assert_eq!(got.len(), 800); // 5 chars × 10 ms at 16 kHz
    assert_eq!(model.samples_for("hello"), 800);

    let cancel = CancellationToken::new();
    cancel.cancel();
    let (got, result) = collect(&model, "a much longer sentence", cancel).await;
    result.unwrap();
    assert!(got.is_empty());

    let failing = FakeSpeech {
        fail_marker: Some("FAIL".into()),
        ..FakeSpeech::default()
    };
    let (got, result) = collect(&failing, "FAIL", CancellationToken::new()).await;
    assert_eq!(got.len(), 640);
    assert!(result.is_err());
}
