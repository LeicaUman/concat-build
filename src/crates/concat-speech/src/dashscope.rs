// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah

//! Bailian's recogniser: speech heard on the other side of the network.
//!
//! The models on this machine are good, free, and hear what they were trained
//! on. What none of them does is hear everything - a clip in a language no
//! downloaded model knows is a clip with no captions at all. DashScope's
//! `qwen-audio-3.0-asr-flash` hears it in one request and times every word,
//! which is the shape [`crate::words::Word`] already holds, so the captions
//! are made here exactly as they are from whisper's.
//!
//! Three things in this file are not obvious from the API's own description,
//! and each of them was learned by asking the service:
//!
//! 1. **The two shapes.** The audio travels as a message either way, but
//!    `qwen-audio-3.x-asr-*` wants the format spelled out in `parameters` and
//!    `qwen3-asr-*` refuses it - the latter answers `UNSUPPORTED_FORMAT,
//!    format is empty` to the first shape and `400` to the second. [`Shape`]
//!    is that difference, and a refusal on one is retried as the other before
//!    it is reported, so a model released after this build has a fair chance.
//! 2. **The limit.** One request reads at most 300 seconds - the service says
//!    so: `AUDIO_DURATION_TOO_LONG ... over service process (300s)`. [`CHUNK`]
//!    is shorter than that on purpose; each chunk's words are shifted onto the
//!    clip's own clock before they are joined.
//! 3. **The one sentence.** The service returns a single `sentence` holding
//!    every word of the request, whatever the clip's own pauses. Lines are
//!    made here, by [`crate::words::captions`], from the words alone.
//!
//! Nothing here runs unless the user has asked for it and given a key: a key
//! is a network request with their audio in it, and this file is where that
//! happens.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use concat_core::Halt;
use serde::Deserialize;

use crate::words::Word;

/// The prefix a model id carries when the cloud reads it: `dashscope:<model>`,
/// so a setting holds one string whatever the engine, and the id says which.
pub const SCHEME: &str = "dashscope:";

/// Where requests go unless the settings say otherwise. The Beijing region:
/// the three regions' keys are not interchangeable, and this is the one whose
/// sign-up a Chinese-language install is pointed at.
pub const DEFAULT_BASE: &str = "https://dashscope.aliyuncs.com";

/// The model this build recommends: word times, one request, five minutes.
pub const DEFAULT_MODEL: &str = "qwen-audio-3.0-asr-flash";

/// The most one request may carry, as the service states it.
pub const MOST: f64 = 300.0;

/// What one request carries here: under [`MOST`] by a minute, because the
/// encoder's seconds and the service's differ by a frame or two at the edges,
/// and a request refused for length is a run that failed for nothing.
pub const CHUNK: f64 = 240.0;

/// The rate the audio is sent at: what [`crate::transcribe::read_16k`] decodes
/// to, and what the service reads at 1x. Sending it larger would be bytes
/// spent on nothing.
pub const RATE: u32 = 16_000;

/// Whether `id` names a model the cloud reads.
pub fn reads(id: &str) -> bool {
    id.starts_with(SCHEME)
}

/// The model `id` names, with the scheme taken off. Anything unexpected falls
/// back to [`DEFAULT_MODEL`] rather than to a request that cannot work.
pub fn model_of(id: &str) -> &str {
    match id.strip_prefix(SCHEME) {
        Some(model) if !model.is_empty() => model,
        _ => DEFAULT_MODEL,
    }
}

/// Which request a model takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shape {
    /// The audio as a message, with `parameters.format` said: the
    /// `qwen-audio-3.x-asr` family.
    Spelled,
    /// The audio as a message and nothing else: `qwen3-asr`, and anything a
    /// later release adds beside it.
    Plain,
}

/// The shape `model` is known to take.
///
/// The names are the only thing a build can go on before it asks, so this is
/// a guess with a good record rather than a rule: [`Engine::recognise`] tries
/// the other shape when this one is refused, which is what makes a model
/// nobody has heard of yet usable instead of broken.
pub fn shape_of(model: &str) -> Shape {
    if model.starts_with("qwen3-asr") {
        Shape::Plain
    } else {
        Shape::Spelled
    }
}

/// The speech models the service lists that this build can ask, by id.
///
/// `/compatible-mode/v1/models` answers with everything the account may call -
/// a hundred and ninety-five names on the account this was written against,
/// most of them text models. What is kept is the ones whose ids say speech,
/// because that is all a transcriber or a voice can use: the list is the
/// service's, the filter is this build's.
pub fn models(base: &str, key: &str) -> Result<Vec<String>, String> {
    let url = format!("{}/compatible-mode/v1/models", base.trim_end_matches('/'));
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout(Duration::from_secs(30))
        .build();
    let answer = agent
        .get(&url)
        .set("Authorization", &format!("Bearer {key}"))
        .call();
    let text = match answer {
        Ok(response) => response.into_string().unwrap_or_default(),
        Err(ureq::Error::Status(status, response)) => {
            let body = response.into_string().unwrap_or_default();
            return Err(match status {
                401 | 403 => "the key was refused - check it in Model Service".to_owned(),
                _ => format!("{status} {}", code_of(&body)),
            });
        }
        Err(ureq::Error::Transport(transport)) => {
            return Err(format!("the service was unreachable: {transport}"))
        }
    };
    let listed: Listed =
        serde_json::from_str(&text).map_err(|error| format!("unreadable list: {error}"))?;
    let mut speech: Vec<String> = listed
        .data
        .into_iter()
        .map(|model| model.id)
        .filter(|id| is_speech(id))
        .collect();
    speech.sort();
    speech.dedup();
    if speech.is_empty() {
        return Err("the service listed no speech models".to_owned());
    }
    Ok(speech)
}

/// The `/models` answer: what this build reads of it.
#[derive(Deserialize)]
struct Listed {
    #[serde(default)]
    data: Vec<ListedModel>,
}

/// One model in that answer.
#[derive(Deserialize)]
struct ListedModel {
    #[serde(default)]
    id: String,
}

/// Whether `id` names something that hears or speaks: the only two things a
/// recogniser and a voice can be.
fn is_speech(id: &str) -> bool {
    let id = id.to_ascii_lowercase();
    ["asr", "tts", "speech", "paraformer", "cosyvoice"]
        .iter()
        .any(|word| id.contains(word))
}

/// The voices `qwen3-tts-flash` reads in, as the service names them. Every one
/// was asked to speak before it was written here: a name the service refuses
/// would be a row that fails when it is used, which is worse than a shorter
/// list.
///
/// Cloning is not here on purpose: its synthesis is not on this API (three HTTP
/// paths answer `url error`), and a feature that needs a WebSocket to say a
/// sentence is not worth the connection for what a stock voice already does.
pub const CLOUD_VOICES: &[&str] = &[
    "Cherry", "Serena", "Ethan", "Chelsie", "Dylan", "Jada", "Sunny", "Nofish", "Neil",
];

/// Whether `id` names a voice the cloud speaks in.
pub fn speaks(id: &str) -> bool {
    id.starts_with(SCHEME)
}

/// `text` read in `voice` by `model`, as the WAV the service made.
///
/// The service answers with a link to the file rather than the file itself,
/// so this is two requests: one to ask, one to fetch what it pointed at. The
/// link is good for hours but is not kept anywhere - what the caller writes
/// down is the audio.
pub fn speak(
    base: &str,
    key: &str,
    model: &str,
    voice: &str,
    text: &str,
) -> Result<Vec<u8>, String> {
    let url = format!(
        "{}/api/v1/services/aigc/multimodal-generation/generation",
        base.trim_end_matches('/')
    );
    let body = serde_json::json!({
        "model": model,
        "input": { "text": text, "voice": voice },
    })
    .to_string();
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout(Duration::from_secs(180))
        .build();
    let answer = agent
        .post(&url)
        .set("Authorization", &format!("Bearer {key}"))
        .set("Content-Type", "application/json")
        .send_string(&body);
    let text_answer = match answer {
        Ok(response) => response.into_string().unwrap_or_default(),
        Err(ureq::Error::Status(status, response)) => {
            let body = response.into_string().unwrap_or_default();
            return Err(match status {
                401 | 403 => "the key was refused - check it in Model Service".to_owned(),
                _ => format!("{status} {}", code_of(&body)),
            });
        }
        Err(ureq::Error::Transport(transport)) => {
            return Err(format!("the speech service was unreachable: {transport}"))
        }
    };
    let spoken: Spoken = serde_json::from_str(&text_answer)
        .map_err(|error| format!("unreadable answer: {error}"))?;
    let link = spoken
        .output
        .and_then(|output| output.audio)
        .map(|audio| audio.url)
        .filter(|url| !url.is_empty())
        .ok_or_else(|| "the answer carried no audio".to_owned())?;
    let fetched = agent.get(&link).call();
    let mut bytes: Vec<u8> = Vec::new();
    match fetched {
        Ok(mut response) => {
            use std::io::Read as _;
            response
                .into_reader()
                .read_to_end(&mut bytes)
                .map_err(|error| format!("could not read the audio: {error}"))?;
        }
        Err(error) => return Err(format!("could not fetch the audio: {error}")),
    }
    if bytes.len() < 44 {
        return Err("the service returned no audio".to_owned());
    }
    Ok(bytes)
}

/// What `/generation` says when asked to speak.
#[derive(Deserialize)]
struct Spoken {
    #[serde(default)]
    output: Option<SpokenOutput>,
}

/// The part of that answer this build reads.
#[derive(Deserialize)]
struct SpokenOutput {
    #[serde(default)]
    audio: Option<SpokenAudio>,
}

/// Where the audio is.
#[derive(Deserialize)]
struct SpokenAudio {
    #[serde(default)]
    url: String,
}

/// How many seconds of sound a WAV holds, from its own header: the data chunk
/// over the byte rate, which is what the caller reports beside the file.
pub fn wav_seconds(bytes: &[u8]) -> f64 {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" {
        return 0.0;
    }
    let mut at = 12usize;
    let mut rate = 0u32;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let size = u32::from_le_bytes([
            bytes[at + 4],
            bytes[at + 5],
            bytes[at + 6],
            bytes[at + 7],
        ]) as usize;
        if id == b"fmt " && at + 16 <= bytes.len() {
            rate = u32::from_le_bytes([
                bytes[at + 12],
                bytes[at + 13],
                bytes[at + 14],
                bytes[at + 15],
            ]);
        }
        if id == b"data" {
            let body = size.min(bytes.len().saturating_sub(at + 8));
            if rate == 0 {
                return 0.0;
            }
            return body as f64 / f64::from(rate);
        }
        at = at + 8 + size + (size & 1);
    }
    0.0
}

/// What to ask for: where, with which key, and which model.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Origin and path prefix, e.g. [`DEFAULT_BASE`]; a trailing slash is
    /// allowed and dropped.
    pub base: String,
    /// The `sk-` key, in the clear: it is the caller's business to keep it out
    /// of files, and this type never writes it anywhere.
    pub key: String,
    /// [`DEFAULT_MODEL`], or another the service lists.
    pub model: String,
}

impl Settings {
    /// The address one request goes to.
    pub fn url(&self) -> String {
        format!(
            "{}/api/v1/services/aigc/multimodal-generation/generation",
            self.base.trim_end_matches('/')
        )
    }
}

/// The recogniser: one request per chunk, words out.
pub struct Engine {
    settings: Settings,
}

impl Engine {
    /// An engine that will read with `settings`.
    pub fn new(settings: Settings) -> Self {
        Self { settings }
    }

    /// The words in `pcm16k` (16 kHz mono), timed from its start.
    ///
    /// `progress` is told the seconds read so far, after each chunk; `cancel`
    /// stops the run between chunks, never mid-request - a request already
    /// paid for may as well be read.
    pub fn recognise(
        &self,
        pcm16k: &[f32],
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(f64),
    ) -> Result<Vec<Word>, Halt> {
        if pcm16k.is_empty() {
            return Ok(Vec::new());
        }
        let chunk = (CHUNK * f64::from(RATE)) as usize;
        let mut words: Vec<Word> = Vec::new();
        let mut at = 0usize;
        while at < pcm16k.len() {
            if cancel.load(Ordering::Relaxed) {
                return Err(Halt::Cancelled);
            }
            let end = (at + chunk).min(pcm16k.len());
            let offset = at as f64 / f64::from(RATE);
            let mut heard = self.one(&pcm16k[at..end], offset)?;
            words.append(&mut heard);
            at = end;
            progress(at as f64 / f64::from(RATE));
        }
        Ok(words)
    }

    /// One request: `pcm` read, its words moved `offset` seconds along.
    fn one(&self, pcm: &[f32], offset: f64) -> Result<Vec<Word>, Halt> {
        let audio = BASE64.encode(wav(pcm));
        let first = shape_of(&self.settings.model);
        let other = match first {
            Shape::Spelled => Shape::Plain,
            Shape::Plain => Shape::Spelled,
        };
        match self.ask(first, &audio) {
            Ok(words) => Ok(moved(words, offset)),
            Err(Refusal::Shape(error)) => {
                // The shape this build expected is not the one this model
                // takes. Asking again costs one request; reporting it costs
                // the user a run and this build a model it could have read.
                log::info!(
                    "dashscope: {} refused shape {:?} ({error}), asking again as {:?}",
                    self.settings.model,
                    first,
                    other
                );
                match self.ask(other, &audio) {
                    Ok(words) => Ok(moved(words, offset)),
                    Err(second) => Err(second.into_halt(&self.settings.model)),
                }
            }
            Err(other) => Err(other.into_halt(&self.settings.model)),
        }
    }

    /// One request, as `shape` says.
    fn ask(&self, shape: Shape, audio: &str) -> Result<Vec<Word>, Refusal> {
        let body = body(&self.settings.model, audio, shape);
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(15))
            .timeout(Duration::from_secs(180))
            .build();
        let answer = agent
            .post(&self.settings.url())
            .set("Authorization", &format!("Bearer {}", self.settings.key))
            .set("Content-Type", "application/json")
            .send_string(&body);
        let (status, text) = match answer {
            Ok(response) => (response.status(), response.into_string().unwrap_or_default()),
            Err(ureq::Error::Status(status, response)) => {
                (status, response.into_string().unwrap_or_default())
            }
            Err(ureq::Error::Transport(transport)) => {
                return Err(Refusal::Transport(transport.to_string()))
            }
        };
        if status != 200 {
            return Err(Refusal::of(status, &text));
        }
        parse(&text).map_err(Refusal::Body)
    }
}

/// What went wrong in one request, before it is a sentence for the user.
enum Refusal {
    /// The service refused this shape: worth asking the other way.
    Shape(String),
    /// The key, the address or the account: asking again will not help.
    Credential(String),
    /// Too long, though [`CHUNK`] is meant to make that impossible.
    TooLong(String),
    /// The network, not the service.
    Transport(String),
    /// A 200 this build cannot read: a shape released after it.
    Body(String),
}

impl Refusal {
    /// Reads a non-200 answer's code, which is the only part worth acting on.
    fn of(status: u16, text: &str) -> Self {
        let code = code_of(text);
        match (status, code.as_str()) {
            (400, "UNSUPPORTED_FORMAT") | (400, "InvalidParameter") => {
                Self::Shape(code.to_owned())
            }
            (401, _) | (403, _) => Self::Credential(format!("{status} {code}")),
            (400, "AUDIO_DURATION_TOO_LONG") => Self::TooLong(code.to_owned()),
            _ => Self::Body(format!("{status} {code}")),
        }
    }

    /// The refusal as the run's error: what happened, and what to do about it.
    fn into_halt(self, model: &str) -> Halt {
        match self {
            Self::Shape(code) => format!(
                "{model} refused both request shapes ({code}) - it may have changed; \
                 choose another model in Settings > Transcriber"
            )
            .into(),
            Self::Credential(code) => format!(
                "the speech service refused the key ({code}) - check the key in \
                 Settings > Transcriber"
            )
            .into(),
            Self::TooLong(code) => format!(
                "the speech service refused the length ({code}) - this is a bug: \
                 chunks are cut at {CHUNK} seconds"
            )
            .into(),
            Self::Transport(error) => format!("the speech service was unreachable: {error}").into(),
            Self::Body(error) => format!("the speech service answered oddly: {error}").into(),
        }
    }
}

/// The `code` of a refusal, or the status text when there is none.
fn code_of(text: &str) -> String {
    #[derive(Deserialize)]
    struct Refused {
        #[serde(default)]
        code: String,
    }
    serde_json::from_str::<Refused>(text)
        .map(|refused| refused.code)
        .unwrap_or_default()
}

/// The request body for `model`, carrying `audio` (base64) as `shape` says.
pub fn body(model: &str, audio: &str, shape: Shape) -> String {
    let audio = format!("data:audio/wav;base64,{audio}");
    let mut request = serde_json::json!({
        "model": model,
        "input": { "messages": [ { "role": "user", "content": [ { "audio": audio } ] } ] },
    });
    if shape == Shape::Spelled {
        request["parameters"] = serde_json::json!({ "format": "wav" });
    }
    request.to_string()
}

/// One `sentence` of an answer, and its words.
#[derive(Deserialize)]
struct Answer {
    #[serde(default)]
    output: Output,
}

/// The part of an answer this build reads.
#[derive(Deserialize, Default)]
struct Output {
    #[serde(default)]
    sentence: Option<Sentence>,
}

/// What was heard: the words, each timed in milliseconds.
#[derive(Deserialize)]
struct Sentence {
    #[serde(default)]
    words: Vec<Heard>,
}

/// One word as the service times it.
#[derive(Deserialize)]
struct Heard {
    #[serde(default)]
    text: String,
    #[serde(default)]
    punctuation: String,
    #[serde(default)]
    begin_time: i64,
    #[serde(default)]
    end_time: i64,
}

/// The words in an answer, in seconds, without the ones that are only
/// punctuation.
fn parse(text: &str) -> Result<Vec<Word>, String> {
    let answer: Answer =
        serde_json::from_str(text).map_err(|error| format!("unreadable answer: {error}"))?;
    let sentence = answer
        .output
        .sentence
        .ok_or_else(|| "the answer carried no words".to_owned())?;
    let words = sentence
        .words
        .into_iter()
        .filter_map(|heard| {
            let mut text = heard.text.trim().to_owned();
            let punctuation = heard.punctuation.trim();
            if !punctuation.is_empty() {
                text.push_str(punctuation);
            }
            if text.is_empty() {
                return None;
            }
            let start = heard.begin_time as f64 / 1000.0;
            let end = heard.end_time as f64 / 1000.0;
            Some(Word {
                start,
                end: end.max(start),
                text,
                confidence: 1.0,
                keyword: false,
            })
        })
        .collect::<Vec<_>>();
    if words.is_empty() {
        return Err("the answer carried no words".to_owned());
    }
    Ok(words)
}

/// `words` moved `offset` seconds along: what one chunk heard, on the clip's
/// clock rather than its own.
fn moved(mut words: Vec<Word>, offset: f64) -> Vec<Word> {
    if offset == 0.0 {
        return words;
    }
    for word in &mut words {
        word.start += offset;
        word.end += offset;
    }
    words
}

/// `pcm` as a WAV file's bytes: 16-bit mono at [`RATE`], which is what the
/// service reads without resampling.
pub fn wav(pcm: &[f32]) -> Vec<u8> {
    let data = pcm.len() * 2;
    let mut out = Vec::with_capacity(44 + data);
    let block = u32::from(RATE) * 2;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&RATE.to_le_bytes());
    out.extend_from_slice(&block.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data as u32).to_le_bytes());
    for sample in pcm {
        let clamped = sample.clamp(-1.0, 1.0);
        let scaled = (clamped * 32_767.0).round() as i16;
        out.extend_from_slice(&scaled.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wav_holds_every_sample() {
        let pcm = vec![0.0f32; 1_600];
        let bytes = wav(&pcm);
        assert_eq!(bytes.len(), 44 + 3_200);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[36..40], b"data");
        let rate = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        assert_eq!(rate, RATE);
    }

    #[test]
    fn the_scheme_tells_a_cloud_model_from_a_downloaded_one() {
        assert!(reads("dashscope:qwen-audio-3.0-asr-flash"));
        assert!(!reads("base.en"));
        assert_eq!(model_of("dashscope:qwen3-asr-flash"), "qwen3-asr-flash");
        assert_eq!(model_of("dashscope:"), DEFAULT_MODEL);
        assert_eq!(model_of("base"), DEFAULT_MODEL);
    }

    #[test]
    fn the_shape_follows_the_family() {
        assert_eq!(shape_of("qwen-audio-3.0-asr-flash"), Shape::Spelled);
        assert_eq!(shape_of("qwen3-asr-flash"), Shape::Plain);
    }

    #[test]
    fn only_the_spelled_shape_says_the_format() {
        let spelled = body("m", "AAAA", Shape::Spelled);
        assert!(spelled.contains("\"format\":\"wav\""));
        let plain = body("m", "AAAA", Shape::Plain);
        assert!(!plain.contains("format"));
        assert!(plain.contains("data:audio/wav;base64,AAAA"));
    }

    #[test]
    fn an_answer_becomes_words_in_seconds() {
        let text = r#"{"output":{"sentence":{"begin_time":200,"end_time":680,
            "text":"today","words":[
                {"text":"today","punctuation":"","begin_time":200,"end_time":680},
                {"text":"we","punctuation":",","begin_time":680,"end_time":900},
                {"text":"","punctuation":"","begin_time":900,"end_time":900}
            ]}}}"#;
        let words = parse(text).expect("words");
        assert_eq!(words.len(), 2);
        assert!((words[0].start - 0.2).abs() < 1e-9);
        assert!((words[1].end - 0.9).abs() < 1e-9);
        // A word keeps the punctuation that follows it, the way whisper's do.
        assert_eq!(words[1].text, "we,");
    }

    #[test]
    fn an_answer_without_words_is_an_error() {
        assert!(parse(r#"{"output":{}}"#).is_err());
        assert!(parse("not json").is_err());
    }

    #[test]
    fn a_chunk_keeps_its_place_on_the_clip() {
        let words = vec![Word {
            start: 1.0,
            end: 2.0,
            text: "hello".to_owned(),
            confidence: 1.0,
            keyword: false,
        }];
        let shifted = moved(words, 240.0);
        assert!((shifted[0].start - 241.0).abs() < 1e-9);
        assert!((shifted[0].end - 242.0).abs() < 1e-9);
    }
}
