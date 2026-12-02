//! chimera-speaker <score.json> <out.wav> [<artic.json>]
//!
//! Speech on a Chimera human voice, timed from outside (a recorded performance): every phoneme has its
//! own start and duration, the pitch follows a measured contour and the breath follows a measured level.
//! {"phrases": [{"t0": s, "segments": [{"ipa": "b", "dur": s, "stress": 0|1, "nasal": bool}, ...]}, ...],
//!  "f0": {"rate": Hz, "values": [Hz, ...]}            (0 = unvoiced: the last pitch is held)
//!  "level": {"rate": Hz, "values": [0..1, ...]}       (loudness → lung pressure)
//!  "pressure": [quiet, loud], "body": {"female", "child"}, "source": {SourcePatch}, "duration": s,
//!  "vibrato": [[t0, t1, cents], ...] (optional: held vowels, sung)}
//! Output: mono float WAV, `duration` seconds. With an artic path, the articulators at 100 Hz:
//! {"rate", "keys", "frames", "segments": [[ipa, t0, t1], ...] (as the planner timed them)}.

#[path = "../wav.rs"]
mod wav;

use chimera::anatomy::human::{ArticKey, BodyMix};
use chimera::control::score::{ControlKey, Gesture, Targets};
use chimera::math::js_round;
use chimera::phonetics::planner::{PlanOptions, TimedSegment, plan_timed};
use chimera::phonetics::Intonation;
use chimera::voice::human_voice::{HumanVoice, SourcePatch};
use serde::Deserialize;

const FS: f64 = 48000.0;
const ARTIC_RATE: usize = 100;
const PITCH_STEP: f64 = 0.02; // s between pitch gestures (the contour's resolution)
const LEVEL_STEP: f64 = 0.02; // s between pressure updates
/// the planner starts a phrase's first segment this long after its t0: phrases start that much early
const PLAN_LEAD: f64 = 0.06;

#[derive(Deserialize)]
struct Seg {
    ipa: String,
    dur: f64,
    #[serde(default)]
    stress: Option<u8>,
    #[serde(default)]
    nasal: Option<bool>,
}

#[derive(Deserialize)]
struct Phrase {
    t0: f64,
    segments: Vec<Seg>,
}

#[derive(Deserialize)]
struct Track {
    rate: f64,
    values: Vec<f64>,
}

impl Track {
    fn at(&self, t: f64) -> f64 {
        if self.values.is_empty() {
            return 0.0;
        }
        let i = ((t * self.rate).round().max(0.0) as usize).min(self.values.len() - 1);
        self.values[i]
    }
}

#[derive(Deserialize)]
struct Score {
    phrases: Vec<Phrase>,
    f0: Track,
    level: Track,
    #[serde(default = "pressure")]
    pressure: [f64; 2],
    #[serde(default)]
    body: Option<BodyMix>,
    #[serde(default)]
    source: SourcePatch,
    duration: f64,
    /// [[t0, t1, cents], ...]: vibrato on held (sung) vowels
    #[serde(default)]
    vibrato: Vec<[f64; 3]>,
}

fn pressure() -> [f64; 2] {
    [6.0, 12.0]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 3 && a.len() != 4 {
        eprintln!("usage: chimera-speaker <score.json> <out.wav> [<artic.json>]");
        std::process::exit(2);
    }
    if let Err(e) = run(&a[1], &a[2], a.get(3).map(String::as_str)) {
        eprintln!("chimera-speaker: {e}");
        std::process::exit(1);
    }
}

/// The measured contour with unvoiced stretches filled by the last (or next) voiced pitch.
fn filled(f0: &Track) -> Vec<f64> {
    let first = f0.values.iter().copied().find(|&x| x > 0.0).unwrap_or(120.0);
    let mut last = first;
    f0.values.iter().map(|&x| { if x > 0.0 { last = x; } last }).collect()
}

fn run(score_path: &str, out_path: &str, artic: Option<&str>) -> Result<(), String> {
    let text = std::fs::read_to_string(score_path).map_err(|e| format!("{score_path}: {e}"))?;
    let s: Score = serde_json::from_str(&text).map_err(|e| format!("{score_path}: {e}"))?;
    let mix = s.body.unwrap_or(BodyMix::MALE);
    let pitch = Track { rate: s.f0.rate, values: filled(&s.f0) };

    let mut v = HumanVoice::new(FS, mix.body(), 2);
    let mut src = s.source;
    src.f0 = Some(pitch.at(0.0));
    src.voiced = Some(true);
    src.pressure = Some(s.pressure[0]);
    src.tension = src.tension.or(Some(0.5));
    v.set_source(&src);

    // the planner places the mouth; its own pitch (declination, accents) gives way to the measured one
    let mut gestures: Vec<Gesture> = Vec::new();
    let mut planned: Vec<chimera::phonetics::PlannedSegment> = Vec::new();
    for p in &s.phrases {
        if p.segments.is_empty() {
            continue;
        }
        let opts = PlanOptions { body: mix, t0: p.t0 - PLAN_LEAD, intonation: Some(Intonation::Flat), f0: Some(pitch.at(p.t0)), ..Default::default() };
        let segs = p.segments.iter().map(|g| TimedSegment { ipa: &g.ipa, dur: g.dur, stress: g.stress, nasalized: g.nasal, ..Default::default() });
        plan_timed(segs, &opts, &mut gestures, Some(&mut planned));
    }
    gestures.retain(|g| g.label_str() != "pitch");
    for &[t0, t1, cents] in &s.vibrato {
        // it blooms a little into the vowel, as a singer's does
        gestures.push(Gesture::new(t0 + 0.08, t1, 0.12, 0.05, 4.0, Targets::default().with(ControlKey::VIBRATO, cents)).label("vibrato"));
    }
    let mut t = 0.0;
    while t < s.duration {
        let f = pitch.at(t + PITCH_STEP / 2.0);
        gestures.push(Gesture::new(t, t + PITCH_STEP, PITCH_STEP / 2.0, PITCH_STEP / 2.0, 6.0, Targets::default().with(ControlKey::F0, f)).label("pitch"));
        t += PITCH_STEP;
    }
    v.schedule(&gestures);

    let n = js_round(FS * s.duration) as usize;
    let mut out = vec![0f32; n];
    let hop = FS as usize / ARTIC_RATE;
    let level_hop = (LEVEL_STEP * FS) as usize;
    let frame = |v: &HumanVoice| -> Vec<f64> { ArticKey::ALL.iter().map(|k| js_round(v.artic.x.get(*k) * 1e4) / 1e4).collect() };
    let mut frames = vec![frame(&v)];
    let (mut pos, mut next_frame, mut next_level) = (0usize, hop, 0usize);
    while pos < n {
        if pos >= next_level {
            let l = s.level.at(pos as f64 / FS).clamp(0.0, 1.0);
            v.set_source(&SourcePatch { pressure: Some(s.pressure[0] + (s.pressure[1] - s.pressure[0]) * l), ..Default::default() });
            next_level += level_hop;
        }
        let mut stop = next_level.min(n);
        if artic.is_some() {
            stop = stop.min(next_frame);
        }
        for block in out[pos..stop].chunks_mut(128) {
            v.render(block);
        }
        pos = stop;
        if artic.is_some() && pos >= next_frame {
            frames.push(frame(&v));
            next_frame += hop;
        }
    }
    for x in out.iter_mut().filter(|x| !x.is_finite()) {
        *x = 0.0;
    }
    if let Some(path) = artic {
        let segs: Vec<_> = planned.iter().map(|p| serde_json::json!([p.ipa, p.t0, p.t1])).collect();
        let j = serde_json::json!({"rate": ARTIC_RATE, "keys": ArticKey::NAMES, "frames": frames, "segments": segs});
        std::fs::write(path, j.to_string()).map_err(|e| format!("{path}: {e}"))?;
    }
    wav::write_wav(out_path, &out, FS as u32)
}
