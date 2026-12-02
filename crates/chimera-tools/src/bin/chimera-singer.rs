//! chimera-singer <score.json> <out.wav> [<artic.json>]
//!
//! A sung melody on a Chimera human voice whose anatomy and source are free parameters (the stock
//! `chimera render notes` only knows three bodies and one source setting):
//! {"bpm", "lyrics", "lang": "tr", "notes": [[midi, beats], ...] (midi <= 0 = rest), "t0", "vibrato",
//!  "body": {"female": 0..1, "child": 0..1}, "source": {"pressure", "tension", "breathiness", "fry",
//!  "roughness", "brightness", "vibratoRate", "drift", ...}}
//! "moves": [{"t": s, "source": {...}}] change the source over time (timbre following the form).
//! Output: mono float WAV. With an artic path, the articulators at 100 Hz: {"rate", "keys", "frames"}.

#[path = "../wav.rs"]
mod wav;

use chimera::anatomy::human::{ArticKey, BodyMix};
use chimera::math::js_round;
use chimera::phonetics::english::EnglishG2P;
use chimera::phonetics::mandarin::MandarinLexicon;
use chimera::phonetics::sing::{SongOptions, SungNote, midi_to_hz, plan_song};
use chimera::phonetics::syllables::{Lang, lyrics_in};
use chimera::voice::human_voice::{HumanVoice, SourcePatch};
use serde::Deserialize;

const FS: f64 = 48000.0;
const ARTIC_RATE: usize = 100;

#[derive(Deserialize)]
struct Score {
    bpm: f64,
    lyrics: String,
    #[serde(default)]
    lang: Option<Lang>,
    notes: Vec<[f64; 2]>,
    #[serde(default = "t0")]
    t0: f64,
    #[serde(default = "vib")]
    vibrato: f64,
    #[serde(default)]
    body: Option<BodyMix>,
    #[serde(default)]
    source: SourcePatch,
    #[serde(default)]
    moves: Vec<Move>,
}

#[derive(Deserialize)]
struct Move {
    t: f64,
    source: SourcePatch,
}

fn t0() -> f64 {
    0.3
}
fn vib() -> f64 {
    35.0
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 3 && a.len() != 4 {
        eprintln!("usage: chimera-singer <score.json> <out.wav> [<artic.json>]");
        std::process::exit(2);
    }
    if let Err(e) = run(&a[1], &a[2], a.get(3).map(String::as_str)) {
        eprintln!("chimera-singer: {e}");
        std::process::exit(1);
    }
}

fn run(score_path: &str, out_path: &str, artic: Option<&str>) -> Result<(), String> {
    let text = std::fs::read_to_string(score_path).map_err(|e| format!("{score_path}: {e}"))?;
    let mut s: Score = serde_json::from_str(&text).map_err(|e| format!("{score_path}: {e}"))?;
    let mix = s.body.unwrap_or(BodyMix::MALE);
    let syl = lyrics_in(&s.lyrics, &EnglishG2P::new(), &MandarinLexicon::new(), s.lang.unwrap_or(Lang::En));
    let sounding = s.notes.iter().filter(|n| n[0] > 0.0).count();
    if syl.len() != sounding {
        return Err(format!("{} syllables for {sounding} notes", syl.len()));
    }
    let first = s.notes.iter().find(|n| n[0] > 0.0).ok_or("no notes")?;
    let mut v = HumanVoice::new(FS, mix.body(), 2);
    let mut src = s.source;
    src.f0 = Some(midi_to_hz(first[0]));
    src.voiced = Some(true);
    src.pressure = src.pressure.or(Some(9.0));
    src.tension = src.tension.or(Some(0.55));
    v.set_source(&src);

    let beat = 60.0 / s.bpm;
    let opts = |t0: f64| SongOptions { body: mix, bpm: s.bpm, t0, vibrato: s.vibrato };
    let (mut t, mut k, mut end, mut start) = (s.t0, 0usize, 0.0f64, s.t0);
    let mut phrase: Vec<SungNote> = Vec::new();
    let mut flush = |phrase: &mut Vec<SungNote>, start: f64, v: &mut HumanVoice| {
        if !phrase.is_empty() {
            let plan = plan_song(phrase, &opts(start));
            v.schedule(&plan.gestures);
            end = end.max(plan.end);
            phrase.clear();
        }
    };
    for n in &s.notes {
        if n[0] > 0.0 {
            if phrase.is_empty() {
                start = t;
            }
            phrase.push(SungNote { midi: n[0], beats: n[1], syl: syl[k].clone() });
            k += 1;
        } else {
            flush(&mut phrase, start, &mut v);
        }
        t += n[1] * beat;
    }
    flush(&mut phrase, start, &mut v);

    let n = js_round(FS * (end + 0.4)) as usize;
    let mut out = vec![0f32; n];
    let hop = FS as usize / ARTIC_RATE;
    let frame = |v: &HumanVoice| -> Vec<f64> { ArticKey::ALL.iter().map(|k| js_round(v.artic.x.get(*k) * 1e4) / 1e4).collect() };
    let mut frames = vec![frame(&v)];
    s.moves.sort_by(|a, b| a.t.total_cmp(&b.t));
    let mut moves = s.moves.iter().peekable();
    let mut pos = 0;
    let mut next_frame = hop;
    while pos < n {
        while let Some(m) = moves.next_if(|m| (m.t * FS) as usize <= pos) {
            v.set_source(&m.source);
        }
        let mut stop = if artic.is_some() { next_frame.min(n) } else { n };
        if let Some(m) = moves.peek() {
            stop = stop.min(((m.t * FS) as usize).max(pos + 1));
        }
        for block in out[pos..stop].chunks_mut(128) {
            v.render(block);
        }
        pos = stop;
        if artic.is_some() && pos >= next_frame.min(n) {
            frames.push(frame(&v));
            next_frame += hop;
        }
    }
    for x in out.iter_mut().filter(|x| !x.is_finite()) {
        *x = 0.0;
    }
    if let Some(path) = artic {
        let j = serde_json::json!({"rate": ARTIC_RATE, "keys": ArticKey::NAMES, "frames": frames});
        std::fs::write(path, j.to_string()).map_err(|e| format!("{path}: {e}"))?;
    }
    wav::write_wav(out_path, &out, FS as u32)
}
