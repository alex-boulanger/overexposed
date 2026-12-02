//! chimera-creatures <score.json> <out.wav> [<telemetry.json> <rate>]
//!
//! score: {"creature": "seal", "fs": 48000, "duration": 30.0, "params": {"bright": 0.7},
//!         "events": [{"t": 1.0, "note": {"dur": 0.8, "pitch": 620.0, "pitch_end": 480.0, "amp": 0.9, "params": {}}},
//!                    {"t": 3.0, "call": {"id": "zap", "pitch": 5000.0, "amp": 0.8}}]}
//! Optional "jitter" (0..1) + "seed": every non-pitch parameter not given in "params" starts at a
//! seeded random offset from its default, within its range (each piece gets its own animal).
//! Output: mono 32-bit float WAV, exactly `duration` seconds. With a telemetry path, also the
//! simulation's smoothed parameters + output RMS sampled `rate` times a second:
//! {"rate", "keys": [...params, "out_rms"], "frames": [[...], ...]}.

use std::collections::HashMap;

use chimera::creatures::creature_by_id;
use chimera::creatures::voice::{CreatureTelemetry, CreatureVoice};
use serde::Deserialize;

#[path = "../wav.rs"]
mod wav;
use wav::write_wav;

const BLOCK: usize = 64;

#[derive(Deserialize)]
struct Score {
    creature: String,
    fs: f64,
    duration: f64,
    #[serde(default)]
    params: HashMap<String, f64>,
    events: Vec<Event>,
    #[serde(default)]
    jitter: f64,
    /// which parameter a note's pitch drives (the elephant's trumpet: "lipPitch")
    #[serde(default = "pitch_key")]
    pitch_param: String,
    #[serde(default)]
    seed: u64,
}

#[derive(Deserialize)]
struct Event {
    t: f64,
    note: Option<Note>,
    call: Option<Call>,
}

#[derive(Deserialize)]
struct Note {
    dur: f64,
    pitch: f64,
    pitch_end: Option<f64>,
    #[serde(default = "one")]
    amp: f64,
    #[serde(default)]
    params: HashMap<String, f64>,
}

#[derive(Deserialize)]
struct Call {
    id: String,
    pitch: Option<f64>,
    #[serde(default = "one")]
    amp: f64,
}

fn pitch_key() -> String {
    "pitch".into()
}

fn one() -> f64 {
    1.0
}

struct Glide {
    t0: f64,
    t1: f64,
    p0: f64,
    p1: f64,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 && args.len() != 5 {
        eprintln!("usage: chimera-creatures <score.json> <out.wav> [<telemetry.json> <rate>]");
        std::process::exit(2);
    }
    let tele = if args.len() == 5 {
        match args[4].parse::<f64>() {
            Ok(r) if r > 0.0 => Some((args[3].as_str(), r)),
            _ => {
                eprintln!("chimera-creatures: bad rate {}", args[4]);
                std::process::exit(2);
            }
        }
    } else {
        None
    };
    if let Err(e) = run(&args[1], &args[2], tele) {
        eprintln!("chimera-creatures: {e}");
        std::process::exit(1);
    }
}

fn run(score_path: &str, out_path: &str, tele: Option<(&str, f64)>) -> Result<(), String> {
    let text = std::fs::read_to_string(score_path).map_err(|e| format!("{score_path}: {e}"))?;
    let mut score: Score = serde_json::from_str(&text).map_err(|e| format!("{score_path}: {e}"))?;
    let def = creature_by_id(&score.creature).ok_or_else(|| format!("unknown creature {}", score.creature))?;
    let idx = |k: &str| def.param_index(k).ok_or_else(|| format!("{}: unknown param {k}", def.id));

    let mut initial = Vec::new();
    for (k, v) in &score.params {
        initial.push((idx(k)?, *v));
    }
    let mut state = score.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut uniform = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    for (i, p) in def.params.iter().enumerate() {
        let u = uniform() - 0.5;
        if score.jitter <= 0.0 || p.role.is_some() || p.key == "pitch" || p.key == score.pitch_param
            || p.key == "mode" || score.params.contains_key(p.key)
        {
            continue;
        }
        let v = if p.log == Some(true) && p.min > 0.0 {
            (p.default.ln() + u * score.jitter * (p.max / p.min).ln()).exp()
        } else {
            p.default + u * score.jitter * (p.max - p.min)
        };
        initial.push((i, v.clamp(p.min, p.max)));
    }
    let mut voice = CreatureVoice::new(def, score.fs, &initial);
    let pitch = idx(&score.pitch_param)?;
    score.events.sort_by(|a, b| a.t.total_cmp(&b.t));

    let n = (score.duration * score.fs).round() as usize;
    let mut out = vec![0f32; n];
    let mut next = 0usize;
    let mut gate_off: Option<f64> = None;
    let mut glide: Option<Glide> = None;
    let mut pos = 0usize;
    let mut snap: CreatureTelemetry = voice.new_telemetry();
    let mut frames: Vec<Vec<f64>> = Vec::new();
    let mut next_tele = 0usize; // sample index of the next telemetry frame
    while pos < n {
        let t = pos as f64 / score.fs;
        while next < score.events.len() && score.events[next].t <= t {
            let ev = &score.events[next];
            if let Some(note) = &ev.note {
                voice.stop_call();
                let mut set = vec![(pitch, note.pitch)];
                for (k, v) in &note.params {
                    set.push((idx(k)?, *v));
                }
                voice.set_params(&set);
                voice.set_gate(note.amp);
                gate_off = Some(ev.t + note.dur);
                glide = note.pitch_end.map(|p1| Glide { t0: ev.t, t1: ev.t + note.dur, p0: note.pitch, p1 });
            } else if let Some(call) = &ev.call {
                voice.set_gate(0.0);
                gate_off = None;
                glide = None;
                if def.call_index(&call.id).is_none() {
                    return Err(format!("{}: unknown call {}", def.id, call.id));
                }
                voice.play_call_id(&call.id, call.pitch, call.amp);
            }
            next += 1;
        }
        if let Some(g) = &glide {
            let k = ((t - g.t0) / (g.t1 - g.t0)).clamp(0.0, 1.0);
            voice.set_params(&[(pitch, g.p0 * (g.p1 / g.p0).powf(k))]); // log-space glide
        }
        if gate_off.is_some_and(|off| t >= off) {
            voice.set_gate(0.0);
            gate_off = None;
            glide = None;
        }
        let mut end = (pos + BLOCK).min(n);
        if tele.is_some() {
            end = end.min(next_tele.max(pos + 1)); // stop exactly on telemetry frame boundaries
        }
        voice.render(&mut out[pos..end]);
        pos = end;
        if let Some((_, rate)) = tele {
            if pos >= next_tele {
                if pos > 0 {
                    voice.telemetry(&mut snap);
                    let mut row: Vec<f64> = snap.params.iter().map(|(_, v)| *v).collect();
                    row.push(snap.out_rms);
                    frames.push(row);
                }
                next_tele = ((frames.len() + 1) as f64 * score.fs / rate).round() as usize;
            }
        }
    }
    if let Some((path, rate)) = tele {
        let mut keys: Vec<&str> = def.params.iter().map(|p| p.key).collect();
        keys.push("out_rms");
        let j = serde_json::json!({"rate": rate, "keys": keys, "frames": frames});
        std::fs::write(path, j.to_string()).map_err(|e| format!("{path}: {e}"))?;
    }
    let bad = out.iter().filter(|x| !x.is_finite()).count();
    if bad > 0 {
        for x in out.iter_mut().filter(|x| !x.is_finite()) {
            *x = 0.0;
        }
        eprintln!("chimera-creatures: {bad} non-finite samples zeroed");
    }
    write_wav(out_path, &out, score.fs as u32)
}
