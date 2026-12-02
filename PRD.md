# EXOVOX — MVP PRD

## Concept

An experimental generative audiovisual artwork featuring a non-human choir. Physically synthesized voices drive the deformation of abstract organic sculptures.

## Objective

Generate a 30-second vertical video from a single seed, ready to publish as an Instagram Reel or YouTube Short.

## Stack

- **uv** — Python dependency and project management.
- **Chimera CLI** — physical vocal synthesis.
- **NumPy / SoundFile** — audio composition and analysis.
- **ModernGL / GLSL** — offline GPU rendering.
- **FFmpeg** — video encoding.

## Requirements

- Generate three independent voices: human, songbird and seal (songbird ~415 Hz–1.4 kHz, seal in the human's octave), over a bass line (alligator, 55–220 Hz).
- Every singer is generated per seed: a continuous blend of Chimera's male/female/child anatomies and a voice source (pressure, tension, breathiness, roughness, fry, brightness, vibrato, drift) that follows the arc. The lead is one singer; each choir part (low, mid, high) is a section of two, plus a drifting-delay ensemble in the mix. Creatures get seeded offsets on all their non-pitch parameters.
- The creature cast is drawn per seed: the high role is a songbird or a seal, the middle role a seal or a songbird, the low role an alligator (its pitch stops at 120 Hz) or a seal; each creature sings only where it really can. Half the pieces invite an elephant guest that interrupts with trumpets, squeaks and rumbles (its trumpet can't hold a note).
- A theme (4–6 notes) per piece: stated plainly first, then it keeps returning transformed (transposed, inverted, reversed, slower, faster, fragmented), mostly in canons; in chorales and breaths it can become the chord progression.
- The choir chants the lead's invented language homophonically (chords with voice-leading); the lead declaims it. The language (written in Turkish orthography, read by Chimera's Turkish front end as IPA) is a seeded set of onsets, vowels and codas forming a small recurring lexicon.
- The form is generated per seed: a random intensity curve over the loop (peaks anywhere, whole cycles so it loops), cut into 1–6 episodes. Each episode draws a texture by intensity (tutti, dialogue, canon, chorale, solo, creatures, breath; the most intense is always tutti; neighbours always differ), its cast, choir parts and mode (chant or hum), harmonic rhythm, bass pedal and sometimes a key move; the loop point is always home. The lead is the protagonist: it opens most episodes and appears in nearly all of them.
- Sculptures react to the simulation itself: the lead's articulators (jaw, lips, tongue) and the creatures' state (seal pulsing, syrinx interval, alligator chaos).
- Procedural composition with call-and-response patterns. Scale (`--scale`): major, minor, any diatonic mode (triads, no diminished chords, functional root motion, held melody notes on chord tones) or microtonal (17/19/22/24/31-EDO, the scale's own chords); random by default.
- Space follows the story: the reverb send changes per episode (dry, close solo → cathedral chorale, wider still for breath) and the high and mid creatures move across the stereo field between episodes, all crossfaded and periodic so the loop stays seamless.
- All voices render in parallel (one process each).
- Stereo mix: per-voice LUFS targets relative to the lead (lead dry and forward with a presence lift; choir 9–10 LU under for dynamics; bass ~8 LU under), EQ cuts and peaking bands, panning, reverb sends with a band-limited return, bass/choir ducking under the lead, light bus compression, master tone, −14 LUFS.
- Raymarched organic SDF geometry reacting to individual voice amplitudes.
- Deterministic generation from a seed.
- Seamless audiovisual loop.
- Export MP4: 1080 × 1350 (4:5) by default, 1080 × 1920 with `--format reel`; 30 FPS, H.264, AAC stereo.

## Project structure

Lives in the `overexposed` repo next to pivision; its output can be fed to pivision (`--to-input`).

```text
src/exovox/
├── cli.py            # uv run exovox --seed 42
├── compose.py        # seeded scale, language, singers, call-and-response
├── synth.py          # Chimera: humans via chimera-singer, creatures via chimera-creatures (from overexposed.chimera)
├── mix.py            # panning, reverb, loop wrap, per-voice envelopes
├── render.py         # ModernGL offline render
└── shaders/
    └── choir.glsl
crates/chimera-tools/     # Rust on the chimera crate, shared: chimera-creatures (creature score → WAV), chimera-singer (any body blend + voice source), chimera-speaker (timed speech, measured pitch: xenolalia)
src/overexposed/          # shared lib: chimera (binaries, Singer), audio (LUFS), ipa, hud (Chimera HUD), media (ffmpeg), reframe
vendor/chimera/           # Chimera (MIT)
output/
```

## Usage

```bash
uv sync
uv run exovox --seed 42 --duration 30
```

## Acceptance criteria

- One command generates a complete audiovisual artwork.
- Different seeds produce distinct compositions.
- Audio and visuals remain synchronized.
- Output is ready for social media publication.

## Out of scope

GUI, real-time rendering, interactive agents, surround sound, web deployment, custom synthesis engine.
