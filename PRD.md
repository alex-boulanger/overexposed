# Overexposed Studio

An offline node editor for short audiovisual treatments. The first users are artists on Apple Silicon Macs. They should be able to move the same datamosh before or after a Hyperopsia HUD, preview both with the same seed, then export their choice with source audio.

## Product decisions

- Extract a node when the artist needs to route its output or change where it runs. Hyperopsia's separate HUD and picture are the first seam. Keep recursive effects such as Palinopsia intact until a workflow needs their intermediate data.
- Use React, TypeScript, Vite, and React Flow inside Tauri. Keep the render worker in Python with OpenCV and FFmpeg. Use Rust for native app integration and process management. Revisit Python-owned render code after measuring a bottleneck.
- Studio is the artist workflow. Keep the original experiments as source material and develop new controls through the node catalog.

## First workflow

- Open a local clip up to 60 seconds. Start from the wired example, move and reconnect nodes, edit the seed and glitch intensity, and save or reopen a versioned JSON project. Relink a moved source with the file picker.
- Render a selected range up to five seconds at 540 × 960 and up to 12 fps. Scrub that result or render a still for the selected node in the viewer. Mark previews stale when the graph or range changes. Each selected range starts with fresh temporal and codec state.
- Export a 1080 × 1920 H.264 MP4 at source frame rate capped at 30 fps. Include AAC when the source has audio and its audio port is connected. Show progress, allow cancellation, and publish the export only after a successful encode.
- Edit the selected node in an Inspector panel. Lay the workspace out as a desktop workstation: menu bar, toolbar, Node library, graph, Monitor and Inspector on the right, Timeline, status bar. Panels resize and collapse, and the layout is stored as an app preference. Mirror the native File menu commands in the in-window menu bar.

## Engine and release

- Source emits video and optional audio. Hyperopsia HUD emits an overlay and glitch signals. Datamosh consumes video and signals. Composite places the overlay on a video. Export consumes video and optional audio. Both starter arrangements use signals from the same clean input.
- Motion analysis emits signals without drawing an overlay. Chroma drift, Generation loss, Frame feedback, and Autophagia wake shape the video path. Video mix combines two video branches. Audio glitch uses motion signals to bitcrush and stutter the audio path.
- Glitch events turns motion signals into a timing plan that Datamosh and Audio glitch can share. Each effect can instead use motion signals directly.
- Python validates ports and cycles and executes the dependencies of the Export node. Save incomplete graphs. Normalize branches to one frame grid and keep scratch files per render. Keep the original presets with the experimental modules. Defer persistent graph caching and arbitrary graph cycles.
- Target macOS 15+ on Apple Silicon. Bundle the Python worker, FFmpeg and ffprobe. The artist installer requires Developer ID signing, notarization, and an offline run on a clean target machine.
- Verify identical event inputs across routes, clean HUD compositing, frame count, source audio sync, silent exports, missing-media recovery, project round-trip, and cancellation during encoding.

## Proposal for reusable nodes

Start from a working patch. Roll the pipeline, preview the result, and change one thing. Give each node a clear job and a few controls with a visible effect. Extract a new node when its output is useful to another branch or its position changes the result. Keep internal frame processing inside the effect. Preserve Hyperopsia and Autophagia looks as starter patches or presets.

### Parameter controls

- Keep each node's Inspector flat. Show a short list of controls that visibly change the result, with a value and unit beside each slider. Prefer widening a useful control and leave smaller decisions to the preset or renderer. Keep Source and Export file actions in their existing locations.
- Use one catalog for frontend controls, Python validation, and random sampling. Give each setting an explicit type, default, and valid range. Store a separate sampling range or set of choices for **Random pipeline**. A Wake trail can accept 0.1–12 s while a roll usually picks 0.8–3.2 s. Let selected recipes reach the extremes deliberately.
- Keep modes such as motion detection automatic by default. Give artists controls over sensitivity, timing, and how strongly the result is applied. Use time or frame-relative units where the same setting should carry from preview to export.
- Leave existing defaults, node IDs, and seed behavior in place for saved projects. Where a new control changes an algorithm, keep a compatibility mode for the old settings. Save the graph and sampled values so a take can be reopened on its own.

### Proposed controls by node

These are starting ranges for clip tests. Each row gives the controls to consider for the frontend.

| Current node | Proposed job and controls |
| --- | --- |
| Source | Prepare the input. Expose framing (**Fill**, **Fit**) and horizontal and vertical crop center at 0–100%. |
| Motion analysis | Measure movement for multiple consumers. Expose **Sensitivity**, then smoothing at 0–2 s and analysis scale at ⅛–½ resolution. |
| Hyperopsia HUD | Draw an overlay, with optional upstream motion data. Keep layout, palette, and opacity. Extend density from 0.25–3× to 0.1–5×. Add independent switches for Motion arrows, Stats, Histogram, and Ticker. |
| Datamosh | Apply keyframe drops and frame repeats. Keep **Intensity** and add a strategy (**Melt**, **Bloom**, **Both**). Offer a rhythm interval of 0.1–8 s, drop probability of 0–100%, and repeat length of 0.08–3 s. Use a seeded rhythm for standalone use. |
| Chroma drift | Displace color planes. Keep the existing intensity mode and add signed horizontal and vertical offsets of −25% to +25% of frame size, with **Wrap** or **Clamp** and a channel swap. |
| Generation loss | Re-encode for visible compression damage. Start with **Passes** and **Quality**. Test 0–12 passes against the current cap of 6. |
| Frame feedback | Reuse the previous frame. Extend history mix from 0–95% to 0–99.5% and expose transform speed. Test 0.25–4× zoom and −180° to +180° rotation per second. Keep feedback state inside the node. |
| Autophagia wake | Accumulate motion trails. Extend trail and time per stop from 0.2–6 s to 0.1–12 s. Add a write coverage limit of 1–30% of the frame. |
| Video mix | Blend video branches with **Amount** and **Mode**. Add **Normal**, **Add**, **Multiply**, and **Difference**. Accept an optional mask when the mask port exists. |
| Composite | Place an overlay over video. Share blend operations with Video mix and retain its overlay input and alpha handling. Expose opacity at 0–100% and blend mode. |
| Audio glitch | Shape audio independently or follow a shared glitch event stream. Expose a wet mix at 0–100%, bit depth at 2–16 bits, and stutter length at 0.02–2 s. |
| Export | Write the result. Expose a quality preset in the export flow. Keep encoder and container settings fixed for the first pass. |

### Hyperopsia HUD switches

Put **Motion arrows**, **Stats**, **Histogram**, and **Ticker** under a compact **Show** label in the Inspector. Each switch can be used alongside the others. **Layout** supplies the initial selection and places the panels automatically. Switching an element on includes it even if the seed left it out. Saved patches with no explicit switches use their original layout defaults. The signals output stays available to downstream nodes at every switch setting.

### Refactor order

1. **Prototype three nodes.** Start with Datamosh, Chroma drift, and Frame feedback. Separate their coupled controls, wire the catalog to the Inspector, and test the ranges on static footage, motion, and hard cuts. Keep the starter patch and existing saved graphs renderable.
2. **Share the outputs that people wire.** Factor glitch event planning out of the renderer so a single optional **Glitch events** node can drive both Datamosh and Audio glitch. Keep their direct inputs and seeded defaults usable. Share blending across Video mix and Composite. Give Motion analysis and HUD a common analysis implementation before adding more analysis ports.
3. **Prove one mask workflow.** Use a motion-derived mask to blend a clean video branch and a moshed branch. Define a mask as a single-channel 0–1 image sequence aligned to the video. A future 3D node can emit the same mask type, so the compositor and downstream effects can use either source.

For each step, verify that a reopened patch renders the same take for the same source, seed, and render settings. Check the extremes for frame count, audio sync, render cost, and cancellation. The creative test is whether a single edit yields an interesting variation without spending the session tuning or rewiring.
