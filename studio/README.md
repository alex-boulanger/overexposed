# Overexposed Studio

## Run from the checkout

On an Apple Silicon Mac with Bun 1.4.5, Rust 1.89+, Xcode command line tools, FFmpeg and uv:

```sh
uv sync
cd studio
bun install --frozen-lockfile
bun tauri dev
```

Choose a clip from the clip field in the toolbar (⌘L). Add nodes from **Node library**, by double-clicking the graph, or by pressing **A** and typing a name. Select a node to edit it in **Inspector**. With nothing selected, Inspector shows the project: seed, clip, preview settings, and anything that blocks rendering. Use **Graph › Glitch before HUD** or **Glitch after HUD** on the starter graph or reconnect the wires. Select a video connection before adding a single-input video effect to insert it on that connection.

Each node shows its settings, its last rendered still, and the time it took in the last render. Its footer reads **Ready**, **Running**, **Rendered**, **Changed**, **Unwired**, or **Failed**.

Drag the dividers to resize panels. Collapse Node library, Inspector, or Timeline from their title bars or the **View** menu. Studio remembers the layout across launches. **View › Reset layout** restores it.

Use **Random pipeline** to replace the graph immediately with a new take using the same clip and clean source audio. **Undo** restores the previous graph and seed. **New seed** in the project Inspector changes the seed for the current graph.

- **Motion analysis** feeds measurements into Datamosh or Audio glitch. Hyperopsia HUD can still serve as the source of glitch signals.
- **Hyperopsia HUD** has independent **Show** switches for Motion arrows, Stats, Histogram, and Ticker. A dash means Seeded chooses that layer. The layout places the panels. The signals output stays active at every switch setting.
- **Chroma drift** has **Intensity** and **Offset** modes. Offset shifts chroma up to 25% of the frame in either direction, with **Wrap**, **Clamp**, and **Swap channels** controls.
- **Generation loss**, **Frame feedback**, and **Autophagia wake** can run anywhere along a video branch. **Video mix** blends two video branches.
- **Audio glitch** applies motion-driven bitcrush and stutter to the audio branch.

To share glitch timing, wire **Motion analysis** or **Hyperopsia HUD** into **Glitch events**, then wire its **events** output to both **Datamosh** and **Audio glitch**. Studio replaces the direct **signals** wire on each effect when you plug in **events**. Glitch events sets the shared timing and Datamosh intensity. Audio glitch retains its own bitcrush amount. Select Glitch events and show **Node** in Monitor to see planned drops and blooms.

**Pipeline** previews up to five seconds of playback. Set the range on the Timeline ruler or with **Start** and **Length**, then press **F5** or **Render** in the toolbar. **Render** renders what Monitor shows: the pipeline, or the selected node as a still when the **Node** tab is active. Step through the result frame by frame from the Timeline. **Esc** cancels a render, and the bar above the status bar shows its progress. Video stills show the last frame of the range. Motion and audio show their traces over the range. Both previews start with fresh effect state.

Use the in-window **File** menu or ⌘N, ⌘O, ⌘S, and ⌘⇧E to start, open, save, or export a project. Export processes the entire clip. Projects store file references. When the source sits inside the project directory, keeping the files together preserves that link when moving the project.

## Build the installer

Use an arm64 Mac with the same build tools plus `pkg-config`.

```sh
cd studio
bun install --frozen-lockfile
./scripts/bundle-worker.sh
bun run tauri build --config src-tauri/tauri.release.conf.json -- --locked
```

The worker build freezes a separate Python environment with OpenCV, NumPy and Pydantic. It builds FFmpeg and ffprobe from pinned sources with libx264 and copies their corresponding source, build recipe, and bundled Python dependency notices into the app's Resources directory. The DMG lands under `src-tauri/target/release/bundle/dmg/`.

For distribution, set `APPLE_SIGNING_IDENTITY` to a Developer ID Application identity before both build commands. Set the notarization credentials documented by Tauri. Distribute the signed and stapled DMG with the FFmpeg and x264 source archives and notices. Test it on a separate macOS 15+ Apple Silicon Mac with networking off. [Tauri signing and notarization](https://v2.tauri.app/distribute/sign/macos/)

## Icons

Toolbar and transport icons come from [Fugue Icons](https://p.yusukekamiyamane.com/) by Yusuke Kamiyamane, licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). They live in `src/assets/icons/` with their `LICENSE.txt`. Import each icon you use from `src/icons.tsx` so only those ship. Node pictograms are original and are drawn in the same file.

## Verify

```sh
uv run pytest -q tests/test_studio.py
bun run --cwd studio test
bun run --cwd studio build
cargo check --locked --manifest-path studio/src-tauri/Cargo.toml
```

Use `uv sync --extra experiments` when working on the archived treatments and their tests.
