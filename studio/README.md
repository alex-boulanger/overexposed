# Overexposed Studio

## Run from the checkout

On an Apple Silicon Mac with Bun 1.4.5, Rust 1.89+, Xcode command line tools, FFmpeg and uv:

```sh
uv sync
cd studio
bun install --frozen-lockfile
bun tauri dev
```

Choose a clip and click the gear on a node to edit its settings in a popover. Use **Route glitch** on the starter graph or reconnect the wires. Select a video connection before adding a single-input video effect to insert it on that connection.

Preview starts on the right. Drag its tab to another edge, drag the divider to resize it, or click the tab to collapse it. Studio remembers the preview layout across launches.

Use **Random pipeline** to replace the graph immediately with a new take using the same clip and clean source audio. **Undo** restores the previous graph and seed. **Randomize** beside Project seed changes the seed for the current graph.

- **Motion Analysis** feeds measurements into Datamosh or Audio Glitch. Hyperopsia HUD can still serve as the source of glitch signals.
- **Hyperopsia HUD** has independent **Show** switches for Motion arrows, Stats, Histogram, and Ticker. A dash means Seeded chooses that layer. The layout places the panels. The signals output stays active at every switch setting.
- **Chroma Drift** has **Intensity** and **Offset** modes. Offset shifts chroma up to 25% of the frame in either direction, with **Wrap**, **Clamp**, and **Swap channels** controls.
- **Generation Loss**, **Frame Feedback**, and **Autophagia Wake** can run anywhere along a video branch. **Video Mix** blends two video branches.
- **Audio Glitch** applies motion-driven bitcrush and stutter to the audio branch.

To share glitch timing, wire **Motion Analysis** or **Hyperopsia HUD** into **Glitch Events**, then wire its **events** output to both **Datamosh** and **Audio Glitch**. Studio replaces the direct **signals** wire on each effect when you plug in **events**. Glitch Events sets the shared timing and Datamosh intensity. Audio Glitch retains its own bitcrush amount. Select Glitch Events in **Node** preview to see planned drops and blooms.

**Pipeline** previews up to five seconds of playback. Select a node, switch to **Node** in the viewer, and click **Render still** to preview its output. Video stills show the last frame of the range. Motion and audio show their traces over the range. Both previews start with fresh effect state.

Use the native **File** menu to open, save, or export. Export processes the entire clip. Projects store file references. When the source sits inside the project directory, keeping the files together preserves that link when moving the project.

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

## Verify

```sh
uv run pytest -q tests/test_studio.py
bun run --cwd studio test
bun run --cwd studio build
cargo check --locked --manifest-path studio/src-tauri/Cargo.toml
```

Use `uv sync --extra experiments` when working on the archived treatments and their tests.
