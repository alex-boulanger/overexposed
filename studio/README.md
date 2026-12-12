# Overexposed Studio

## Run from the checkout

On an Apple Silicon Mac with Bun 1.4.5, Rust 1.89+, Xcode command line tools, FFmpeg and uv:

```sh
uv sync
cd studio
bun install --frozen-lockfile
bun tauri dev
```

Everything about the clip lives in the **Source** strip at the bottom. Its left side chooses the clip (⌘L), shows its size, rate, length, and audio, and sets the preview range on a ruler. Its right side sits directly under Monitor and is the player: it plays the result, shows the frame and source time, and holds **Render** and **Export**. Add nodes from **Node library**, by double-clicking the graph, or by pressing **A** and typing a name. Select a node to edit it in **Inspector**. With nothing selected, Inspector shows the project seed and anything that blocks rendering. Use **Graph › Glitch before HUD** or **Glitch after HUD** on the starter graph or reconnect the wires.

Editing the graph:

- **Insert on a wire:** hover a wire and click its **+**, or drop a node from Node library, or an unwired node from the canvas, onto it. Only nodes that pass the wire's type are offered.
- **Add a connected node:** drag from a socket and let go on empty canvas. Quick add opens with the nodes that fit, already wired.
- **Re-plug:** drag a wire's end to another socket, or onto empty canvas to unplug it. While you drag a wire, sockets that can take it light up.
- **Delete (⌫)** reconnects the chain through the deleted node, port type by port type. **⌥⌫** leaves the gap.
- **Undo (⌘Z)** and **Redo (⌘⇧Z)** cover every change to the graph, settings, seed, and clip.

Each node shows up to two settings, its last rendered still, and the time it took in the last render. A footer appears when its state is **Running**, **Rendered**, **Changed**, **Unwired**, or **Failed**. Wires show their type: video is solid blue, audio is yellow dash-dot, overlay is solid teal, signals are dotted teal, and events are dashed pink. Crossing wires overprint like riso ink.

Monitor runs the full height of the workspace and shows a playable sample take before you choose a clip. Node library and Inspector share the left column. Drag the dividers to change the column widths. Collapse Node library, Inspector, or Source from their title bars or the **View** menu. Studio remembers the layout across launches. **View › Reset layout** restores it.

**Add node**, **Random pipeline**, **Undo**, and **Redo** sit in the top-left corner of the graph. Use **Random pipeline** to replace the graph immediately with a new take using the same clip and clean source audio. **Undo** brings the previous graph and seed back. **New seed** in the project Inspector changes the seed for the current graph.

- **Motion analysis** feeds measurements into Datamosh or Audio glitch. Hyperopsia HUD can still serve as the source of glitch signals.
- **Hyperopsia HUD** has independent **Show** switches for Motion arrows, Stats, Histogram, and Ticker. A dash means Seeded chooses that layer. The layout places the panels. The signals output stays active at every switch setting.
- **Chroma drift** has **Intensity** and **Offset** modes. Offset shifts chroma up to 25% of the frame in either direction, with **Wrap**, **Clamp**, and **Swap channels** controls.
- **Generation loss**, **Frame feedback**, and **Autophagia wake** can run anywhere along a video branch. **Video mix** blends two video branches.
- **Audio glitch** applies motion-driven bitcrush and stutter to the audio branch.

To share glitch timing, wire **Motion analysis** or **Hyperopsia HUD** into **Glitch events**, then wire its **events** output to both **Datamosh** and **Audio glitch**. Studio replaces the direct **signals** wire on each effect when you plug in **events**. Glitch events sets the shared timing and Datamosh intensity. Audio glitch retains its own bitcrush amount. Select Glitch events and show **Node** in Monitor to see planned drops and blooms.

**Pipeline** previews up to five seconds of playback. On the Source ruler, drag the range to move it, drag its edges to trim it, or drag across the ruler to draw a new one. Arrow keys move it and Option-arrow keys change its length. Then press **F5** or **Render** in the Source strip. **Render** renders what Monitor shows: the pipeline, or the selected node as a still when the **Node** tab is active. Play or step through the result frame by frame from the Source strip. **Esc** cancels a render. The bar above the status bar splits into one segment per node in the job, numbered as on the canvas: finished nodes fill solid, the running one flickers. The clip and range are locked until the render ends, while the graph and Inspector stay editable. While a node renders, its icon animates and a scanline crosses its title. Monitor dims into a dither, or shows static, while its picture renders, and a new result briefly overexposes it. Turn on **Reduce motion** in macOS accessibility settings to skip these animations. Video stills show the last frame of the range. Motion and audio show their traces over the range. Both previews start with fresh effect state.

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
