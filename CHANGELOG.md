# Changelog

## Unreleased

- Redesigned Studio as a desktop workstation. The workspace has a menu bar, Node library, graph, Monitor, Inspector, Source strip, and status bar. Panels resize and collapse, and the layout is saved.
- Nodes show their settings, last still, measured render time, and state. Wires show their data type by colour and stroke pattern.
- Node settings moved from popovers to Inspector. With nothing selected, Inspector shows the project seed and what blocks rendering.
- One **Render** button and F5 render what Monitor shows. A full-width bar shows render progress, and Esc cancels. The Source strip holds the clip and the preview range on the left. On the right, directly under Monitor, it holds playback, Render, and Export. Drag the range on the ruler to move, trim, or draw it; the Start and Length fields are gone.
- Rendering is easier to follow. The loader shows one segment per node in the job, filled from the worker's reports, and the status bar names the running node. The clip and range are dithered out and locked during a render. Monitor dims into a dither or static while its picture renders, and the running node shows a scanline.
- Graph editing: insert a node on a wire from its **+** button or by dropping a node on it; let go of a dragged wire on empty canvas to add an already-wired node; drag a wire's end to re-plug or unplug it; compatible sockets light up while you drag. Delete reconnects the chain through the deleted node, and ⌥⌫ leaves the gap. Undo and redo (⌘Z, ⌘⇧Z) now cover every edit, replacing the random-pipeline-only undo.
- Added quick add: double-click the graph or press A, then type a node name.
- Studio commands moved to the in-window menu bar, with ⌘N, ⌘O, ⌘S, ⌘L, and ⌘⇧E. Help › About lists the bundled credits.
- Bundled IBM Plex Mono and Space Grotesk. Node names use sentence case.
- Restyled Studio with a lilac-gray workstation palette, dithered steel-teal title bars for whatever is active, dark readout panels for measured values, and right-angle wires with solder pads.
- Added pixel cursors, lowercase Space Grotesk panel titles, and large node numbers. Menus, panels, and new nodes appear in stepped frames. A running node's icon animates, and a new render briefly overexposes Monitor. The focused panel and selected node cast a deeper shadow.
- Restyled the app as riso print. Display type is printed slightly off register, with a pink second ink. Wires use riso inks and blend where they cross. The frame number is monospace with a pink and cyan split, so the digits don't shift during playback.
- Each fact now has one place. The toolbar is gone: Add node, Random pipeline, Undo, and Redo float in the graph's corner. Inspector no longer repeats the clip, preview settings, or connections. Monitor shows only the picture, with a Changed since render flag over it when needed. Nodes show two settings and hide their footer until they have something to report.
- The render worker reports the running node and the time each node takes.
- Added HUD layer switches and widened the density range. Chroma drift has signed offsets, edge handling, and channel swap.
- Added Glitch events to share a timing plan between Datamosh and Audio glitch. Studio and Hyperopsia share the bitstream processing code.
- Made parameter types and random sampling ranges explicit in the shared catalog.

## 0.4.0 — 2026-12-10

- Added dockable Node settings and Preview panels with resize, collapse, saved layouts, and reset.
- Moved project files and export to the native File menu. Render controls stay accessible when Preview is collapsed.

## 0.3.3 — 2026-12-10

- Removed inline still previews from node cards. The sidebar viewer retains its Node mode.

## 0.3.2 — 2026-12-10

- Raised the pipeline preview limit to five seconds.
- Added on-demand still previews to every node card.

## 0.3.1 — 2026-12-10

- Added **Random pipeline** to replace the graph immediately while keeping the source clip and audio. **Undo** restores the previous graph, layout, and seed.
- Added **Randomize** beside Project seed.
- Moved frontend installs, development, and builds to Bun 1.4.5.

## 0.3.0 — 2026-12-10

- Added still previews for all 12 nodes. Video nodes show a frame, Motion Analysis shows a motion trace, and Audio Glitch shows a waveform.
- Added layout, palette, density, and opacity controls to Hyperopsia HUD.

## 0.2.0 — 2026-12-07

- Added Motion Analysis, Chroma Drift, Generation Loss, Frame Feedback, Autophagia Wake, Video Mix, and Audio Glitch.
- Added node insertion on selected video connections and settings for individual nodes.
- Made Studio the main workflow, removed public treatment CLI commands, and moved experiment dependencies to an optional extra.

## 0.1.0 — 2026-12-07

- First local Apple Silicon build with Source, Hyperopsia HUD, Datamosh, Composite, and Export.
- Added routing before or after the HUD, JSON project save and relink, scrubbable range previews, and cancellable MP4 export.
