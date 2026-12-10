# Changelog

## Unreleased

- Moved node controls into popovers. Preview is the only docked panel.
- Added HUD layer switches and widened the density range. Chroma Drift has signed offsets, edge handling, and channel swap.
- Added Glitch Events to share a timing plan between Datamosh and Audio Glitch. Studio and Hyperopsia share the bitstream processing code.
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
