# Changelog

## 0.3.2

- Export the current colour or engraving view to editable SVG with
  `viewer.save_svg(path)`. Engravings use a transparent canvas and solid white
  atom and polyhedron silhouettes.
- Use elliptic SVG contact arcs with batched clipping. Reuse opaque occlusion
  masks when ordering transparent faces and edges.
- Correct the depth of widened hatches and edges over atoms in the OpenGL
  engraving view at grazing angles.
- Include a standalone SVG and PNG preview for the supplied K6Ta10.8O30 scene.

See [RELEASE_NOTES_0.3.2.md](RELEASE_NOTES_0.3.2.md) for the full release notes.

## 0.3.1

Changes since the published 0.3.0 release.

- Improve hatch continuity on non-octahedral polyhedra by merging nearly
  coincident vertices for hatch calculations and matching stroke crossings
  along shared edges. Preserve the underlying polyhedron geometry.
- Correct the depth of widened hatch strokes and polyhedron edges in engraving
  mode. Add independent line widths and two hatch antialiasing modes.
- Move hatch planning and GPU data packing to Rust. Move the spatial index
  used for atom contacts and partial scene updates to Rust.
- Let the local build helper find the wheel using the version in
  `pyproject.toml`.

See [RELEASE_NOTES_0.3.1.md](RELEASE_NOTES_0.3.1.md) for the full release notes.

## 0.3.0

Changes since the published 0.2.5 release.

### Performance and rendering

- Move exact transparency ordering and dependency-graph processing to Rust,
  retaining projected-depth ordering and diagnostics.
- Generate and clip polyhedron hatch lines in GLSL, preserving face-direction,
  density and continuity rules.
- Compute atom/face contact arcs analytically in Rust before discretization,
  including short arcs and more accurate boundary endpoints. Batch shared BVH
  ancestor updates.
- Render analytical atomic sphere surfaces with two triangles instead of 720,
  calculating normals and depth in GLSL. Preserve lighting, partial occupancies
  and MSAA; retain mesh rendering for nonorthogonal transforms or unsupported
  shader configurations.
- Submit batched OpenGL drawing commands from Rust and move buffer, texture,
  VAO and framebuffer operations into the native extension. Batch partial
  uploads and avoid intermediate array copies on CPython 3.11 and later.
- Share camera and lighting parameters through a uniform buffer, skip redundant
  uploads and preserve OpenGL state around weighted rendering.
- Render WBOIT accumulation and revealage in one transparent geometry pass on
  drivers supporting independent blending; retain two-pass and sorted fallbacks.

### Fixed

- Preserve opaque destination alpha during straight-alpha blending, including
  Qt framebuffer readback on Windows and light or dark backgrounds.
- Round framebuffer dimensions consistently with Qt at fractional display
  scaling, including odd logical window sizes.
- Preserve external texture bindings during WBOIT allocation and verify the
  active OpenGL context before releasing resources.
- Validate buffer sizes, offsets, payloads and resource counts in the private
  GL binding; retain cleanup and fallback for failed optional GL operations.

### Compatibility and packaging

- Preserve the public Python API, exported names, scene models and host-owned
  crystallographic data. No host migration is required at API level.
- Remove the mandatory PyOpenGL runtime dependency. The bundled Rust/PyO3
  extension and private Qt-resolved binding handle OpenGL operations;
  PyOpenGL remains an optional test dependency.
- Retain CPython 3.10+ and desktop OpenGL 3.3 core as minimum API targets.
- Build platform-specific ABI3 wheels with Maturin and include Rust dependency
  licenses. Provide an offline local build helper with automatic MSVC detection.
- Extend numerical, rendering, fallback, resource-lifecycle and host-API tests.

## 0.2.5 - 2026-10-19

Changes since the published 0.2.4 release:

- Add indexed external polyhedron opacity updates without mesh rebuilds.
- Sort transparent faces and physical edges together using projected overlap
  depth, preserving native Qt MSAA without depth peeling or supersampling.
- Add independent per-widget WBOIT-during-rotation and permanent WBOIT options
  through Shift + right-button menu and trailing DisplayOptions fields.
- Permanent WBOIT takes priority; rotation-only mode returns to sorted rendering
  on release or after 150 ms of external orientation inactivity. Preserve signals,
  ordinary pan/zoom and engraving; include nonfatal fallback and resource limits.
- Cache world geometry/material keys/normals; prune projected candidates and
  bound clipping batches. Index atoms/polyhedron bounds and cache contact frames.
- Make opacity-only state lazy, update host polyhedron styles locally and cache
  legend entries using visible components.
- Validate integer indices, GPU float32 input/derived ranges and invertible,
  well-conditioned orientations; stabilize very large occupancy weights.
- Free resources on shader failures and scene clear; restore normal close/show.
- Add state, fault, GL lifecycle and numerical regressions, plus separate CPU,
  GPU, frame-interval and dense-graph diagnostics. Dependencies are unchanged.

See RELEASE_NOTES_0.2.5.md for the complete release relative to GitHub 0.2.4.

## 0.2.4 - 2026-10-13

Changes since 0.2.3:

- Instance camera-facing atom outlines, coloured half-bonds, polyhedron fill
  triangles, physical edges and engraving bonds using shared meshes.
- Keep geometry resident during camera changes; update edge sorting through
  compact index lists and split large texture buffers at driver limits.
- Add atomic indexed external updates for atom positions/visibility and
  polyhedron replacement, with effective-state getters and reset.
- Patch affected atom records and existing adjacent bonds; give modified
  polyhedra independent buffers and refresh dependent section/hatch caches.
- Match atom/face intersection curves to the face colour in coloured mode,
  including polyhedron colour overrides; retain black ink in engraving mode.
- Refresh contact colours after display-mode, style or polyhedron changes.
- Preserve input Scene, camera, existing API/models, line widths, intact-polygon
  hatching and OpenGL 3.3 support. Add documentation and an external-control example.

## 0.2.3 - 2026-10-06

### Performance

- Render atoms with one indexed unit-sphere mesh and one compact instance
  record per visible atom using `glDrawElementsInstanced`.
- Replace repeated per-vertex centre, radius, colour and occupancy data with
  144-byte instance records; keep the shared mesh and index buffers resident
  during atom scale, colour, occupancy visibility and scene changes.
- Remove individual CPU sphere tessellation and the per-atom mesh cache.

### Compatibility

- Preserve the public scene models, viewer aliases, display options, style
  overrides, orientation synchronization and interaction signals.
- Keep OpenGL 3.3 core and GLSL 330 requirements, with 13 attribute locations
  and no new dependencies or native extension.
- Preserve the original sphere triangles and normals, mixed/partial occupancy
  materials, hidden occupancy sectors, external atoms, colour and engraving
  modes, and the existing outline/intersection/hatching passes.
- Release and recreate mesh, index and instance buffers with viewer context
  cleanup/reinitialization.

## 0.2.2 - 2026-10-01

### Fixed

- Individual polyhedron visibility changes now filter resident face, edge and
  atom/face-intersection ranges at draw time, instead of rebuilding their
  geometry and re-uploading the complete buffers.
- Apply the same visibility selection to opaque and transparent faces, edges,
  hatching and intersection contours, including multiple polyhedra sharing a
  site key.

### Performance

- Cache engraving hatching separately for each polyhedron. Reuse GPU buffers
  when the view and effective division count are unchanged; rebuild only the
  affected polyhedra when visible depth extrema alter the density.
- Preserve the original hatching algorithms and density/GRIP normalization
  over visible polyhedra. Keep at most four CPU density variants per polyhedron
  for the current view; discard them when the view or scene changes.
- Vectorize finite-face clipping of sphere/face section segments while keeping
  the original 160-sample circles and boundary tolerance.
- Defer intersection and hatching preparation until their layers are visible.
- Release per-polyhedron hatching GPU resources on scene replacement/clearing
  and context cleanup; recreate them when needed.

### Compatibility

- Keep all public scene models, display options, style overrides, viewer aliases
  and orientation/interaction signals unchanged. Hosts using the existing
  0.2.x API do not need integration changes.

## 0.2.1 - 2026-09-15

### Fixed

- Configure one global OpenGL 3.3 surface format and enable shared OpenGL
  contexts before `QApplication` construction. This prevents stale top-level
  composition after moving or maximising a host window on mixed-DPI screens.
- Release GPU resources when Qt destroys a viewer context and rebuild every
  buffer and shader when a new context is initialised.
- Reduce stair-stepping with 8-sample multisampling and pixel-coverage
  antialiasing for polyhedron edges, hatching, bonds and atom contours.
- Double the period of the dashed unit-cell box while preserving the 2:1
  dash-to-gap ratio.

## 0.2.0 - 2026-09-14

### Changed

- Replaced the legacy QPainter viewer backend with an OpenGL 3.3 renderer using
  a real depth buffer while preserving the existing `UnitCellViewer` and
  `CrystalCanvas` public API.
- `UnitCellViewer`, `CrystalCanvas` and `OpenGLUnitCellViewer` now resolve to
  the same OpenGL-backed widget.
- Render coloured atoms as real 3D spheres and coloured bonds as 3D cylinders;
  engraving bonds remain thin grayscale screen-space lines.
- Keep occupancy sectors camera-facing; unoccupied or hidden occupancy is shown
  in white. Engraving atoms use flat monochrome fills, with dashed outlines for
  partial occupancy.
- Render unit-cell edges with the original dashed style in both colour and
  engraving modes.
- Render polyhedron edges from shared edge geometry and offset them along the
  exterior dihedral bisector so outlines remain visible at obtuse face angles.
- Reduced coloured bond thickness by a factor of three for realistic crystal
  structures.

### Added

- Depth-buffered occlusion between atoms, bonds and polyhedron faces.
- Transparent polyhedron faces with stable screen-space outlines independent of
  driver-specific wide-line support.
- Depth-tested atom outlines and atom/polyhedron-face intersection contours in
  both colour and engraving modes.
- Dynamic engraving hatching that updates with rotation while reusing the
  original 0.1.0 hatching algorithms.
- An explicit `OpenGLUnitCellViewer` name alongside the compatibility aliases.

### Fixed

- Corrected local overlap between spheres, bonds and polyhedron faces that could
  not be represented reliably by whole-primitive painter ordering.
- Fixed hatching disappearing on newly visible faces during rotation.
- Fixed z-fighting between hatching and its supporting face.
- Fixed polyhedron edge outlines becoming partially hidden, including at obtuse
  dihedral angles.
- Fixed atom outlines and atom/face intersection contours appearing on top of
  transparent faces instead of underneath them.
- Avoided unsupported `glLineWidth()` values by expanding important lines into
  screen-space quads in a geometry shader.

### Performance

- Cached sphere, cylinder and face tessellation instead of rebuilding geometry
  during interactive rotation.
- Uploaded static geometry to GPU buffers and moved orientation changes to
  shader uniforms.
- Split render caches so display switches do not rebuild the complete scene.
- Made polyhedron visibility a draw-only toggle instead of an expensive geometry
  rebuild.
- Added broad-phase filtering for atom/face intersection calculations.

### Compatibility

- Preserved scene models, display options, style overrides, orientation events,
  interaction signals and existing construction/import paths.
- Moved the original hatching and screen-drag helper algorithms into shared
  helpers and reused them directly from the OpenGL renderer.

## 0.1.0 - 2026-09-11

- Added immutable input models for caller-supplied atoms, bonds, unit cells,
  basis vectors and ready polyhedra.
- Added native PySide6 rendering with depth ordering, colour and monochrome
  atoms, mixed occupancies, bonds, cell edges and basis arrows.
- Added polyhedron hatching, including intact quadrilateral faces with
  `2x + 1` strokes and direction transport through real shared edges.
- Added left-button rotation with complete orientation-matrix events,
  right-button panning, wheel zoom and a switch for disabling rotation.
- Added global display options and copied per-site style overrides.
- Set polyhedra to hidden by default.
