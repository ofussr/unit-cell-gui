# unit-cell-gui 0.3.1

Changes since the published [0.3.0 release](https://github.com/ofussr/unit-cell-gui/releases/tag/0.3.0).

## Engraving and polyhedron hatching

- Improve continuity across the shared edges of non-octahedral polyhedra.
  Strokes on neighbouring faces follow the crossings already established on
  those edges. Initial quadrilateral and pentagonal faces use a virtual
  triangle to establish the hatch fan and spacing.
- Merge nearly coincident vertices for hatching calculations. The displayed
  faces and physical edges retain their original geometry.
- Correct depth testing for widened engraving strokes. Hatch strokes follow
  the depth of their face, and physical polyhedron edges use the depths of
  their adjacent faces. This reduces clipping at oblique viewing angles.
- Add three optional keyword arguments to `DisplayOptions` and
  `set_display_options()`. `hatch_antialiasing` selects `classic` (the default
  feathered stroke) or `coverage` (estimated pixel coverage).
  `hatch_width_px` and `polyhedron_edge_width_px` independently control the
  line widths in logical pixels and default to 0.75 and 1.575.

## Performance and packaging

- Calculate hatch density, shared-edge continuity and polyhedron hatch plans
  in Rust, and pack the resulting data for OpenGL there. Octahedral hatching
  keeps its established pattern. GLSL draws the strokes, with a CPU drawing
  fallback.
- Build, query and update the shared spatial index in Rust. Both atom–face
  contact searches and partial scene updates use the index.
- Read the package version from `pyproject.toml` when locating the wheel
  built by the local build helper.

Existing API calls and scene models remain compatible. The package continues to
support CPython 3.10+ and desktop OpenGL 3.3 core.
