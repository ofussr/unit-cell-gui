# unit-cell-gui 0.3.2

Changes since [unit-cell-gui 0.3.1](https://pypi.org/project/unit-cell-gui/0.3.1/).

## Editable SVG export

- Save the current view with `viewer.save_svg(path)` in both colour and
  engraving modes. The export follows the camera and display settings.
- Colour exports preserve mixed atomic occupancies, use SVG gradients for
  sphere shading, and order transparent faces and edges by projected depth.
- Engravings have a transparent canvas with complete white vector silhouettes
  beneath the ink. Hatches, contact arcs and outlines are depth-clipped before
  export.
- Atom–face contacts use elliptic SVG arcs with batched visibility clipping.
  Transparent faces and edges reuse their opaque visibility masks during
  ordering to reduce repeated clipping and unnecessary subdivision.

## Rendering fix

- Fix engraving hatches and polyhedron edges that could show through atoms
  when a face was viewed nearly edge-on. Expanded ink must also pass the atom
  depth test at the original line depth.

The standalone `examples/svg_preview.py` opens the included K6Ta10.8O30 scene
and exports the same view to SVG and PNG for comparison.
