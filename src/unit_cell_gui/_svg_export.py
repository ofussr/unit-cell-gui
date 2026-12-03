"""Vector export from the same scene and camera as the OpenGL widget."""

from dataclasses import dataclass
from itertools import groupby
from math import atan2, cos, degrees, pi, sin, tau
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PySide6.QtCore import QBuffer, QIODevice, QPointF, QRect, QSaveFile, QSize, Qt
from PySide6.QtGui import QPainter, QPainterPath, QPen, QPolygonF

from ._contacts import native_curves
from ._ucg_native import SvgVisibility, contact_curve_spans
from .gl_geometry import indexed_cylinder_mesh, indexed_sphere_mesh

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)


def _number(value):
    return f"{float(value):.5f}".rstrip("0").rstrip(".") or "0"


def _point(point):
    return f"{_number(point[0])},{_number(point[1])}"


def _polygon(points):
    return "M" + " L".join(map(_point, points)) + " Z"


def _ellipse_path(curve):
    center = curve[:2]
    u, v = curve[3:5], curve[6:8]
    lo, hi = curve[9:]
    axes = np.column_stack((u, v))
    directions, radii, _ = np.linalg.svd(axes)
    rx, ry = radii
    if rx < 1e-4:
        return None

    def point(theta):
        return _point(center + cos(theta) * u + sin(theta) * v)

    if ry < 1e-4:
        # A face viewed edge-on projects to a line with possible reversals.
        direction = directions[:, 0]
        extremum = atan2(v @ direction, u @ direction) % pi
        turns = [a for a in (extremum, extremum + pi) if lo < a < hi]
        return "M" + " L".join(point(a) for a in (lo, *turns, hi))

    angle = degrees(atan2(directions[1, 0], directions[0, 0]))
    sweep = int(np.linalg.det(axes) > 0)
    ellipse = " ".join(map(_number, (rx, ry, angle)))

    def arc(start, end):
        return f" A{ellipse} {int(end - start > pi)} {sweep} {point(end)}"

    path = "M" + point(lo)
    if hi - lo >= tau - 1e-12:
        mid = (lo + hi) / 2
        return path + arc(lo, mid) + arc(mid, hi) + " Z"
    return path + arc(lo, hi)


def _colour(rgb):
    return "#{:02x}{:02x}{:02x}".format(*np.rint(np.clip(rgb, 0, 1) * 255).astype(int))


def _with_bias(polygons, bias):
    return [(points + [0, 0, bias]).tolist() for points in polygons]


def _stroke_footprint(first, second, width, normals):
    """Match the solid part of the screen-space expanded OpenGL line."""
    direction = second[:2] - first[:2]
    length = np.linalg.norm(direction)
    if length <= 1e-8:
        return None
    along = direction * (0.5 * width / length)
    across = np.array([-along[1], along[0]])

    def corner(point, offset):
        z = point[2] + min((-np.dot(n[:2], offset) / n[2] for n in normals), default=0.0)
        return [*(point[:2] + offset), z]

    base = np.array([corner(first, -along - across), corner(second, along - across),
                     corner(second, along + across), corner(first, -along + across)])
    if not normals:
        return [base], None
    base[:, 2] = [first[2], second[2], second[2], first[2]]
    gradient = direction * ((second[2] - first[2]) / ((length + width) * length))
    cutoff = [*gradient, first[2] - np.dot(gradient, base[0, :2])]
    bands = (-1, 0, 1) if len(normals) > 1 else (-1, 1)
    strips = [
        np.array([corner(first, -along + a * across), corner(second, along + a * across),
                  corner(second, along + b * across), corner(first, -along + b * across)])
        for a, b in zip(bands, bands[1:])
    ]
    return strips, cutoff


@dataclass
class _Paint:
    polygons: list
    elements: list
    colour: str
    layer: str
    opacity: float = 1.0
    atom: bool = False
    owner: int | None = None
    atom_limit: list | None = None


class _SvgFrame:
    def __init__(self, viewer):
        self.viewer = viewer
        self.scene = viewer._display_scene
        self.width, self.height = max(1, viewer.width()), max(1, viewer.height())
        self.scale = viewer._screen_scale()
        self.orientation = np.asarray(viewer.orientation, dtype=float)
        self.matrix = np.diag((self.scale, -self.scale, self.scale)) @ self.orientation
        self.offset = np.array([self.width * .5 + viewer.pan_x, self.height * .5 + viewer.pan_y, 0.])
        self.clip_depth = max(4.0 * self.scene.base_radius, 1.0) * self.scale
        self.orthogonal = np.allclose(self.orientation @ self.orientation.T, np.eye(3), atol=2e-6, rtol=0.)
        self.opaque = []
        self.ink = []
        self.contacts = []
        self.translucent = []
        self.root = ET.Element(f"{{{SVG_NS}}}svg", {
            "width": str(self.width), "height": str(self.height), "overflow": "hidden",
            "viewBox": f"0 0 {self.width} {self.height}", "version": "1.1",
        })
        self.defs = ET.SubElement(self.root, "defs")
        self.gradient_ids = {}
        self.feather_ids = {}
        self.clip_count = 0

    def project(self, world):
        return np.asarray(world) @ self.matrix.T + self.offset

    def polygon(self, points, colour, layer, opacity=1.0):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if len(points) < 3:
            return
        render = self.opaque if opacity == 1.0 else self.translucent
        render.append(_Paint([points.tolist()], [("path", {"d": _polygon(points), "fill": colour})],
                             colour, layer, opacity))

    def stroke(self, first, second, colour, width, layer, *, normals=(), z_bias=0., owner=None,
               opacity=1., transparent=False, atom_guard=False):
        first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
        feather = self.viewer.engraving and (
            layer == "polyhedron-edges" or
            (layer == "hatching" and self.viewer.hatch_antialiasing == "classic")
        )
        drawn_width = width + 2.5 if feather else width
        footprint = _stroke_footprint(first, second, drawn_width, normals)
        if footprint is None or opacity <= 0.:
            return
        polygons, cutoff = footprint
        if cutoff is not None:
            cutoff[2] += z_bias
        line = {"x1": _number(first[0]), "y1": _number(first[1]),
                "x2": _number(second[0]), "y2": _number(second[1]),
                "stroke": colour, "stroke-width": _number(width), "stroke-linecap": "square"}
        if feather:
            axis = second[:2] - first[:2]
            length = np.linalg.norm(axis)
            dx, dy = axis / length
            transform = "matrix(" + " ".join(_number(x) for x in (dx, dy, -dy, dx, *first[:2])) + ")"
            line.update(x1="0", y1="0", x2=_number(length), y2="0",
                        transform=transform, stroke=self.feather(colour, width, drawn_width),
                        **{"stroke-width": _number(drawn_width)})
        paint = _Paint(_with_bias(polygons, z_bias), [("line", line)], colour, layer, opacity,
                       owner=owner, atom_limit=cutoff if atom_guard else None)
        (self.translucent if transparent else self.ink).append(paint)

    def feather(self, colour, width, drawn_width):
        key = (colour, width)
        if key not in self.feather_ids:
            identifier = f"line-feather-{len(self.feather_ids)}"
            gradient = ET.SubElement(self.defs, "linearGradient", {
                "id": identifier, "gradientUnits": "userSpaceOnUse",
                "x1": "0", "x2": "0", "y1": _number(-drawn_width / 2),
                "y2": _number(drawn_width / 2),
            })
            left = (drawn_width - width) / (2 * drawn_width)
            for position, opacity in (
                (0., 0.), (.25 * left, .15625), (.75 * left, .84375), (left, 1.),
                (1. - left, 1.), (1. - .75 * left, .84375), (1. - .25 * left, .15625), (1., 0.),
            ):
                ET.SubElement(gradient, "stop", {
                    "offset": _number(position), "stop-color": colour, "stop-opacity": _number(opacity),
                })
            self.feather_ids[key] = identifier
        return f"url(#{self.feather_ids[key]})"

    def engraving_fills(self, layer, elements):
        if elements:
            group = ET.SubElement(self.root, "g", {"data-layer": layer, "fill": "#ffffff"})
            for tag, attrs in elements:
                ET.SubElement(group, tag, attrs)

    def gradient(self, colour):
        gradient_id = self.gradient_ids.get(colour)
        if gradient_id is None:
            gradient_id = f"atom-light-{len(self.gradient_ids)}"
            self.gradient_ids[colour] = gradient_id
            gradient = ET.SubElement(self.defs, "radialGradient", {
                "id": gradient_id, "gradientUnits": "userSpaceOnUse",
                "cx": "-0.15", "cy": "-0.17", "r": "1.18", "fx": "-0.30", "fy": "-0.29",
            })
            rgb = np.array([int(colour[i:i+2], 16) for i in (1, 3, 5)]) / 255.
            for offset, lighting, highlight in (("0", 1., .17), (".4", .95, .015),
                                                  (".76", .73, 0.), ("1", .48, 0.)):
                ET.SubElement(gradient, "stop", {
                    "offset": offset, "stop-color": _colour(rgb * lighting + highlight),
                })
        return f"url(#{gradient_id})"

    def atom_elements(self, projection, colours, cumulative):
        transform = "matrix(" + " ".join(_number(x) for x in projection) + ")"
        if self.viewer.engraving:
            return [("circle", {"cx": "0", "cy": "0", "r": "1", "transform": transform})]
        items = []
        start = 0.
        for finish, colour in zip((*cumulative, 1.), (*colours, np.ones(3))):
            finish = float(finish)
            span = finish - start
            if span <= 1e-8:
                continue
            material = self.gradient(_colour(colour))
            attrs = {"fill": material, "transform": transform}
            if span >= 1. - 1e-7:
                items.append(("circle", {"cx": "0", "cy": "0", "r": "1", **attrs}))
            else:
                first = (sin(tau * start), -cos(tau * start))
                last = (sin(tau * finish), -cos(tau * finish))
                items.append(("path", {
                    "d": f"M0,0 L{_point(first)} A1,1 0 {int(span > .5)} 1 {_point(last)} Z",
                    **attrs,
                }))
            start = finish
        return items

    def add_atoms(self):
        if not self.viewer.show_atoms:
            return
        hemispheres = {}
        if not self.orthogonal:
            vertices, normals, triangles = indexed_sphere_mesh()
            triangles = triangles.reshape(-1, 3)
            z_normals = normals[triangles].mean(axis=1) @ np.linalg.inv(self.orientation)[:, 2]
            vertices = vertices[triangles[z_normals > 0.]]
        _, _, view_axes = np.linalg.svd(self.matrix[:2, :], full_matrices=True)
        ellipse = self.matrix[:2, :] @ view_axes[:2].T
        outline_segments = self.viewer._atom_outline_mesh().reshape(-1, 2, 4)
        outlines = self.viewer._build_atom_outline_instances()
        fills = []
        for atom, outline in zip(self.viewer._build_atom_instances(), outlines):
            center, radius = atom[:3], float(atom[3])
            if radius <= 0.:
                continue
            projected = self.project(center)
            if self.orthogonal:
                pixels = radius * self.scale
                resolution = (24, 4) if pixels < 10 else (32, 6) if pixels < 24 else (48, 8)
                if resolution not in hemispheres:
                    hemispheres[resolution] = _hemisphere(*resolution)
                rings = hemispheres[resolution]
                surface = projected + radius * self.scale * rings
            else:
                surface = self.project(center + radius * vertices)
            if self.orthogonal:
                transform = (radius * self.scale, 0., 0., radius * self.scale, *projected[:2])
            else:
                transform = (*((radius * ellipse).T.flatten()), *projected[:2])
            items = self.atom_elements(transform, atom[4:28].reshape(-1, 3), atom[28:])
            if self.viewer.engraving:
                fills.extend(items)
                items = []
            owner = len(self.opaque)
            self.opaque.append(_Paint(surface.tolist(), items, "", "atoms", atom=True, owner=owner))
            outline_radius = radius * self.scale + .45
            ring = outline_segments[:, :, 2:] if outline[-1] else outline_segments[:, :, :2]
            outline_points = np.repeat(projected[None, None, :], len(ring), axis=0).repeat(2, axis=1)
            outline_points[:, :, :2] += outline_radius * ring * (1., -1.)
            colour = _colour(outline[4:7])
            for first, second in outline_points:
                self.stroke(first, second, colour, .9 if self.viewer.engraving else .95,
                            "atom-outlines", z_bias=self.clip_depth * 2e-5, owner=owner)
        self.engraving_fills("atom-fills", fills)

    def add_bonds(self):
        if not self.viewer.show_bonds:
            return
        if self.viewer.engraving:
            for record in self.viewer._build_engraving_bond_instances():
                first, second = self.project([record[:3], record[4:7]])
                self.stroke(first, second, _colour(record[8:11]), 1.8, "bonds")
            return
        vertices, indices = indexed_cylinder_mesh()
        light = np.array([-.35, .45, .82])
        light /= np.linalg.norm(light)
        for record in self.viewer._build_colour_bond_instances():
            start, radial_u, radial_v, finish = record[:12].reshape(4, 3)
            if np.linalg.norm(radial_u) <= 1e-12:
                continue
            projected = self.project(start + vertices @ np.stack((radial_u, radial_v, finish - start)))
            for first, second in indices.reshape(-1, 2, 3):
                radial = vertices[first, :2].mean(axis=0) @ np.stack((radial_u, radial_v))
                normal = self.orientation @ radial
                if normal[2] < -1e-10:
                    continue
                normal /= max(np.linalg.norm(normal), 1e-12)
                lightness = .34 + .66 * max(0., np.dot(normal, light))
                colour = _colour(record[12:15] * lightness)
                corners = np.unique(np.concatenate((first, second)))
                center = projected[corners].mean(axis=0)
                relative = projected[corners] - center
                order = np.argsort(np.arctan2(relative[:, 1], relative[:, 0]))
                self.polygon(projected[corners[order]], colour, "bonds")

    def add_faces(self):
        if not self.viewer.show_polyhedra:
            return None
        _, opaque, _, translucent, faces, edges, rims, solid = self.viewer._build_static_geometry(include_cell=False)
        silhouettes = {}
        for records, ranges in ((opaque, solid), (translucent, faces)):
            for item in self.viewer._visible_polyhedron_ranges(ranges):
                opacity = self.viewer._polyhedron_opacity(item.poly_index)
                vertices = self.project(item.vertices)
                if _coplanar(vertices):
                    parts = [(vertices, records[item.first, 12:15])]
                else:
                    parts = [
                        (self.project(row[:12].reshape(3, 4)[:, :3]), row[12:15])
                        for row in records[item.first:item.first+item.count]
                    ]
                for points, rgb in parts:
                    if self.viewer.engraving:
                        # Keep the original depth surfaces for the ink pass.
                        self.opaque.append(_Paint([points.tolist()], [], "", "faces"))
                        silhouettes.setdefault(item.poly_index, []).append(points[:, :2].tolist())
                    else:
                        self.polygon(points, _colour(rgb), "faces", opacity)
        # A nonzero compound path fills the union of the projected faces,
        # including nonconvex silhouettes.
        self.engraving_fills("polyhedron-fills", [
            ("path", {"d": _region_path(regions)[0]})
            for regions in silhouettes.values()
        ])
        return edges, self.viewer._visible_polyhedron_ranges(rims)

    def add_rims(self, rims):
        if rims is None:
            return
        edges, ranges = rims
        for item in ranges:
            record = edges[item.first]
            first, second = self.project([record[:3], record[4:7]])
            normals = []
            if self.viewer.engraving:
                for normal in record[8:16].reshape(2, 4)[:, :3]:
                    x, y, z = self.orientation @ normal
                    if z > 1e-6:
                        normals.append(np.array([x, -y, z]))
            alpha = self.viewer._polyhedron_opacity(item.poly_index)
            self.stroke(first, second, _colour(record[16:19]), self.viewer.polyhedron_edge_width_px,
                        "polyhedron-edges", normals=normals, z_bias=self.clip_depth * 1e-5,
                        opacity=alpha, transparent=not self.viewer.engraving, atom_guard=True)

    def add_hatching(self):
        if not self.viewer.show_polyhedra:
            return
        for first, second in self.viewer._build_hatch_geometry().reshape(-1, 2, 11):
            a, b = self.project([first[:3], second[:3]])
            nx, ny, nz = self.orientation @ first[3:6]
            normals = [np.array([nx, -ny, nz])] if abs(nz) > 1e-8 else ()
            self.stroke(a, b, _colour(first[6:9]), self.viewer.hatch_width_px, "hatching",
                        normals=normals, z_bias=self.clip_depth * 1.5e-5, atom_guard=True)

    def add_contacts(self):
        if not (self.viewer.show_atoms and self.viewer.show_polyhedra):
            return
        atoms = self.viewer._get_contact_atoms()
        if not atoms.visible_count:
            return
        updates = self.viewer._scene_updates
        for index, polyhedron in enumerate(self.scene.polyhedra):
            if not self.viewer._polyhedron_visible(polyhedron.site_key, index):
                continue
            colour = (
                "#141414" if self.viewer.engraving else self.viewer._polyhedron_colour(polyhedron).name()
            )
            overridden = updates is not None and index in updates.opacity_overrides
            alpha = self.viewer._polyhedron_opacity(index) if overridden else 1.
            for face, ids, signed in self.viewer._contact_candidates(index, atoms):
                curves = native_curves(
                    face, atoms.centres[ids], atoms.radii[ids], signed, contact_curve_spans,
                )
                if len(curves):
                    projected = curves.copy()
                    projected[:, :3] = self.project(curves[:, :3])
                    projected[:, 3:6] = curves[:, 3:6] @ self.matrix.T
                    projected[:, 6:9] = curves[:, 6:9] @ self.matrix.T
                    self.contacts.append((colour, alpha, projected))

    def paint_contacts(self, visibility):
        if not self.contacts:
            return
        width = 1. if self.viewer.engraving else .95
        curves = np.concatenate([batch for _, _, batch in self.contacts], axis=0, dtype="<f8")
        masks = iter(visibility.clip_arcs(curves.tobytes(), width, self.clip_depth * 7.5e-6))
        for colour, alpha, batch in self.contacts:
            for curve in batch:
                mask = next(masks)
                if mask == []:
                    continue
                path = _ellipse_path(curve)
                if path is None:
                    continue
                attrs = {
                    "data-layer": "atom-face-contacts", "d": path, "fill": "none",
                    "stroke": colour, "stroke-width": _number(width), "stroke-linecap": "square",
                }
                if alpha < 1.:
                    attrs["opacity"] = _number(alpha)
                if mask is not None:
                    attrs["clip-path"] = self.clip_path(mask, simplify=True)
                ET.SubElement(self.root, "path", attrs)

    def clip_path(self, regions, *, simplify):
        clip_id = f"paint-clip-{self.clip_count}"
        self.clip_count += 1
        clip = ET.SubElement(self.defs, "clipPath", {"id": clip_id, "clipPathUnits": "userSpaceOnUse"})
        data, fill_rule = _region_path(regions, simplify=simplify)
        ET.SubElement(clip, "path", {"d": data, "clip-rule": fill_rule})
        return f"url(#{clip_id})"

    def paint(self, item, visibility):
        visible = visibility.clip(item.polygons, item.owner, item.atom_limit)
        if visible == []:
            return
        attrs = {"data-layer": item.layer}
        if item.opacity < 1.:
            attrs["opacity"] = _number(item.opacity)
        if visible is not None:
            attrs["clip-path"] = self.clip_path(visible, simplify=item.atom)
        group = ET.SubElement(self.root, "g", attrs)
        for tag, options in item.elements:
            ET.SubElement(group, tag, options)

    def paint_regions(self, item, regions, *, simplify=False):
        if regions:
            data, fill_rule = _region_path(regions, simplify=simplify, preserve_area=True)
            ET.SubElement(self.root, "path", {
                "data-layer": item.layer, "d": data, "fill": item.colour,
                "fill-rule": fill_rule, "opacity": _number(item.opacity),
            })

    def paint_ink(self, visibility):
        for key, items in groupby(self.ink, lambda item: (item.layer, item.colour, item.owner, item.opacity)):
            layer, _, _, opacity = key
            if layer == "atom-outlines" and opacity == 1.:
                regions = []
                for item in items:
                    regions.extend(self.visible_regions(item, visibility, item.polygons))
                self.paint_regions(item, regions)
            else:
                for item in items:
                    self.paint(item, visibility)

    @staticmethod
    def visible_regions(item, visibility, polygons):
        regions = visibility.clip(polygons, item.owner, item.atom_limit)
        return regions if regions is not None else [[p[:2] for p in poly] for poly in polygons]

    def render(self):
        if not self.viewer.engraving:
            ET.SubElement(self.root, "rect", {
                "width": str(self.width), "height": str(self.height),
                "fill": self.viewer.palette().base().color().name(),
            })
        rims = self.add_faces()
        # The OpenGL depth test gives coplanar opaque fragments to the first
        # draw. The same order also gives the opaque owners stable IDs.
        if not self.viewer.engraving:
            self.add_bonds()
        self.add_contacts()
        self.add_atoms()
        if self.viewer.engraving:
            self.add_bonds()
            self.add_hatching()
        self.add_rims(rims)

        for owner, item in enumerate(self.opaque):
            item.owner = owner
        visibility = SvgVisibility([(item.atom, item.polygons) for item in self.opaque])
        if not self.viewer.engraving:
            for item in reversed(self.opaque):
                self.paint(item, visibility)
        self.paint_contacts(visibility)
        self.paint_ink(visibility)
        self.paint_translucent(visibility)
        self.overlay()
        return ET.tostring(self.root, encoding="utf-8", xml_declaration=True)

    def paint_translucent(self, visibility):
        layers = [(item, polygon) for item in self.translucent for polygon in item.polygons]
        footprints = [(polygon, item.atom_limit) for item, polygon in layers]
        for index, regions in visibility.order_translucent(footprints):
            self.paint_regions(layers[index][0], regions, simplify=True)

    def overlay(self):
        from PySide6.QtSvg import QSvgGenerator

        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        generator = QSvgGenerator(QSvgGenerator.SvgVersion.Svg11)
        generator.setOutputDevice(buffer)
        generator.setSize(QSize(self.width, self.height))
        generator.setViewBox(QRect(0, 0, self.width, self.height))
        painter = QPainter(generator)
        try:
            painter.setFont(self.viewer.font())
            painter.setPen(QPen(self.viewer._foreground_colour()))
            self.viewer._draw_scene_overlays(painter, include_fps=False)
        finally:
            painter.end()
            buffer.close()
        overlay = ET.fromstring(bytes(buffer.data()))
        group = ET.SubElement(self.root, "g", {"data-layer": "annotations"})
        for node in overlay:
            if node.tag.rsplit("}", 1)[-1] in ("g", "defs"):
                group.append(node)


def _signed_area(points):
    return sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(points, points[1:] + points[:1]))


def _region_path(regions, *, simplify=False, preserve_area=False):
    oriented = [loop if _signed_area(loop) > 0. else loop[::-1] for loop in regions]
    if not simplify or len(oriented) < 2:
        return " ".join(map(_polygon, oriented)), "nonzero"
    path = QPainterPath()
    path.setFillRule(Qt.FillRule.WindingFill)
    for loop in oriented:
        path.addPolygon(QPolygonF([QPointF(*p) for p in loop]))
        path.closeSubpath()
    simplified = path.simplified()
    loops = [[(point.x(), point.y()) for point in polygon]
             for polygon in simplified.toSubpathPolygons()]
    if preserve_area:
        # The input tiles partition the visible region. Qt can discard small
        # tiles while merging nearly coincident edges in large masks.
        source_area = sum(map(_signed_area, oriented))
        merged_area = abs(sum(map(_signed_area, loops)))
        if abs(source_area - merged_area) > 1e-4:
            return " ".join(map(_polygon, oriented)), "nonzero"
    return " ".join(map(_polygon, loops)), "evenodd"

def _coplanar(points):
    normal = np.cross(points[1] - points[0], points[2] - points[0])
    length = np.linalg.norm(normal)
    return length > 1e-12 and np.max(np.abs((points - points[0]) @ normal)) <= length * 1e-6


def _hemisphere(sectors, steps):
    """A polar front mesh for depth clipping, with analytic vector silhouettes."""
    angles = np.arange(sectors) * tau / sectors
    meridians = np.arange(1, steps + 1) * (np.pi / (2 * steps))
    radial = np.sin(meridians)[:, None]
    rings = np.stack((radial * np.cos(angles), radial * np.sin(angles),
                      np.broadcast_to(np.cos(meridians)[:, None], (len(meridians), len(angles)))), axis=2)
    following = np.roll(rings, -1, axis=1)
    center = np.broadcast_to([0., 0., 1.], rings[0].shape)
    cap = np.stack((center, rings[0], following[0]), axis=1)
    bands_first = np.stack((rings[:-1], rings[1:], following[:-1]), axis=2).reshape(-1, 3, 3)
    bands_second = np.stack((following[:-1], rings[1:], following[1:]), axis=2).reshape(-1, 3, 3)
    return np.concatenate((cap, bands_first, bands_second))


def save_svg(viewer, path):
    if viewer._display_scene is None:
        raise ValueError("There is no scene to export.")
    destination = Path(path)
    data = _SvgFrame(viewer).render()
    output = QSaveFile(str(destination))
    if not output.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(output.errorString())
    if output.write(data) != len(data):
        output.cancelWriting()
        raise OSError(output.errorString())
    if not output.commit():
        raise OSError(output.errorString())
