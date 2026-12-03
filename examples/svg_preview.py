"""Standalone SVG and OpenGL preview for the supplied K6Ta10.8O30 structure."""

import json
import sys
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QPushButton, QVBoxLayout, QWidget,
)
from unit_cell_gui import Atom, AtomComponent, Polyhedron, Scene, StyleOverrides, UnitCellViewer

FIXTURE = Path(__file__).with_name("k6ta10.8o30-scene.json")


def load_structure():
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    data = payload["scene"]
    for field, cls in (("atoms", Atom), ("polyhedra", Polyhedron)):
        data[field] = tuple(
            cls(**{**record, "components": tuple(AtomComponent(**c) for c in record["components"])})
            for record in data[field]
        )
    return Scene(**data), payload["orientation"]


class Preview(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SVG export test — K6Ta10.8O30")
        self.resize(960, 760)
        self.scene, self.initial_orientation = load_structure()
        self.viewer = UnitCellViewer()
        self.viewer.set_scene(self.scene)
        self.viewer.set_orientation(self.initial_orientation)
        self.viewer.set_display_options(show_polyhedra=True, engraving=True)

        root = QWidget()
        layout = QVBoxLayout(root)
        controls = QHBoxLayout()
        modes = QComboBox()
        modes.addItem("Engraving", True)
        modes.addItem("Colour", False)
        modes.currentIndexChanged.connect(
            lambda: self.viewer.set_display_options(engraving=modes.currentData())
        )

        sites = QComboBox()
        sites.addItem("All polyhedra", "")
        for key, label in sorted({(p.site_key, p.site_label) for p in self.scene.polyhedra},
                                 key=lambda entry: (entry[1], entry[0])):
            sites.addItem(label, key)
        sites.currentIndexChanged.connect(lambda: self.show_site(sites.currentData()))

        reset = QPushButton("Reset view")
        reset.clicked.connect(self.reset_view)
        save = QPushButton("Save SVG + PNG…")
        save.clicked.connect(self.export_frame)
        controls.addWidget(QLabel("Mode"))
        controls.addWidget(modes)
        controls.addWidget(QLabel("Polyhedra"))
        controls.addWidget(sites)
        controls.addStretch()
        controls.addWidget(reset)
        controls.addWidget(save)
        layout.addLayout(controls)
        layout.addWidget(self.viewer, 1)
        self.setCentralWidget(root)
        self.statusBar()

    def reset_view(self):
        self.viewer.set_scene(self.scene)
        self.viewer.set_orientation(self.initial_orientation)

    def show_site(self, key):
        self.viewer.set_style_overrides(StyleOverrides(
            polyhedron_site_visibility={p.site_key: p.site_key == key for p in self.scene.polyhedra}
            if key else {}
        ))

    def export_frame(self):
        dialog = QFileDialog(self, "Save the current view")
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setNameFilter("SVG drawing (*.svg)")
        dialog.setDefaultSuffix("svg")
        dialog.selectFile("K6Ta10.8O30.svg")
        if not dialog.exec():
            return
        target = Path(dialog.selectedFiles()[0])
        png = target.with_suffix(".png")
        if png.exists() and QMessageBox.question(
            self, "Replace PNG?", f"Replace the existing OpenGL image {png.name}?"
        ) != QMessageBox.StandardButton.Yes:
            return

        try:
            image = self.viewer.grabFramebuffer()
            if image.isNull():
                raise RuntimeError("The OpenGL frame could not be captured.")
            self.viewer.save_svg(target)
            if not image.save(str(png), "PNG"):
                raise OSError(f"Could not save {png}.")
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Export failed", str(error))
            return
        self.statusBar().showMessage(f"Saved {target.name} and {png.name}.", 5000)


def main():
    app = QApplication(sys.argv)
    window = Preview()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
