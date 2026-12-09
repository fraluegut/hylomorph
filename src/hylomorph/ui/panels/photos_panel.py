"""Bottom dock: the chunk's photos, as thumbnails or as a detail table.

- Thumbnails wrap over as many rows as fit; a slider sets their size.
- Details: one row per photo with its alignment quality (tie points,
  reprojection error, track length, pixel size on what it sees), file and
  camera data. Every column sorts, and has its own filter box: text
  matches anywhere; on number columns ``>0.5``, ``<=2``, ``1..3`` or
  ``=40`` compare.
- *Masks* draws each photo's mask over its thumbnail (masked-out parts
  darkened red).
- Both views share one selection; the main window mirrors it on the
  cameras in the 3D view and back.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PySide6.QtCore import (
    QItemSelection,
    QItemSelectionModel,
    QSize,
    QSortFilterProxyModel,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QIcon, QImage, QPixmap, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QSlider,
    QStackedWidget,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from hylomorph.core.chunk import Chunk
from hylomorph.core.image import AlignmentStatus
from hylomorph.ui import thumbnails
from hylomorph.ui.theme import COLORS

ID_ROLE = Qt.ItemDataRole.UserRole
SORT_ROLE = Qt.ItemDataRole.UserRole + 1

#: (key, title, numeric)
COLUMNS = [
    ("name", "Name", False),
    ("status", "Status", False),
    ("mask", "Mask", False),
    ("tie_points", "Tie points", True),
    ("error", "Error (px)", True),
    ("track", "Track length", True),
    ("pixel", "Pixel size", True),
    ("distance", "Distance", True),
    ("resolution", "Resolution", False),
    ("megapixels", "Mpx", True),
    ("file_mb", "File (MB)", True),
    ("camera", "Camera", False),
    ("focal", "Focal (mm)", True),
    ("f_number", "f/", True),
    ("exposure", "Exposure", False),
    ("iso", "ISO", True),
    ("date", "Date", False),
    ("gps", "GPS", False),
    ("altitude", "Altitude (m)", True),
    ("folder", "Folder", False),
]
KEYS = [c[0] for c in COLUMNS]
TIPS = {
    "tie_points": "Tie points of the alignment this photo sees",
    "error": "Mean reprojection error of its tie points: lower is more precise (under 1 px is good)",
    "track": "In how many photos its tie points were found, on average: longer is steadier",
    "pixel": "Size of one photo pixel on what it sees (median distance / focal length): its detail",
    "distance": "Median distance from the camera to what it sees",
}
THUMB_MIN, THUMB_MAX, THUMB_DEFAULT = 40, 256, 104

_icons: dict[tuple[str, bool], QIcon] = {}
_mask_cache: dict[tuple[str, str], np.ndarray | None] = {}


def _thumb_rgb(path: str) -> np.ndarray | None:
    if not thumbnails.is_cached(Path(path)):
        return None
    return thumbnails.thumbnail(Path(path))


def _small_mask(masks_dir: str, image_id: str, shape: tuple[int, int]) -> np.ndarray | None:
    """The photo's mask (True = keep) at a thumbnail's size, cached."""
    key = (masks_dir, image_id)
    if key not in _mask_cache:
        from hylomorph.reconstruction.masks import mask_path

        path = mask_path(Path(masks_dir), image_id)
        small = None
        if path.is_file():
            from PIL import Image as PILImage

            with PILImage.open(path) as im:
                small = (
                    np.asarray(
                        im.convert("L").resize((shape[1], shape[0]), PILImage.Resampling.BILINEAR)
                    )
                    > 127
                )
        _mask_cache[key] = small
    mask = _mask_cache[key]
    if mask is not None and mask.shape != shape:
        from PIL import Image as PILImage

        mask = (
            np.asarray(PILImage.fromarray(mask.astype(np.uint8) * 255).resize((shape[1], shape[0])))
            > 127
        )
    return mask


def _icon(path: str, mask: np.ndarray | None = None, masked_key: bool = False) -> QIcon | None:
    key = (path, masked_key)
    if key in _icons:
        return _icons[key]
    rgb = _thumb_rgb(path)
    if rgb is None:
        return None
    if mask is not None:
        rgb = rgb.astype(np.float32)
        out = ~mask
        rgb[out] = rgb[out] * 0.35 + np.array([200.0, 40.0, 40.0]) * 0.65
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    icon = QIcon(QPixmap.fromImage(image))
    _icons[key] = icon
    return icon


def _placeholder() -> QIcon:
    pixmap = QPixmap(QSize(THUMB_MAX, THUMB_MAX * 3 // 4))
    pixmap.fill(QColor(COLORS["placeholder"]))
    return QIcon(pixmap)


_NUMBER = re.compile(r"^\s*(>=|<=|>|<|=)?\s*(-?\d+(?:\.\d*)?(?:e-?\d+)?)\s*$", re.IGNORECASE)
_RANGE = re.compile(r"^\s*(-?\d+(?:\.\d*)?)\s*\.\.\s*(-?\d+(?:\.\d*)?)\s*$")


def matches(text: str, value, numeric: bool) -> bool:
    """One column filter: text anywhere (case ignored); on numbers also
    ``>x``, ``>=x``, ``<x``, ``<=x``, ``=x`` and ``a..b``."""
    text = text.strip()
    if not text:
        return True
    if numeric:
        rng = _RANGE.match(text)
        number = _NUMBER.match(text)
        if rng or (number and number.group(1)):
            if not isinstance(value, (int, float)) or value is None:
                return False
            if rng:
                lo, hi = sorted((float(rng.group(1)), float(rng.group(2))))
                return lo <= value <= hi
            op, x = number.group(1), float(number.group(2))
            return {
                ">": value > x,
                "<": value < x,
                ">=": value >= x,
                "<=": value <= x,
                "=": abs(value - x) <= 1e-9 * max(1.0, abs(x)) or f"{value:g}" == f"{x:g}",
            }[op]
    return text.lower() in ("" if value is None else str(value)).lower()


class PhotoFilter(QSortFilterProxyModel):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.filters: dict[int, str] = {}
        self.quick = ""
        self.setSortRole(SORT_ROLE)
        self.setSortCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)

    def set_filter(self, column: int, text: str) -> None:
        self.filters[column] = text
        self.invalidateFilter()

    def set_quick(self, text: str) -> None:
        self.quick = text
        self.invalidateFilter()

    def filterAcceptsRow(self, row: int, parent) -> bool:
        model = self.sourceModel()
        if self.quick and self.quick.lower() not in str(model.index(row, 0, parent).data()).lower():
            return False
        for column, text in self.filters.items():
            if text.strip():
                value = model.index(row, column, parent).data(SORT_ROLE)
                if not matches(text, value, COLUMNS[column][2]):
                    return False
        return True


class FilterRow(QWidget):
    """One filter box per column, kept under the header's sections."""

    def __init__(self, table: QTableView, proxy: PhotoFilter) -> None:
        super().__init__(table.parentWidget())
        self.table = table
        self.edits: list[QLineEdit] = []
        for column, (key, title, numeric) in enumerate(COLUMNS):
            edit = QLineEdit(self)
            edit.setPlaceholderText("≷ filter" if numeric else "filter")
            edit.setToolTip(
                f"Filter {title}: "
                + ("text, or >x, <=x, a..b" if numeric else "text anywhere")
                + (f"\n{TIPS[key]}" if key in TIPS else "")
            )
            edit.setClearButtonEnabled(True)
            edit.textChanged.connect(lambda text, c=column: proxy.set_filter(c, text))
            self.edits.append(edit)
        self.setFixedHeight(24)
        header = table.horizontalHeader()
        header.sectionResized.connect(lambda *_a: self.relayout())
        header.sectionMoved.connect(lambda *_a: self.relayout())
        table.horizontalScrollBar().valueChanged.connect(lambda *_a: self.relayout())

    def relayout(self) -> None:
        header = self.table.horizontalHeader()
        offset = self.table.frameWidth() + (
            self.table.verticalHeader().width() if self.table.verticalHeader().isVisible() else 0
        )
        for column, edit in enumerate(self.edits):
            if header.isSectionHidden(column):
                edit.hide()
                continue
            edit.setGeometry(
                offset + header.sectionViewportPosition(column), 0, header.sectionSize(column), 24
            )
            edit.show()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.relayout()

    def clear(self) -> None:
        for edit in self.edits:
            edit.clear()


class PhotosPanel(QWidget):
    image_selected = Signal(str)
    #: Double-click: show the photo large (with its mask).
    image_activated = Signal(str)
    #: Every selected image id, whenever the selection changes.
    selection_changed = Signal(list)
    #: The detail view was opened: the main window fills in the stats.
    details_shown = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._chunk: Chunk | None = None
        self._masked: set[str] = set()
        self._stats: dict[str, object] = {}
        self._units = ""
        self._mask_queue: list[str] = []

        self.model = QStandardItemModel(0, len(COLUMNS), self)
        self.model.setHorizontalHeaderLabels([c[1] for c in COLUMNS])
        for column, (key, _t, _n) in enumerate(COLUMNS):
            if key in TIPS:
                self.model.horizontalHeaderItem(column).setToolTip(TIPS[key])
        self.proxy = PhotoFilter(self)
        self.proxy.setSourceModel(self.model)

        self.grid = QListView()
        self.grid.setModel(self.proxy)
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setFlow(QListView.Flow.LeftToRight)
        self.grid.setWrapping(True)
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setMovement(QListView.Movement.Static)
        self.grid.setUniformItemSizes(True)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.grid.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.grid.doubleClicked.connect(self._activated)

        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setSelectionModel(self.grid.selectionModel())  # one selection for both views
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.horizontalHeader().setSectionsMovable(True)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.doubleClicked.connect(self._activated)
        self.grid.selectionModel().selectionChanged.connect(self._on_selection_changed)

        details = QWidget()
        details_layout = QVBoxLayout(details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        details_layout.setSpacing(0)
        self.filters = FilterRow(self.table, self.proxy)
        self.filters.setParent(details)
        details_layout.addWidget(self.filters)
        details_layout.addWidget(self.table, 1)

        self.stack = QStackedWidget()
        self.stack.addWidget(self.grid)
        self.stack.addWidget(details)

        # toolbar
        self.thumbs_button = QToolButton(text="Thumbnails", checkable=True, checked=True)
        self.details_button = QToolButton(text="Details", checkable=True)
        group = QButtonGroup(self)
        group.setExclusive(True)
        group.addButton(self.thumbs_button)
        group.addButton(self.details_button)
        self.thumbs_button.toggled.connect(lambda on: on and self.set_mode("thumbnails"))
        self.details_button.toggled.connect(lambda on: on and self.set_mode("details"))
        self.size_slider = QSlider(Qt.Orientation.Horizontal)
        self.size_slider.setRange(THUMB_MIN, THUMB_MAX)
        self.size_slider.setValue(THUMB_DEFAULT)
        self.size_slider.setMaximumWidth(160)
        self.size_slider.setToolTip("Thumbnail size")
        self.size_slider.valueChanged.connect(self._apply_size)
        self.show_masks = QCheckBox("Masks")
        self.show_masks.setToolTip("Draw each photo's mask over it (masked-out parts darkened red)")
        self.show_masks.toggled.connect(lambda _on: self._refresh_icons())
        self.quick = QLineEdit()
        self.quick.setPlaceholderText("Find by name…")
        self.quick.setClearButtonEnabled(True)
        self.quick.setMaximumWidth(220)
        self.quick.textChanged.connect(self.proxy.set_quick)
        self.quick.textChanged.connect(lambda _t: self._update_count())
        self.proxy.layoutChanged.connect(self._update_count)
        self.proxy.rowsInserted.connect(lambda *_a: self._update_count())
        self.proxy.rowsRemoved.connect(lambda *_a: self._update_count())
        self.count = QLabel("")
        self.count.setStyleSheet(f"color: {COLORS['text_secondary']};")
        bar = QHBoxLayout()
        bar.setContentsMargins(4, 2, 4, 2)
        bar.addWidget(self.thumbs_button)
        bar.addWidget(self.details_button)
        bar.addSpacing(10)
        bar.addWidget(QLabel("Size:"))
        bar.addWidget(self.size_slider)
        bar.addWidget(self.show_masks)
        bar.addSpacing(10)
        bar.addWidget(self.quick)
        bar.addStretch(1)
        bar.addWidget(self.count)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(bar)
        layout.addWidget(self.stack, 1)
        self._mask_timer = QTimer(self)
        self._mask_timer.setInterval(0)
        self._mask_timer.timeout.connect(self._mask_step)
        thumbnails.loader.ready.connect(self.update_icons)
        self._apply_size(THUMB_DEFAULT)

    # -- public ---------------------------------------------------------------

    @property
    def mode(self) -> str:
        return "details" if self.stack.currentIndex() == 1 else "thumbnails"

    def set_mode(self, mode: str) -> None:
        details = mode == "details"
        self.stack.setCurrentIndex(1 if details else 0)
        self.thumbs_button.setChecked(not details)
        self.details_button.setChecked(details)
        self._apply_size(self.size_slider.value())
        if details:
            QTimer.singleShot(0, self.filters.relayout)
            self.details_shown.emit()
        self._scroll_to_selection()

    def selected_ids(self) -> list[str]:
        """Selected image ids, in view order."""
        indexes = [i for i in self.grid.selectionModel().selectedIndexes() if i.column() == 0]
        indexes.sort(key=lambda i: i.row())
        return [self.proxy.data(i, ID_ROLE) for i in indexes]

    def select_ids(self, image_ids, scroll: bool = True) -> None:
        """Select these photos (from the 3D view): replaces the selection."""
        wanted = set(image_ids)
        shown = {self.proxy.index(r, 0).data(ID_ROLE) for r in range(self.proxy.rowCount())}
        if wanted - shown:  # hidden by the filters: show everything again
            self.quick.clear()
            self.filters.clear()
        selection = QItemSelection()
        for row in range(self.proxy.rowCount()):
            index = self.proxy.index(row, 0)
            if index.data(ID_ROLE) in wanted:
                selection.select(index, self.proxy.index(row, len(COLUMNS) - 1))
        model = self.grid.selectionModel()
        model.select(selection, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        if scroll:
            self._scroll_to_selection()

    def set_masked(self, image_ids: set[str]) -> None:
        """Which photos have a mask."""
        self._masked = set(image_ids)
        for row in range(self.model.rowCount()):
            item = self.model.item(row, KEYS.index("mask"))
            image_id = self.model.item(row, 0).data(ID_ROLE)
            has = image_id in self._masked
            item.setText("yes" if has else "")
            item.setData("yes" if has else "no", SORT_ROLE)
            name = self.model.item(row, 0)
            name.setToolTip("Has a mask (double-click to see it)" if has else name.text())
        self._refresh_icons()

    def set_stats(self, stats: dict[str, object], units: str) -> None:
        """image id -> photo_stats.PhotoStats (aligned photos)."""
        self._stats = dict(stats)
        self._units = units
        for row in range(self.model.rowCount()):
            image_id = self.model.item(row, 0).data(ID_ROLE)
            self._fill_stats(row, self._stats.get(image_id))
        self.model.horizontalHeaderItem(KEYS.index("pixel")).setText(
            f"Pixel size ({units})" if units else "Pixel size"
        )
        self.model.horizontalHeaderItem(KEYS.index("distance")).setText(
            f"Distance ({units})" if units else "Distance"
        )

    def refresh(self, chunk: Chunk | None) -> None:
        selected = set(self.selected_ids())
        masks_dir = chunk.masks_dir if chunk is not None else None
        if masks_dir != getattr(self, "_masks_dir", None):
            self._masks_dir = masks_dir
            for key in [k for k in _icons if k[1]]:
                del _icons[key]
            _mask_cache.clear()
        self._chunk = chunk
        self.model.removeRows(0, self.model.rowCount())
        if chunk is None:
            self._update_count()
            return
        missing = []
        self.proxy.setDynamicSortFilter(False)
        for image in chunk.images.values():
            icon = _icon(str(image.path))
            if icon is None:
                missing.append(image.path)
                icon = _placeholder()
            self.model.appendRow(self._row(image, icon))
        self.proxy.setDynamicSortFilter(True)
        if missing:
            thumbnails.loader.request(missing)
        self.set_masked(self._masked)
        if self._stats:
            self.set_stats(self._stats, self._units)
        if self.mode == "details":
            self.table.resizeColumnsToContents()
            self.filters.relayout()
        if selected:
            self.select_ids(selected, scroll=False)
        self._update_count()

    def update_icons(self) -> None:
        """Thumbnails decoded in the background since the last refresh."""
        self._refresh_icons(only_missing=True)

    def apply_theme(self) -> None:
        self.count.setStyleSheet(f"color: {COLORS['text_secondary']};")
        self._refresh_icons(only_missing=True)

    # -- internals ------------------------------------------------------------

    def _row(self, image, icon: QIcon) -> list[QStandardItem]:
        exif = image.exif
        path = Path(image.path)
        try:
            size = path.stat().st_size / 1e6
        except OSError:
            size = None
        width, height = image.width or exif.width or 0, image.height or exif.height or 0
        status = image.alignment_status
        values = {
            "name": image.name,
            "status": status.value.capitalize(),
            "mask": "",
            "resolution": f"{width} × {height}" if width else "",
            "megapixels": round(width * height / 1e6, 1) if width else None,
            "file_mb": round(size, 2) if size is not None else None,
            "camera": " ".join(x for x in (exif.camera_make, exif.camera_model) if x),
            "focal": exif.focal_length_mm,
            "f_number": exif.f_number,
            "exposure": exif.exposure_time or "",
            "iso": exif.iso,
            "date": exif.datetime_original or "",
            "gps": "yes" if exif.gps_latitude is not None else "",
            "altitude": round(exif.gps_altitude, 1) if exif.gps_altitude is not None else None,
            "folder": str(path.parent),
        }
        items = []
        for key, _title, numeric in COLUMNS:
            value = values.get(key)
            item = QStandardItem(
                "" if value is None else (f"{value:g}" if isinstance(value, float) else str(value))
            )
            item.setData(value if value is not None else (None if numeric else ""), SORT_ROLE)
            if numeric:
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            items.append(item)
        items[0].setIcon(icon)
        items[0].setData(image.id, ID_ROLE)
        items[0].setToolTip(image.name)
        colour = {
            AlignmentStatus.FAILED: COLORS["error"],
            AlignmentStatus.ALIGNED: COLORS["ok"],
        }.get(status)
        if colour:
            items[1].setForeground(QColor(colour))
        return items

    def _fill_stats(self, row: int, stats) -> None:
        def put(key: str, value, text: str) -> None:
            item = self.model.item(row, KEYS.index(key))
            item.setText(text)
            item.setData(value, SORT_ROLE)

        if stats is None:
            for key in ("tie_points", "error", "track", "pixel", "distance"):
                put(key, None, "")
            return
        put("tie_points", stats.tie_points, f"{stats.tie_points:,}")
        put("error", round(stats.error_px, 3), f"{stats.error_px:.2f}")
        put("track", round(stats.track_length, 2), f"{stats.track_length:.1f}")
        put("pixel", stats.pixel_size, f"{stats.pixel_size:.3g}")
        put("distance", stats.distance, f"{stats.distance:.3g}")
        if stats.error_px > 1.0:
            self.model.item(row, KEYS.index("error")).setForeground(QColor(COLORS["warning"]))

    def _apply_size(self, value: int) -> None:
        size = QSize(value, int(value * 0.75))
        self.grid.setIconSize(size)
        self.grid.setGridSize(QSize(value + 18, int(value * 0.75) + 34))
        small = QSize(min(value, 128) // 2 + 16, (min(value, 128) // 2 + 16) * 3 // 4)
        self.table.setIconSize(small)
        self.table.verticalHeader().setDefaultSectionSize(max(small.height() + 4, 22))

    def _refresh_icons(self, only_missing: bool = False) -> None:
        if self._chunk is None:
            return
        masks_on = self.show_masks.isChecked() and bool(self._chunk.masks_dir)
        self._mask_queue = []
        for row in range(self.model.rowCount()):
            item = self.model.item(row, 0)
            image = self._chunk.images.get(item.data(ID_ROLE))
            if image is None:
                continue
            masked = masks_on and image.id in self._masked
            if masked and (str(image.path), True) not in _icons:
                self._mask_queue.append(image.id)
                continue
            icon = _icons.get((str(image.path), masked)) or _icon(str(image.path))
            if icon is not None:
                item.setIcon(icon)
        if self._mask_queue:
            self._mask_timer.start()

    def _mask_step(self) -> None:
        """A few mask overlays per event-loop turn (masks are full-size PNGs)."""
        for _ in range(4):
            if not self._mask_queue or self._chunk is None:
                self._mask_timer.stop()
                return
            image_id = self._mask_queue.pop(0)
            image = self._chunk.images.get(image_id)
            if image is None:
                continue
            rgb = _thumb_rgb(str(image.path))
            if rgb is None:
                continue
            mask = _small_mask(str(self._chunk.masks_dir), image_id, rgb.shape[:2])
            icon = _icon(str(image.path), mask, masked_key=True)
            for row in range(self.model.rowCount()):
                if self.model.item(row, 0).data(ID_ROLE) == image_id and icon is not None:
                    self.model.item(row, 0).setIcon(icon)
                    break

    def _activated(self, index) -> None:
        image_id = self.proxy.index(index.row(), 0).data(ID_ROLE)
        if image_id:
            self.image_activated.emit(image_id)

    def _on_selection_changed(self, *_args) -> None:
        ids = self.selected_ids()
        if ids:
            self.image_selected.emit(ids[0])
        self.selection_changed.emit(ids)
        self._update_count()

    def _scroll_to_selection(self) -> None:
        ids = self.grid.selectionModel().selectedIndexes()
        if ids:
            view = self.table if self.mode == "details" else self.grid
            view.scrollTo(ids[0], QAbstractItemView.ScrollHint.EnsureVisible)

    def _update_count(self) -> None:
        total = self.model.rowCount()
        shown = self.proxy.rowCount()
        selected = len(self.selected_ids())
        text = f"{shown} of {total} photos" if shown != total else f"{total} photos"
        self.count.setText(text + (f" · {selected} selected" if selected else ""))

    def invalidate_masks(self) -> None:
        """Masks changed on disk: redraw overlays from them."""
        for key in [k for k in _icons if k[1]]:
            del _icons[key]
        _mask_cache.clear()
        self._refresh_icons()
