"""Help for a first project: a guide to read and a guided tour.

The guide (Help > Guide) is one page: the steps from photos to the
model and the maps, what each part of the window is for, and what to do
when the computer runs short of memory.

The guided tour (Help > Guided Tour) dims the window and lights one
button or panel at a time with a note beside it. A step on a button
goes on by itself when the button is used, so the tour is followed by
doing; Next goes on without doing it. It is offered once, at the first
start.

Their texts are written here in each language (long texts do not suit
the one-line catalog of ui/i18n.py).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QPainter, QPainterPath, QPen, QRegion
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QTextBrowser,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from hylomorph.ui import i18n

SETTING_OFFERED = "help/tour_offered"
ACCENT = QColor("#FF7A1A")


def _lang() -> str:
    return i18n.current if i18n.current in GUIDE else "en"


# --------------------------------------------------------------------- guide

GUIDE = {
    "en": """
<h2>Hylomorph Studio: a first project</h2>
<p>From photos to a textured model and its maps, in order. Each step uses the one
before; the buttons of a step light up once it can run.</p>
<ol>
<li><b>Add photos</b> (File &gt; Add Photos, or drop them on the viewer). Photos of
the same object or site, each overlapping its neighbours by 60–80 %.</li>
<li><b>Align Photos</b> (Workflow). Finds each photo's position and a first cloud of
tie points. <i>Quick</i> to look, <i>Precise</i> for the final model.</li>
<li><b>Build Dense Cloud</b>. Millions of points from depth maps: the slowest step,
best run with a graphics card.</li>
<li><b>Build Model</b>. A surface (mesh) from the dense cloud.</li>
<li><b>Build Texture</b>. The photos' colour laid on the model.</li>
<li><b>DEM and Orthomosaic</b> (Workflow). Heights and a measured image seen from
above or from any side, exported as GeoTIFF.</li>
<li><b>Export</b> (File): points, model, tiles, maps, the report.</li>
</ol>
<h3>The window</h3>
<ul>
<li><b>Viewer</b> (centre): left drag turns, right drag or wheel zooms, middle drag
moves. The keypad gives the standard views (1 front, 3 right, 7 top).</li>
<li><b>Workspace</b> (left): the project's chunks, photos and results.</li>
<li><b>Panels</b> (bottom): Photos, Console (what each stage is doing), Task Manager,
Quality, Precision.</li>
<li>A stage runs in the background: the window stays free. The button in the
status bar opens its progress; Cancel leaves the project as it was.</li>
</ul>
<h3>When memory runs short</h3>
<ul>
<li>If the RAM is saturated, a window says so: save, then <b>Check and Wait</b>
goes on by itself once memory eases. Closing other heavy programs helps at once.</li>
<li>Large stages (DEM, orthomosaic) run in their own process and work in
smaller pieces when memory is short: slower, but they finish.</li>
<li>Before each main stage a <b>reference save</b> is kept: File &gt; Reference
Saves brings the project back to how it was before that stage.</li>
</ul>
<p>Help &gt; Guided Tour shows each of these buttons on the window itself.</p>
""",
    "es": """
<h2>Hylomorph Studio: un primer proyecto</h2>
<p>De las fotos al modelo texturizado y sus mapas, por orden. Cada paso usa el
anterior; los botones de un paso se activan cuando ya se puede ejecutar.</p>
<ol>
<li><b>Añadir fotos</b> (Archivo &gt; Añadir fotos, o arrástralas al visor). Fotos
del mismo objeto o lugar, cada una solapando un 60–80 % con sus vecinas.</li>
<li><b>Alinear fotos</b> (Flujo de trabajo). Calcula la posición de cada foto y una
primera nube de puntos de enlace. <i>Rápido</i> para ver, <i>Preciso</i> para el
modelo final.</li>
<li><b>Crear nube densa</b>. Millones de puntos a partir de mapas de profundidad:
el paso más lento, mejor con tarjeta gráfica.</li>
<li><b>Crear modelo</b>. Una superficie (malla) a partir de la nube densa.</li>
<li><b>Crear textura</b>. El color de las fotos sobre el modelo.</li>
<li><b>MDE y ortomosaico</b> (Flujo de trabajo). Alturas y una imagen medible vista
desde arriba o desde cualquier lado, exportable como GeoTIFF.</li>
<li><b>Exportar</b> (Archivo): puntos, modelo, teselas, mapas, informe.</li>
</ol>
<h3>La ventana</h3>
<ul>
<li><b>Visor</b> (centro): arrastrar con el izquierdo gira, el derecho o la rueda
acercan, el central desplaza. El teclado numérico da las vistas (1 frente,
3 derecha, 7 planta).</li>
<li><b>Espacio de trabajo</b> (izquierda): bloques, fotos y resultados del proyecto.</li>
<li><b>Paneles</b> (abajo): Fotos, Consola (qué hace cada etapa), Gestor de tareas,
Calidad, Precisión.</li>
<li>Las etapas corren en segundo plano: la ventana sigue libre. El botón de la barra
de estado abre su progreso; Cancelar deja el proyecto como estaba.</li>
</ul>
<h3>Si falta memoria</h3>
<ul>
<li>Si la RAM está muy saturada, una ventana lo avisa: guarda y pulsa <b>Revisar y
esperar</b>, que sigue solo cuando la memoria mejora. Cerrar otros programas pesados
ayuda al momento.</li>
<li>Las etapas grandes (MDE, ortomosaico) corren en su propio proceso y trabajan en
trozos más pequeños si falta memoria: más lento, pero terminan.</li>
<li>Antes de cada etapa principal se hace un <b>guardado de referencia</b>: Archivo
&gt; Guardados de referencia devuelve el proyecto a como estaba antes de esa etapa.</li>
</ul>
<p>Ayuda &gt; Tutorial guiado muestra cada uno de estos botones en la propia ventana.</p>
""",
}


class GuideDialog(QDialog):
    def __init__(self, parent: QWidget | None, start_tour: Callable[[], None] | None) -> None:
        super().__init__(parent)
        self.setWindowTitle(i18n.tr("Guide"))
        self.resize(640, 720)
        text = QTextBrowser()
        text.setOpenExternalLinks(True)
        text.setHtml(GUIDE[_lang()])
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        if start_tour is not None:
            tour = buttons.addButton(i18n.tr("Guided Tour"), QDialogButtonBox.ButtonRole.ActionRole)

            def take_tour() -> None:
                self.accept()
                start_tour()

            tour.clicked.connect(take_tour)
        layout = QVBoxLayout(self)
        layout.addWidget(text)
        layout.addWidget(buttons)


# ---------------------------------------------------------------------- tour


@dataclass
class Step:
    """One stop of the tour. `target` finds what to light (None: a note
    in the middle); `action`: the step goes on when it is triggered."""

    texts: dict[str, tuple[str, str]]  # language -> (title, text)
    target: Callable[[], QRect | None] | None = None
    action: QAction | None = None


def _rect_of(window: QMainWindow, widget: QWidget | None) -> QRect | None:
    if widget is None or not widget.isVisible():
        return None
    top_left = widget.mapTo(window, QPoint(0, 0))
    return QRect(top_left, widget.size())


def action_target(window: QMainWindow, action: QAction) -> Callable[[], QRect | None]:
    """A toolbar button of `action` (the first toolbar showing it)."""

    def find() -> QRect | None:
        for bar in window.findChildren(QToolBar):
            button = bar.widgetForAction(action)
            if button is not None and button.isVisible():
                return _rect_of(window, button)
        return None

    return find


def widget_target(window: QMainWindow, widget: QWidget) -> Callable[[], QRect | None]:
    return lambda: _rect_of(window, widget)


def menu_target(window: QMainWindow, menu_action: QAction) -> Callable[[], QRect | None]:
    """A menu's title in the menu bar."""

    def find() -> QRect | None:
        bar = window.menuBar()
        geo = bar.actionGeometry(menu_action)
        if geo.isEmpty():
            return None
        return QRect(bar.mapTo(window, geo.topLeft()), geo.size())

    return find


class TourOverlay(QWidget):
    """Dims the window but for the lit target; clicks reach the target
    through the hole, so the user can press the button being shown."""

    PAD = 6

    def __init__(self, window: QMainWindow, steps: list[Step]) -> None:
        super().__init__(window)
        self._window = window
        self._steps = steps
        self._index = 0
        self._hole: QRect | None = None
        self._connected: QAction | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        self.bubble = QFrame(self)
        self.bubble.setObjectName("tourBubble")
        self.bubble.setStyleSheet(
            "#tourBubble { background: #1F2329; border: 2px solid #FF7A1A; border-radius: 8px; }"
            "#tourBubble QLabel { color: #E5E7EB; background: transparent; }"
        )
        self.title = QLabel()
        self.title.setStyleSheet("font-weight: bold; font-size: 14px;")
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.TextFormat.RichText)
        self.count = QLabel()
        self.back = QPushButton(i18n.tr("Back"))
        self.next = QPushButton(i18n.tr("Next"))
        self.skip = QPushButton(i18n.tr("End Tour"))
        self.back.clicked.connect(lambda: self.go(self._index - 1))
        self.next.clicked.connect(lambda: self.go(self._index + 1))
        self.skip.clicked.connect(self.close)
        row = QHBoxLayout()
        row.addWidget(self.count)
        row.addStretch(1)
        row.addWidget(self.skip)
        row.addWidget(self.back)
        row.addWidget(self.next)
        box = QVBoxLayout(self.bubble)
        box.addWidget(self.title)
        box.addWidget(self.text)
        box.addLayout(row)
        self.bubble.setFixedWidth(360)

        window.installEventFilter(self)
        # Panels open, close and move: follow the target.
        self._follow = QTimer(self)
        self._follow.setInterval(400)
        self._follow.timeout.connect(self._place)
        self._follow.start()

    # -- steps ------------------------------------------------------------

    def start(self) -> None:
        self.setGeometry(self._window.rect())
        self.show()
        self.raise_()
        self.go(0)

    def go(self, index: int) -> None:
        if index >= len(self._steps):
            self.close()
            return
        self._index = max(0, index)
        step = self._steps[self._index]
        if self._connected is not None:
            try:
                self._connected.triggered.disconnect(self._done_by_user)
            except (RuntimeError, TypeError):
                pass
            self._connected = None
        if step.action is not None:
            step.action.triggered.connect(self._done_by_user)
            self._connected = step.action
        title, text = step.texts.get(_lang(), step.texts["en"])
        self.title.setText(title)
        self.text.setText(text)
        self.count.setText(f"{self._index + 1} / {len(self._steps)}")
        self.back.setEnabled(self._index > 0)
        last = self._index == len(self._steps) - 1
        self.next.setText(i18n.tr("Finish") if last else i18n.tr("Next"))
        self._place()

    def _done_by_user(self, *_args) -> None:
        # The user pressed the lit button: its dialog comes first, then
        # the tour goes on.
        QTimer.singleShot(0, lambda: self.go(self._index + 1))

    # -- geometry -----------------------------------------------------------

    def _place(self) -> None:
        if not self.isVisible():
            return
        self.setGeometry(self._window.rect())
        step = self._steps[self._index]
        rect = step.target() if step.target is not None else None
        self._hole = rect.adjusted(-self.PAD, -self.PAD, self.PAD, self.PAD) if rect else None
        full = QRegion(self.rect())
        self.setMask(full.subtracted(QRegion(self._hole)) if self._hole else full)
        self.bubble.adjustSize()
        self.bubble.move(self._bubble_spot())
        self.raise_()
        self.update()

    def _bubble_spot(self) -> QPoint:
        w, h = self.bubble.width(), self.bubble.height()
        area = self.rect().adjusted(12, 12, -12, -12)
        hole = self._hole
        if hole is None:
            return QPoint(area.center().x() - w // 2, area.center().y() - h // 2)
        # Below the target if there is room, else above, else beside.
        candidates = [
            QPoint(hole.left(), hole.bottom() + 14),
            QPoint(hole.left(), hole.top() - h - 14),
            QPoint(hole.right() + 14, hole.top()),
            QPoint(hole.left() - w - 14, hole.top()),
        ]
        for p in candidates:
            if QRect(p, self.bubble.size()).intersects(hole):
                continue
            if area.contains(QRect(p, self.bubble.size())):
                return p
        p = candidates[0]
        return QPoint(
            min(max(p.x(), area.left()), area.right() - w),
            min(max(p.y(), area.top()), area.bottom() - h),
        )

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        path.addRect(self.rect())
        if self._hole is not None:
            hole = QPainterPath()
            hole.addRoundedRect(self._hole, 6, 6)
            path = path.subtracted(hole)
        painter.fillPath(path, QColor(0, 0, 0, 175))
        if self._hole is not None:
            painter.setPen(QPen(ACCENT, 3))
            painter.drawRoundedRect(self._hole, 6, 6)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self._window and event.type() in (QEvent.Type.Resize, QEvent.Type.Move):
            QTimer.singleShot(0, self._place)
        return False

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        if self._connected is not None:
            try:
                self._connected.triggered.disconnect(self._done_by_user)
            except (RuntimeError, TypeError):
                pass
        self._window.removeEventFilter(self)
        super().closeEvent(event)


def standard_steps(window) -> list[Step]:
    """The first-project tour over MainWindow's own buttons and panels."""
    act = window
    return [
        Step(
            {
                "en": (
                    "Welcome",
                    (
                        "This tour shows the way from photos to a model and its maps. "
                        "Press the lit button to do each step, or <b>Next</b> to only look. "
                        "Esc ends it; Help &gt; Guided Tour starts it again."
                    ),
                ),
                "es": (
                    "Bienvenido",
                    (
                        "Este recorrido enseña el camino de las fotos al modelo y sus mapas. "
                        "Pulsa el botón resaltado para hacer cada paso, o <b>Siguiente</b> "
                        "para solo mirar. Esc lo termina; Ayuda &gt; Tutorial guiado lo repite."
                    ),
                ),
            }
        ),
        Step(
            {
                "en": (
                    "The viewer",
                    (
                        "The project in 3D. Left drag turns, wheel zooms, middle drag moves. "
                        "Photos can be dropped here."
                    ),
                ),
                "es": (
                    "El visor",
                    (
                        "El proyecto en 3D. Arrastrar con el izquierdo gira, la rueda acerca, "
                        "el central desplaza. Puedes soltar fotos aquí."
                    ),
                ),
            },
            widget_target(window, window.documents),
        ),
        Step(
            {
                "en": (
                    "Workspace",
                    "The project's chunks, photos and results. A double click shows one.",
                ),
                "es": (
                    "Espacio de trabajo",
                    "Bloques, fotos y resultados del proyecto. Doble clic para verlos.",
                ),
            },
            widget_target(window, window.workspace_panel),
        ),
        Step(
            {
                "en": (
                    "1. Add photos",
                    (
                        "Choose the photos of the object or site (each overlapping its "
                        "neighbours by 60–80 %)."
                    ),
                ),
                "es": (
                    "1. Añadir fotos",
                    (
                        "Elige las fotos del objeto o lugar (cada una solapando un 60–80 % "
                        "con sus vecinas)."
                    ),
                ),
            },
            action_target(window, act.act_import_photos),
            act.act_import_photos,
        ),
        Step(
            {
                "en": (
                    "2. Align photos",
                    (
                        "Finds where each photo was taken. <i>Quick</i> to look first, "
                        "<i>Precise</i> for the final model."
                    ),
                ),
                "es": (
                    "2. Alinear fotos",
                    (
                        "Calcula desde dónde se hizo cada foto. <i>Rápido</i> para ver primero, "
                        "<i>Preciso</i> para el modelo final."
                    ),
                ),
            },
            action_target(window, act.act_align),
            act.act_align,
        ),
        Step(
            {
                "en": (
                    "3. Dense cloud",
                    (
                        "Millions of points from the aligned photos. The slowest step: it runs "
                        "in the background and the window stays free."
                    ),
                ),
                "es": (
                    "3. Nube densa",
                    (
                        "Millones de puntos a partir de las fotos alineadas. Es el paso más "
                        "lento: corre en segundo plano y la ventana sigue libre."
                    ),
                ),
            },
            action_target(window, act.act_build_dense),
            act.act_build_dense,
        ),
        Step(
            {
                "en": ("4. Model", "A surface (mesh) built from the dense cloud."),
                "es": ("4. Modelo", "Una superficie (malla) creada a partir de la nube densa."),
            },
            action_target(window, act.act_build_mesh),
            act.act_build_mesh,
        ),
        Step(
            {
                "en": ("5. Texture", "The photos' colour laid on the model."),
                "es": ("5. Textura", "El color de las fotos sobre el modelo."),
            },
            action_target(window, act.act_build_texture),
            act.act_build_texture,
        ),
        Step(
            {
                "en": (
                    "6. Maps",
                    (
                        "In Workflow: Build DEM (heights) and Build Orthomosaic (a measured "
                        "image from above or from a side)."
                    ),
                ),
                "es": (
                    "6. Mapas",
                    (
                        "En Flujo de trabajo: Crear MDE (alturas) y Crear ortomosaico (una "
                        "imagen medible desde arriba o desde un lado)."
                    ),
                ),
            },
            menu_target(window, window._workflow_menu.menuAction()),
        ),
        Step(
            {
                "en": (
                    "Panels",
                    (
                        "Console says what each stage is doing; Task Manager lists the stages "
                        "run; Photos, Quality and Precision check the result."
                    ),
                ),
                "es": (
                    "Paneles",
                    (
                        "La Consola dice qué hace cada etapa; el Gestor de tareas lista las "
                        "etapas; Fotos, Calidad y Precisión revisan el resultado."
                    ),
                ),
            },
            widget_target(window, window.bottom_tabs),
        ),
        Step(
            {
                "en": (
                    "Save",
                    (
                        "Save the project often. Before each main stage a reference save is "
                        "kept too: File &gt; Reference Saves goes back to it."
                    ),
                ),
                "es": (
                    "Guardar",
                    (
                        "Guarda el proyecto a menudo. Antes de cada etapa principal se hace "
                        "además un guardado de referencia: Archivo &gt; Guardados de referencia "
                        "vuelve a él."
                    ),
                ),
            },
            action_target(window, act.act_save),
            act.act_save,
        ),
        Step(
            {
                "en": (
                    "Help",
                    "The guide and this tour are here whenever you need them.",
                ),
                "es": (
                    "Ayuda",
                    "La guía y este recorrido están aquí cuando los necesites.",
                ),
            },
            menu_target(window, window._help_menu.menuAction()),
        ),
    ]


def tour_offered() -> bool:
    return bool(QSettings("Hylomorph", "Hylomorph Studio").value(SETTING_OFFERED, False, type=bool))


def set_tour_offered() -> None:
    QSettings("Hylomorph", "Hylomorph Studio").setValue(SETTING_OFFERED, True)
