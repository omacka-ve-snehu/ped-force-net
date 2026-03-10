import math
from utils.config import Constants as const
from pathlib import Path
from entities.vector2d import Point2D
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QPainter, QColor, QPen, QBrush, QFont, QPixmap, QPainterPath
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QApplication,
                             QSizePolicy, QGroupBox, QPushButton, QListWidget,
                             QListWidgetItem, QFileDialog, QTabWidget,
                             QCheckBox, QSpinBox, QButtonGroup, QRadioButton,
                             QGridLayout, QSlider, QStyleOption, QStyle, QDialog,
                             QDialogButtonBox, QLineEdit)

class SimulationCanvas(QWidget):
    def __init__(self, sim_a, sim_b):
        super().__init__()
        self.sim_a = sim_a
        self.sim_b = sim_b
        self.active_mode = "Ground Truth" # Options: "Ground Truth", "Model A", "Model B"
        self.overlay_mode = "None"  # Options: None, "Ground Truth", "Model A", "Model B"
        self.get_active_frame = sim_a.get_gt_frame
        self.get_overlay_frame = lambda x: None
        self.active_color, self.overlay_color = const.GT_COLOR, None
        self.scale_factor = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.min_x = 0
        self.min_y = 0
        self.current_frame_idx = 0
        self.filter_pid = -1  # -1 = Show all
        self.show_ids = False
        self.show_vectors = True
        self.background_cache = None

    def set_active(self, active):
        self.active_mode = active
        if active == "Ground Truth":
            self.get_active_frame = self.sim_a.get_gt_frame
            self.active_color = const.GT_COLOR
        elif active == "Model A":
            self.get_active_frame = self.sim_a.get_pred_frame
            self.active_color = const.MODEL_A_COLOR
        elif active == "Model B":
            self.get_active_frame = self.sim_b.get_pred_frame
            self.active_color = const.MODEL_B_COLOR

        if self.active_mode == self.overlay_mode:
            self.get_overlay_frame = lambda x: None
            self.overlay_color = None
        else:
            self.set_overlay(self.overlay_mode)

    def set_overlay(self, overlay):
        self.overlay_mode = overlay
        if overlay == "Ground Truth":
            self.get_overlay_frame = self.sim_a.get_gt_frame
            self.overlay_color = const.GT_COLOR
        elif overlay == "Model A":
            self.get_overlay_frame = self.sim_a.get_pred_frame
            self.overlay_color = const.MODEL_A_COLOR
        elif overlay == "Model B":
            self.get_overlay_frame = self.sim_b.get_pred_frame
            self.overlay_color = const.MODEL_B_COLOR

        if self.active_mode == self.overlay_mode or overlay == "None":
            self.get_overlay_frame = lambda x: None
            self.overlay_color = None

    def update_background_cache(self):
        """Draws static elements (obstacles) once to a Pixmap."""
        self.background_cache = QPixmap(self.size())

        qp = QPainter(self.background_cache)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)

        qp.fillRect(self.rect(), QColor("#228B22"))

        if self.sim_a.gt_scene:
            first_frame = next(iter(self.sim_a.gt_scene.frames.values()))
            self.draw_obstacles(qp, first_frame)
        qp.end()

    def resizeEvent(self, event):
        if self.sim_a.gt_scene:
            self.fit_scene(self.sim_a.gt_scene)
            self.update_background_cache()
        super().resizeEvent(event)

    def paintEvent(self, event):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self.background_cache:
            qp.drawPixmap(0, 0, self.background_cache)
        else:
            qp.fillRect(self.rect(), QColor("#228B22"))
            self.update_background_cache()

        active_frame = self.get_active_frame(self.current_frame_idx)
        overlay_frame = self.get_overlay_frame(self.current_frame_idx)

        # Draw Agents
        if overlay_frame:
            for pid, person in overlay_frame.persons.items():
                is_target = self.filter_pid != -1 and self.filter_pid == pid
                alpha = 255 if is_target else 100
                self.draw_person(qp, person, QColor(*self.overlay_color, alpha), is_ghost=True, is_target=is_target)
                if is_target:
                    self.draw_trajectory(qp, pid, self.get_overlay_frame, QColor(*self.overlay_color, 200))

        if active_frame:
            for pid, person in active_frame.persons.items():
                is_ghost = self.filter_pid != -1 and self.filter_pid != pid
                alpha = 100 if is_ghost else 255
                self.draw_person(qp, person, QColor(*self.active_color, alpha), is_ghost=is_ghost)
                if not is_ghost:
                    if self.filter_pid != -1:
                        self.draw_trajectory(qp, pid, self.get_active_frame, QColor(*self.active_color, 200))
                    self.draw_obstacles(qp, active_frame)

    def draw_arrow(self, qp: QPainter, start: Point2D, end: Point2D, color: QColor):
        """Draws a vector line with an arrowhead, adapted from video_maker.py"""
        qp.setPen(QPen(color, 2))

        start_scr = self.world_to_screen(start)
        end_scr = self.world_to_screen(end)

        qp.drawLine(int(start_scr.x), int(start_scr.y), int(end_scr.x), int(end_scr.y))

        arrow_size = 8  # px
        arrow_angle = math.pi / 6  # 30 degrees

        angle = math.atan2(end_scr.y - start_scr.y, end_scr.x - start_scr.x)

        x1 = end_scr.x - arrow_size * math.cos(angle + arrow_angle)
        y1 = end_scr.y - arrow_size * math.sin(angle + arrow_angle)

        x2 = end_scr.x - arrow_size * math.cos(angle - arrow_angle)
        y2 = end_scr.y - arrow_size * math.sin(angle - arrow_angle)

        qp.drawLine(int(end_scr.x), int(end_scr.y), int(x1), int(y1))
        qp.drawLine(int(end_scr.x), int(end_scr.y), int(x2), int(y2))

    def draw_person(self, qp, person, color, is_ghost, is_target=False):
        pos = self.world_to_screen(person.position)
        radius = 6

        # Draw Body
        qp.setPen(Qt.PenStyle.NoPen)
        qp.setBrush(QBrush(color))
        qp.drawEllipse(int(pos.x - radius), int(pos.y - radius), radius * 2, radius * 2)

        # Draw Goal
        if not is_ghost and person.goal:
            qp.setBrush(Qt.BrushStyle.NoBrush)  # Goals are usually outlines or empty
            qp.setPen(QPen(color, 2))

            # Case A: Point Goal (p1 == p2) -> Draw Rectangle
            if person.goal.p1 == person.goal.p2:
                goal_scr = self.world_to_screen(person.goal.p1)
                r_size = 10
                qp.drawRect(
                    int(goal_scr.x - r_size / 2),
                    int(goal_scr.y - r_size / 2),
                    r_size, r_size
                )
            # Case B: Line Goal (p1 != p2) -> Draw Line
            else:
                g_start = self.world_to_screen(person.goal.p1)
                g_end = self.world_to_screen(person.goal.p2)
                qp.drawLine(int(g_start.x), int(g_start.y), int(g_end.x), int(g_end.y))

        # Draw ID and Vectors
        if self.show_ids and color.getRgb()[:3] == self.active_color:  # removing the alpha channel from the tuple
            qp.setPen(QColor(255, 255, 255, 100 if is_ghost else 255))
            qp.setFont(QFont("Arial", 8))
            qp.drawText(int(pos.x + 8), int(pos.y - 8), str(person.id))

        if not is_ghost and self.show_vectors:
            if person.velocity:
                end_pos = person.position + person.velocity
                self.draw_arrow(qp, person.position, end_pos, QColor(0, 0, 255, 100 if is_target else 255))
            if person.acceleration:
                end_pos = person.position + person.acceleration
                self.draw_arrow(qp, person.position, end_pos, QColor(255, 0, 0, 100 if is_target else 255))

    def draw_trajectory(self, qp, pid, get_frame, color):
        points = []
        for idx in range(self.current_frame_idx):
            frame = get_frame(idx)
            if pid in frame.persons:
                points.append(frame.persons[pid].position)

        if not points or len(points) < 2:
            return

        path = QPainterPath()
        first_point = self.world_to_screen(points[0])
        path.moveTo(first_point.x, first_point.y)

        for point in points[1:]:
            point = self.world_to_screen(point)
            path.lineTo(point.x, point.y)

        pen = QPen(color, 2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        qp.setPen(pen)
        qp.setBrush(Qt.BrushStyle.NoBrush)

        qp.drawPath(path)

    def draw_obstacles(self, qp, frame):
        qp.setPen(QPen(QColor("#666666"), 3))
        for idx, obs in enumerate(frame.obstacles):
            if (self.filter_pid != -1 and
                frame.persons[self.filter_pid].obstacle_mask is not None and
                frame.persons[self.filter_pid].obstacle_mask[idx]):
                obs = frame.persons[self.filter_pid].visible_obstacles[idx]
                p1 = self.world_to_screen(obs.p1)
                p2 = self.world_to_screen(obs.p2)
                qp.setPen(QPen(QColor("#FF0000"), 3))
                qp.drawLine(int(p1.x), int(p1.y), int(p2.x), int(p2.y))
            else:
                p1 = self.world_to_screen(obs.p1)
                p2 = self.world_to_screen(obs.p2)
                qp.setPen(QPen(QColor("#666666"), 3))
                qp.drawLine(int(p1.x), int(p1.y), int(p2.x), int(p2.y))

    def fit_scene(self, scene):
        """Calculates scale and offsets to center the scene in the window."""
        if not scene: return

        bbox_min, bbox_max = scene.bounding_box
        scene_width = bbox_max.x - bbox_min.x
        scene_height = bbox_max.y - bbox_min.y
        if scene_width == 0 or scene_height == 0: return

        self.min_x = bbox_min.x
        self.min_y = bbox_min.y

        # Calculate Scale (fit within the widget, with some padding)
        padding = 40
        available_w = self.width() - padding
        available_h = self.height() - padding

        scale_w = available_w / scene_width
        scale_h = available_h / scene_height

        self.scale_factor = min(scale_w, scale_h)

        # Calculate Centering Offsets
        # This centers the scaled scene within the available space
        drawn_w = scene_width * self.scale_factor
        drawn_h = scene_height * self.scale_factor

        self.offset_x = (self.width() - drawn_w) / 2
        self.offset_y = (self.height() - drawn_h) / 2

        self.update_background_cache()

    def world_to_screen(self, p):
        sx = (p.x - self.min_x) * self.scale_factor + self.offset_x
        sy = self.height() - ((p.y - self.min_y) * self.scale_factor + self.offset_y)   # setting origin at bottom left
        return Point2D(sx, sy)

class RadioButtonGroup(QGroupBox):
    selection_changed = pyqtSignal(str)

    def __init__(self, title, options, default_option=None):
        super().__init__(title)
        self.layout = QVBoxLayout(self)
        self.group = QButtonGroup(self)
        self.buttons = {}

        for label in options:
            radiobutton = QRadioButton(label)
            self.layout.addWidget(radiobutton)
            self.group.addButton(radiobutton)
            self.buttons[label] = radiobutton

        self.group.buttonToggled.connect(self._on_button_toggled)

        self.default_option = default_option
        if default_option and default_option in self.buttons:
            self.buttons[default_option].setChecked(True)

    def _on_button_toggled(self, button, checked):
        if checked:
            self.selection_changed.emit(button.text())

    def set_enabled(self, labels, enabled):
        if type(labels) is not list:
            labels = [labels]
        for label in labels:
            if label in self.buttons:
                self.buttons[label].setEnabled(enabled)
                if self.buttons[label].isChecked() and self.default_option:
                    self.set_checked(self.default_option)

    def set_checked(self, label):
        if label in self.buttons:
            self.buttons[label].setChecked(True)

    def get_checked(self):
        button = self.group.checkedButton()
        return button.text() if button else None

    def reset_to_default(self):
        for label, button in self.buttons.items():
            if self.default_option is None or label != self.default_option:
                self.set_enabled(label, False)
        if self.default_option:
            self.set_checked(self.default_option)

class FileBrowser(QGroupBox):
    file_selected = pyqtSignal(Path)  # Emitted on double click
    scrollbar_style = """
            QScrollBar:vertical { border: none; background: #f0f0f0; width: 8px; margin: 0px; }
            QScrollBar::handle:vertical { background: #cdcdcd; min-height: 20px; border-radius: 4px; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
            QScrollBar:horizontal { border: none; background: #f0f0f0; height: 8px; margin: 0px; }
            QScrollBar::handle:horizontal { background: #cdcdcd; min-width: 20px; border-radius: 4px; }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }
            """

    def __init__(self, title, initial_dir=Path("."), file_pattern="*"):
        super().__init__(title)
        self.current_dir = initial_dir
        self.file_pattern = file_pattern
        self.cached_path = None

        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)

        self.header_layout = QHBoxLayout()
        self.lbl_dir = QLabel(f"Dir: {self.current_dir.name}")
        self.lbl_dir.setStyleSheet("font-size: 10px; color: gray;")

        self.btn_dir = QPushButton("...")
        self.btn_dir.setFixedSize(30, 20)
        self.btn_dir.setToolTip("Change Directory")
        self.btn_dir.clicked.connect(self.change_directory)

        self.header_layout.addWidget(self.lbl_dir)
        self.header_layout.addWidget(self.btn_dir)
        self.layout.addLayout(self.header_layout)

        self.list_widget = QListWidget()
        self.list_widget.setAlternatingRowColors(True)
        self.list_widget.itemDoubleClicked.connect(self.on_item_double_clicked)
        self.list_widget.setStyleSheet(self.scrollbar_style)
        self.layout.addWidget(self.list_widget)

        self.refresh_list()

    def set_list_height(self, height):
        self.list_widget.setFixedHeight(height)

    def change_directory(self):
        directory = QFileDialog.getExistingDirectory(self, "Select Directory", str(self.current_dir))
        if directory:
            self.current_dir = Path(directory)
            self.refresh_list()

    def refresh_list(self):
        self.list_widget.clear()
        if not self.current_dir.exists():
            self.lbl_dir.setText("Dir not found!")
            return

        self.lbl_dir.setText(f"Dir: {self.current_dir.name}")
        for file_path in sorted(self.current_dir.rglob(self.file_pattern)):
            # Show relative path for cleaner display
            display_name = str(file_path.relative_to(self.current_dir))
            item = QListWidgetItem(display_name)
            item.setData(Qt.ItemDataRole.UserRole, str(file_path))
            self.list_widget.addItem(item)

        if self.cached_path:
            self.highlight_item(self.cached_path)

    def highlight_item(self, path):
        self.cached_path = path
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if str(item.data(Qt.ItemDataRole.UserRole)) == str(path):
                item.setBackground(QColor("#d0f0c0"))  # Green
                item.setForeground(QColor("black"))
            else:
                item.setBackground(QBrush())
                item.setForeground(QBrush())
        self.list_widget.clearSelection()

    def on_item_double_clicked(self, item):
        path_str = item.data(Qt.ItemDataRole.UserRole)
        self.file_selected.emit(Path(path_str))

class SceneSelectionList(FileBrowser):
    def __init__(self, initial_dir):
        super().__init__("Scene Selection", initial_dir=Path("./data/datasets"), file_pattern="*.txt")
        self.set_list_height(120)

class ModelSelectionTab(FileBrowser):
    model_selected = pyqtSignal(Path)

    def __init__(self, initial_dir):
        super().__init__("", initial_dir, file_pattern="*.pth")
        self.set_list_height(100)

        self.model_type = QLabel("Model Type: fusion_net")
        self.layout.addWidget(self.model_type)

    def on_item_double_clicked(self, item):
        path_str = item.data(Qt.ItemDataRole.UserRole)
        self.model_selected.emit(Path(path_str))

class ModelSelectionGroup(QGroupBox):
    model_load_requested = pyqtSignal(str, Path)

    def __init__(self, title="Model Selection", initial_dir=Path("./logs")):
        super().__init__(title)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()
        self.tab_a = ModelSelectionTab(initial_dir)
        self.tab_b = ModelSelectionTab(initial_dir)
        self.tabs.addTab(self.tab_a, "Model A")
        self.tabs.addTab(self.tab_b, "Model B")
        layout.addWidget(self.tabs)

        self.tab_a.model_selected.connect(lambda p: self.model_load_requested.emit("A", p))
        self.tab_b.model_selected.connect(lambda p: self.model_load_requested.emit("B", p))

    def highlight_item(self, tab_id, path):
        (self.tab_a if tab_id == "A" else self.tab_b).highlight_item(path)

    def set_model_type(self, tab_id, model_type):
        (self.tab_a.model_type if tab_id == "A" else self.tab_b.model_type).setText(f"Model Type: {model_type}")

class VizOptions(QWidget):
    options_changed = pyqtSignal()
    filter_changed = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.chk_ids = QCheckBox("Show IDs")
        self.chk_vecs = QCheckBox("Show Vectors")
        self.chk_vecs.setChecked(True)
        self.spin_filter = QSpinBox()
        self.spin_filter.setPrefix("Filter ID: ")
        self.spin_filter.setMinimum(-1)
        self.spin_filter.setMaximum(9999)
        self.spin_filter.setValue(-1)
        layout.addWidget(self.chk_ids)
        layout.addWidget(self.chk_vecs)
        layout.addWidget(self.spin_filter)

        self.chk_ids.stateChanged.connect(self.options_changed)
        self.chk_vecs.stateChanged.connect(self.options_changed)
        self.spin_filter.valueChanged.connect(self.filter_changed)

    @property
    def show_ids(self): return self.chk_ids.isChecked()

    @property
    def show_vectors(self): return self.chk_vecs.isChecked()

    @property
    def filter_id(self): return self.spin_filter.value()

    def reset_to_default(self):
        self.chk_ids.setChecked(False)
        self.chk_vecs.setChecked(True)
        self.spin_filter.setValue(-1)

class LoadingOverlay(QWidget):
    """A semi-transparent overlay with a loading message."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.setStyleSheet("background-color: rgba(0, 0, 0, 120);")

        layout = QVBoxLayout(self)
        self.label = QLabel("Loading...", self)
        self.label.setStyleSheet("color: white; font-weight: bold; font-size: 14px;")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.label)
        self.hide()

    def show_loading(self, text="Loading..."):
        self.label.setText(text)
        self.show()
        self.raise_()  # Bring to front
        self.repaint()
        QApplication.processEvents()  # Force UI update

    def hide_loading(self):
        self.hide()

class OverlayContainer(QWidget):
    def __init__(self, content_widget):
        super().__init__()
        self.content = content_widget
        self.content.setParent(self)

        self.overlay = LoadingOverlay(self)
        self.overlay.raise_()

    def resizeEvent(self, event):
        self.content.setGeometry(self.rect())
        self.overlay.setGeometry(self.rect())
        super().resizeEvent(event)

    def sizeHint(self):
        return self.content.sizeHint()

    def minimumSizeHint(self):
        return self.content.minimumSizeHint()

class TimelineTick(QWidget):
    def __init__(self):
        super().__init__()
        self.ticks = []

    def set_ticks(self, ticks):
        self.ticks = ticks
        self.update()

    def paintEvent(self, event):
        opt = QStyleOption()
        opt.initFrom(self)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.style().drawPrimitive(QStyle.PrimitiveElement.PE_Widget, opt, p, self)

        handle_width = 14
        avail_width = self.width() - handle_width
        for ratio, color in self.ticks:
            x = int(ratio * avail_width) + handle_width//2
            pen = QPen(color, 4)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawLine(x, 3, x, self.height() - 3)

class Timeline(QWidget):
    seek_requested = pyqtSignal(int)
    play_toggled = pyqtSignal()

    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        self.btn_play = QPushButton("Play")
        self.btn_play.clicked.connect(self.play_toggled.emit)

        self.stack_container = QWidget()
        self.stack_container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.stack_layout = QGridLayout(self.stack_container)
        self.stack_layout.setContentsMargins(0, 0, 0, 0)

        self.ticks = TimelineTick()
        self.ticks.setFixedHeight(14)
        self.ticks.setStyleSheet("""
            TimelineTick {
                border: 1px solid #333;
                background: #f0f0f0;
                border-radius: 7px;
            }
        """)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self.on_slider_change)
        self.slider.setFixedHeight(14)
        self.slider.setMaximum(0)
        self.slider.setStyleSheet("""
            QSlider::groove:horizontal {
                border: none;
                height: 14px;
                background: transparent;
                margin: 0px;
            }
            QSlider::handle:horizontal {
                background: #5c5c5c;
                border: 1px solid #333;
                width: 12px;
                height: 12px;
                margin: 0px;
                border-radius: 7px;
            }
        """)

        self.stack_layout.addWidget(self.ticks, 0, 0)
        self.stack_layout.addWidget(self.slider, 0, 0)

        self.lbl_frame = QLabel("Frame: 0 / 0")
        self.lbl_frame.setFixedWidth(120)
        self.lbl_frame.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_frame.setStyleSheet("color: #333")

        layout.addWidget(self.btn_play)
        layout.addWidget(self.stack_container, 1)  # Expand
        layout.addWidget(self.lbl_frame)

    def on_slider_change(self, val):
        self.seek_requested.emit(val)
        self.update_label()

    def set_max(self, max_val):
        self.slider.setMaximum(max_val)
        self.update_label()

    def set_value(self, val):
        self.slider.setValue(val)
        self.update_label()

    def update_ticks(self, gt_len, sim_a_len, sim_b_len):
        ticks = []
        slider_max = self.slider.maximum()
        if slider_max <= 0:
            self.ticks.set_ticks(ticks)
            return

        if gt_len > 0:
            ticks.append(((gt_len - 1)/slider_max, QColor(*const.GT_COLOR)))
        if sim_a_len > 0:
            ticks.append(((sim_a_len - 1)/slider_max, QColor(*const.MODEL_A_COLOR)))
        if sim_b_len > 0:
            ticks.append(((sim_b_len - 1)/slider_max, QColor(*const.MODEL_B_COLOR)))

        self.ticks.set_ticks(ticks)

    def update_label(self):
        self.lbl_frame.setText(f"Frame: {self.slider.value()} / {self.slider.maximum()}")

    def set_playing_state(self, is_playing):
        self.btn_play.setText("Pause" if is_playing else "Play")

    def value(self):
        return self.slider.value()

    def maximum(self):
        return self.slider.maximum()

class SceneLoadDialog(QDialog):
    def __init__(self, scene_name, reload, parent=None):
        super().__init__(parent)
        msg = "Reload" if reload else "Load"
        self.setWindowTitle(f"{msg} Scene")

        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QVBoxLayout.SizeConstraint.SetFixedSize)
        layout.setContentsMargins(5, 5, 5, 5)

        lbl = QLabel(f"{msg} scene: {scene_name}?")
        lbl.setStyleSheet("font-weight: bold; margin-bottom: 5px;")
        layout.addWidget(lbl)

        rot_layout = QHBoxLayout()
        rot_layout.addWidget(QLabel("Rotation (degrees):"))
        self.rotation = QLineEdit()
        self.rotation.setText("0.0")
        self.rotation.setPlaceholderText("e.g., 45")
        self.rotation.setFixedWidth(80)
        rot_layout.addWidget(self.rotation)
        rot_layout.addStretch()
        layout.addLayout(rot_layout)

        fdm_layout = QHBoxLayout()
        fdm_layout.addWidget(QLabel("FDM Window Size:"))
        self.fdm = QSpinBox()
        self.fdm.setRange(1, 999)
        self.fdm.setValue(12)
        fdm_layout.addWidget(self.fdm)
        fdm_layout.addStretch()
        layout.addLayout(fdm_layout)

        layout.addSpacing(10)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def get_values(self):
        try:
            rotation = float(self.rotation.text())
        except ValueError:
            rotation = 0.0
        return rotation, self.fdm.value()