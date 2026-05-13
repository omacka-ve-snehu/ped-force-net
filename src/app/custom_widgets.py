import math
from enum import Enum
from pathlib import Path
from typing import Optional, Any, Callable
from PyQt6.QtCore import Qt, pyqtSignal, QPointF
from PyQt6.QtGui import QPainter, QColor, QPen, QBrush, QFont, QPainterPath
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QApplication,
                             QSizePolicy, QGroupBox, QPushButton, QListWidget,
                             QListWidgetItem, QFileDialog, QTabWidget,
                             QCheckBox, QSpinBox, QButtonGroup, QRadioButton,
                             QGridLayout, QSlider, QStyleOption, QStyle, QDialog,
                             QDialogButtonBox, QComboBox, QDoubleSpinBox)

from app.simulation import Simulation
from entities.frame import Frame
from entities.person import Person
from entities.scene import Scene
from entities.vector2d import Point2D, closest_point_on_line
from utils.config import Constants as const

class Mode(Enum):
    """Enum defining available view modes."""
    GT = "Ground Truth"
    MODEL_A = "Model A"
    MODEL_B = "Model B"
    NONE = "None"

class SimulationCanvas(QWidget):
    """
    Custom QWidget responsible for rendering the simulation. Handles active and overlay layers, draws scene obstacles,
    agents and their attributes, such as velocity and trajectories.
    """

    def __init__(self, sim_a: Simulation, sim_b: Simulation, parent = None):
        super().__init__(parent)
        self.sim_a = sim_a
        self.sim_b = sim_b

        # state tracking for active/overlay layers
        self.active_mode = Mode.GT
        self.overlay_mode = Mode.NONE
        self.get_active_frame = sim_a.get_gt_frame
        self.get_overlay_frame = lambda x: None
        self.active_color, self.overlay_color = const.GT_COLOR, None

        # variables for scaling world coordinates to screen pixels
        self.scale_factor = 1.0
        self.offset_x, self.offset_y = 0, 0
        self.min_x, self.min_y = 0, 0

        # playback and visualization options
        self.current_frame_idx = 0
        self.filter_pid = -1  # -1 = show all pedestrians
        self.show_ids = False
        self.show_vectors = True

    def set_active(self, mode: Mode):
        """Sets the active layer by assigning active frame getter and active color, synchronizes overlay."""
        self.active_mode = mode

        match mode:
            case Mode.GT:
                self.get_active_frame, self.active_color = self.sim_a.get_gt_frame, const.GT_COLOR
            case Mode.MODEL_A:
                self.get_active_frame, self.active_color = self.sim_a.get_pred_frame, const.MODEL_A_COLOR
            case Mode.MODEL_B:
                self.get_active_frame, self.active_color = self.sim_b.get_pred_frame, const.MODEL_B_COLOR
            case Mode.NONE:
                self.get_active_frame, self.active_color = lambda x: None, None

        self.sync_overlay()

    def set_overlay(self, mode: Mode):
        """Sets the overlay layer by assigning overlay frame getter and overlay color."""
        self.overlay_mode = mode
        self.sync_overlay()

    def sync_overlay(self):
        """If overlay mode equals active mode, draw only active frame."""
        if self.active_mode == self.overlay_mode or self.overlay_mode == Mode.NONE:
            self.get_overlay_frame = lambda x: None
            self.overlay_color = None
            return

        match self.overlay_mode:
            case Mode.GT:
                self.get_overlay_frame, self.overlay_color = self.sim_a.get_gt_frame, const.GT_COLOR
            case Mode.MODEL_A:
                self.get_overlay_frame, self.overlay_color = self.sim_a.get_pred_frame, const.MODEL_A_COLOR
            case Mode.MODEL_B:
                self.get_overlay_frame, self.overlay_color = self.sim_b.get_pred_frame, const.MODEL_B_COLOR
            case Mode.NONE:
                self.get_overlay_frame, self.overlay_color = lambda x: None, None


    def resizeEvent(self, event: Any):
        if self.sim_a.gt_scene:
            self.fit_scene(self.sim_a.gt_scene)
        super().resizeEvent(event)

    def paintEvent(self, event: Any):
        """Main rendering loop."""
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        qp.fillRect(self.rect(), QColor("#228B22"))

        active_frame = self.get_active_frame(self.current_frame_idx)
        overlay_frame = self.get_overlay_frame(self.current_frame_idx)

        # draw overlay layer
        if overlay_frame:
            if not active_frame:
                self.draw_obstacles(qp, overlay_frame)
            self.draw_layer(qp, overlay_frame, self.get_overlay_frame, self.overlay_color, is_overlay=True)

        # draw active layer
        if active_frame:
            self.draw_obstacles(qp, active_frame)
            # check if vision cone representation or obstacle truncation is used
            is_vision_cone = False
            if self.active_mode == Mode.MODEL_A and hasattr(self.sim_a.model, 'model'):
                is_vision_cone = getattr(self.sim_a.model.model, 'static_obs_fts', False)
            elif self.active_mode == Mode.MODEL_B and hasattr(self.sim_b.model, 'model'):
                is_vision_cone = getattr(self.sim_b.model.model, 'static_obs_fts', False)

            self.draw_layer(
                qp, active_frame, self.get_active_frame, self.active_color, is_vision_cone=is_vision_cone
            )

    def draw_layer(
        self,
        qp: QPainter,
        frame: Frame,
        frame_getter: Callable,
        base_color: tuple,
        is_overlay: bool = False,
        is_vision_cone: bool = False
    ):
        """Draws a specific frame layer (either active or overlay) adhering to active filters, settings and layer."""
        target_person = frame.persons.get(self.filter_pid) if self.filter_pid != -1 else None

        for pid, person in frame.persons.items():
            is_target = (self.filter_pid == pid)
            is_filtered_out = (self.filter_pid != -1 and not is_target)

            is_ghost = is_overlay or is_filtered_out

            # if a pedestrian is filtered and overlay frame is present, draw his clone in overlay frame at full opacity
            alpha = 100 if (is_ghost and not is_target) else 255
            color = QColor(*base_color, alpha)

            # pedestrian visibility mask logic
            fill_body = True
            if not is_target and target_person and target_person.interaction_mask is not None:
                fill_body = target_person.interaction_mask.get(pid, True)

            self.draw_person(
                qp=qp,
                person=person,
                color=color,
                fill_body=fill_body,
                draw_details=not is_overlay,
                is_target=is_target,
                is_vision_cone=is_vision_cone,
                is_filtered_out=is_filtered_out
            )

            if is_target or (not is_ghost and not is_overlay and target_person):
                traj_color = QColor(*base_color, 200)
                self.draw_trajectory(qp, pid, frame_getter, traj_color)

    def draw_arrow(self, qp: QPainter, start: Point2D, end: Point2D, color: QColor):
        """Draws a vector line with an arrowhead"""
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

    def draw_person(
        self,
        qp: QPainter,
        person: Person,
        color: QColor,
        fill_body: bool = True,
        draw_details: bool = True,
        is_target: bool = False,
        is_vision_cone: bool = False,
        is_filtered_out: bool = False,
    ):
        """
        Draws a pedestrian approximated by three circles (only for visualization) and related visualization
        components based on active filters.

        Several rules apply:
            - If the drawn pedestrian is in an overlay frame or a specific pedestrian is filtered, and he is not that
            pedestrian, lower opacity, do not draw velocity nor acceleration.
            - If a specific pedestrian is filtered and the drawn pedestrian is not visible to the filtered pedestrian,
            then only body outline is drawn.
            - If a specific pedestrian is filtered and the drawn pedestrian is that pedestrian, draw his visibility
            (i.e., vision cones/truncated obstacles)
        """
        # approximate of real-world dimensions (in meters)
        torso_r = max(2.0, 0.12 * self.scale_factor)
        shoulder_r = max(1.5, 0.085 * self.scale_factor)
        shoulder_dist = 0.12

        # direction perpendicular to facing direction, if velocity not available, approximate with direction to goal
        if person.velocity and person.velocity != Point2D(0.0, 0.0):
            diff = person.velocity
        else:
            diff = closest_point_on_line(person.position, person.goal.p1, person.goal.p2) - person.position
        u = Point2D(-diff.y, diff.x).normalize()

        # calculate shoulder positions
        left_shoulder_pos = person.position + u * shoulder_dist
        right_shoulder_pos = person.position - u * shoulder_dist

        pos_screen = self.world_to_screen(person.position)
        left_screen = self.world_to_screen(left_shoulder_pos)
        right_screen = self.world_to_screen(right_shoulder_pos)

        # draw three circle approximation
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.WindingFill)
        path.addEllipse(QPointF(pos_screen.x, pos_screen.y), torso_r, torso_r)
        path.addEllipse(QPointF(left_screen.x, left_screen.y), shoulder_r, shoulder_r)
        path.addEllipse(QPointF(right_screen.x, right_screen.y), shoulder_r, shoulder_r)

        if fill_body:
            qp.setPen(Qt.PenStyle.NoPen)
            qp.setBrush(QBrush(color))
            qp.drawPath(path)
        else:
            qp.setPen(QPen(color, 2))
            qp.setBrush(Qt.BrushStyle.NoBrush)
            qp.drawPath(path.simplified())

        # draw goal, id and velocity/acceleration vectors
        if draw_details:
            self.draw_person_goal(qp, person, color)
            self.draw_person_info(qp, person, pos_screen, is_filtered_out)

        # draw visibility (vision cones/truncated obstacles)
        if is_target and getattr(person, 'ray_points', None) is not None:
            if is_vision_cone:
                self.draw_vision_cones(qp, person)
            else:
                self.draw_truncated_obstacles(qp, person)

    def draw_person_goal(self, qp: QPainter, person, color: QColor):
        if not person.goal: return
        qp.setBrush(Qt.BrushStyle.NoBrush)
        qp.setPen(QPen(color, 7))

        # if goal is a 2D point, draws a small square, if goal is a line segment, draws a line segment
        if person.goal.p1 == person.goal.p2:
            goal_scr = self.world_to_screen(person.goal.p1)
            r_size = 10
            qp.drawRect(int(goal_scr.x - r_size / 2), int(goal_scr.y - r_size / 2), r_size, r_size)
        else:
            g_start = self.world_to_screen(person.goal.p1)
            g_end = self.world_to_screen(person.goal.p2)
            qp.drawLine(int(g_start.x), int(g_start.y), int(g_end.x), int(g_end.y))

    def draw_person_info(self, qp: QPainter, person, pos_screen: Point2D, is_filtered_out: bool):
        # draw ID
        if self.show_ids and self.active_color:
            qp.setPen(QColor(255, 255, 255, 120 if is_filtered_out else 255))
            qp.setFont(QFont("Arial", 8))
            qp.drawText(int(pos_screen.x + 8), int(pos_screen.y - 8), str(person.id))

        # draw velocity and acceleration vectors
        if self.show_vectors and not is_filtered_out:
            if person.velocity:
                self.draw_arrow(qp, person.position, person.position + person.velocity, QColor(0, 0, 255))
            if person.acceleration:
                self.draw_arrow(qp, person.position, person.position + person.acceleration, QColor(255, 0, 0))

    def draw_trajectory(self, qp: QPainter, pid: int, get_frame: Callable, color: QColor):
        """Draws the trajectory of the pedestrian up until the current selected frame."""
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

    @staticmethod
    def reconstruct_points(person_position: Point2D, raw_points: list, rotate: float = 0.0) -> list[Point2D]:
        """Helper to reconstruct points on obstacles from direction and distance information relative to the pedestrian position"""
        points = []
        for i in range(0, len(raw_points), 3):
            dist = raw_points[i]
            # when using vision cones, -1 is used to indicate an empty cone
            if dist == -1.0:
                dist = 100.0
            direction = Point2D(raw_points[i + 1], raw_points[i + 2])
            direction = direction.rotate(rotate)
            point = person_position + direction * dist
            points.append(point)

        return points

    def draw_truncated_obstacles(self, qp: QPainter, person: Person):
        points = self.reconstruct_points(person.position, person.ray_points)
        for i in range(0, len(points), 2):
            qp.setPen(QPen(QColor("#FF0000"), 5))
            p1 = self.world_to_screen(points[i])
            p2 = self.world_to_screen(points[i + 1])
            qp.drawLine(int(p1.x), int(p1.y), int(p2.x), int(p2.y))

    def draw_vision_cones(self, qp: QPainter, person: Person):
        pos_screen = self.world_to_screen(person.position)

        facing_dir = person.velocity
        if person.velocity.magnitude() == 0.0:
            facing_dir = closest_point_on_line(person.position, person.goal.p1, person.goal.p2) - person.position
        facing_angle = math.atan2(facing_dir.y, facing_dir.x)
        back_facing_angle = facing_angle + math.pi
        points = self.reconstruct_points(person.position, person.ray_points, facing_angle)

        # draw separator lines
        separator_pen = QPen(QColor(0, 0, 255, 40), 1)
        separator_pen.setStyle(Qt.PenStyle.SolidLine)
        qp.setPen(separator_pen)
        n_points = len(points) // 3
        cone_step = (2.0 * math.pi) / n_points
        for i in range(n_points):
            angle = back_facing_angle + (i * cone_step) + (cone_step / 2.0)
            sep_dir = Point2D(math.cos(angle), math.sin(angle))
            end_point = person.position + sep_dir * 10.0
            end_point_screen = self.world_to_screen(end_point)
            qp.drawLine(int(pos_screen.x), int(pos_screen.y), int(end_point_screen.x), int(end_point_screen.y))

        # draw point in each cone
        ray_pen = QPen(QColor(255, 0, 0, 40), 1)
        ray_pen.setStyle(Qt.PenStyle.DashLine)
        for point in points:
            point_screen = self.world_to_screen(point)
            qp.setPen(ray_pen)
            qp.drawLine(int(pos_screen.x), int(pos_screen.y), int(point_screen.x), int(point_screen.y))
            qp.setPen(Qt.PenStyle.NoPen)
            qp.setBrush(QBrush(QColor(255, 0, 0)))
            qp.drawEllipse(QPointF(point_screen.x, point_screen.y), 3.0, 3.0)

    def draw_obstacles(self, qp: QPainter, frame: Frame):
        for i, obs in enumerate(frame.obstacles):
            qp.setPen(QPen(QColor("#666666"), 5))
            p1 = self.world_to_screen(obs.p1)
            p2 = self.world_to_screen(obs.p2)
            qp.drawLine(int(p1.x), int(p1.y), int(p2.x), int(p2.y))

    def fit_scene(self, scene: Scene):
        """Calculates scale and offsets to center the scene in the window."""
        if not scene: return
        bbox_min, bbox_max = scene.bounding_box
        scene_w, scene_h = bbox_max.x - bbox_min.x, bbox_max.y - bbox_min.y
        if scene_w == 0 or scene_h == 0: return

        self.min_x, self.min_y = bbox_min.x, bbox_min.y

        padding = 50
        scale_w = (self.width() - padding) / scene_w
        scale_h = (self.height() - padding) / scene_h
        self.scale_factor = min(scale_w, scale_h)

        self.offset_x = (self.width() - (scene_w * self.scale_factor)) / 2
        self.offset_y = (self.height() - (scene_h * self.scale_factor)) / 2

    def world_to_screen(self, p: Point2D) -> Point2D:
        sx = (p.x - self.min_x) * self.scale_factor + self.offset_x
        sy = self.height() - ((p.y - self.min_y) * self.scale_factor + self.offset_y)   # setting origin at bottom left
        return Point2D(sx, sy)

class RadioButtonGroup(QGroupBox):
    """
    Custom radio button group, contains a default option and allows for enabling/disabling buttons within the group
    while handling the toggling logic. Emits the object key (e.g., enum member) directly when selected.
    """

    selection_changed = pyqtSignal(object)

    def __init__(self, title: str, options: dict[Any, str], default_option: Optional[Any] = None, parent = None):
        super().__init__(title, parent)
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(5, 5, 5, 5)

        self.group = QButtonGroup(self)
        self.buttons = {}
        self.default_option = default_option
        self.key_map = {}

        for key, label in options.items():
            radiobutton = QRadioButton(label)
            self.layout.addWidget(radiobutton)
            self.group.addButton(radiobutton)
            self.buttons[key] = radiobutton
            self.key_map[radiobutton] = key

        self.group.buttonToggled.connect(self.on_button_toggled)

        if default_option and default_option in self.buttons:
            self.buttons[default_option].setChecked(True)

    def on_button_toggled(self, button: QRadioButton, checked: bool):
        if checked:
            # emit the exact text mapping based on button checked
            self.selection_changed.emit(self.key_map[button])

    def set_enabled(self, keys: list[Any] | Any, enabled: bool):
        if type(keys) is not list:
            keys = [keys]
        for key in keys:
            if key in self.buttons:
                self.buttons[key].setEnabled(enabled)
                # reset to default option
                if self.buttons[key].isChecked() and self.default_option:
                    self.buttons[self.default_option].setChecked(True)

    def get_checked(self) -> Optional[Any]:
        for key, button in self.buttons.items():
            if button.isChecked():
                return key
        return None

    def reset_to_default(self):
        for key, button in self.buttons.items():
            if self.default_option is None or key != self.default_option:
                button.setEnabled(False)
        if self.default_option:
            self.buttons[self.default_option].setChecked(True)
            self.buttons[self.default_option].setEnabled(True)

class FileBrowser(QGroupBox):
    """
    Generic file browser widget that renders a scrollable list of files matching a pattern within a directory.
    Emits the selected file path when a user double-clicks an item.
    """
    file_selected = pyqtSignal(Path)
    # CSS for a custom scrollbar
    scrollbar_style = """
            QScrollBar:vertical { border: none; background: #f0f0f0; width: 8px; margin: 0px; }
            QScrollBar::handle:vertical { background: #cdcdcd; min-height: 20px; border-radius: 4px; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
            QScrollBar:horizontal { border: none; background: #f0f0f0; height: 8px; margin: 0px; }
            QScrollBar::handle:horizontal { background: #cdcdcd; min-width: 20px; border-radius: 4px; }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }
            """

    def __init__(self, title: str, initial_dir: Path = Path("."), file_pattern: str = "*", parent = None):
        super().__init__(title, parent)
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

    def set_list_height(self, height: int):
        self.list_widget.setMinimumHeight(height)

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
            # store the full path, but show only the relative path
            display_name = str(file_path.relative_to(self.current_dir))
            item = QListWidgetItem(display_name)
            item.setData(Qt.ItemDataRole.UserRole, str(file_path))
            self.list_widget.addItem(item)

        if self.cached_path:
            self.highlight_item(self.cached_path)

    def highlight_item(self, path: Path):
        self.cached_path = path
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if str(item.data(Qt.ItemDataRole.UserRole)) == str(path):
                item.setBackground(QColor("#d0f0c0"))
                item.setForeground(QColor("black"))
            else:
                item.setBackground(QBrush())
                item.setForeground(QBrush())
        self.list_widget.clearSelection()

    def clear_highlight(self):
        self.cached_path = None
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            item.setBackground(QBrush())
            item.setForeground(QBrush())
        self.list_widget.clearSelection()

    def on_item_double_clicked(self, item: QListWidgetItem):
        path_str = item.data(Qt.ItemDataRole.UserRole)
        self.file_selected.emit(Path(path_str))

class SceneSelectionList(FileBrowser):
    """Specific FileBrowser implementation configured to look for .txt scene trajectory data."""
    def __init__(self, initial_dir: Path, parent = None):
        super().__init__("Scene Selection", initial_dir=initial_dir, file_pattern="*.txt", parent = parent)
        self.set_list_height(120)

class ModelSelectionTab(FileBrowser):
    """Specific FileBrowser implementation configured to look for PyTorch (.pth) model files."""
    model_selected = pyqtSignal(Path)
    unload_requested = pyqtSignal()

    def __init__(self, initial_dir: Path, parent = None):
        super().__init__("", initial_dir, file_pattern="*.pth", parent=parent)
        self.set_list_height(100)

        self.model_type = QLabel("Model Type: N/A")
        self.btn_unload = QPushButton("Unload")
        self.btn_unload.clicked.connect(self.unload_requested)

        info_layout = QHBoxLayout()
        info_layout.addWidget(self.model_type)
        info_layout.addStretch()
        info_layout.addWidget(self.btn_unload)
        self.layout.addLayout(info_layout)

    def on_item_double_clicked(self, item: QListWidgetItem):
        path_str = item.data(Qt.ItemDataRole.UserRole)
        self.model_selected.emit(Path(path_str))

class ModelSelectionGroup(QGroupBox):
    """
    Wrapper GroupBox containing two ModelSelectionTabs (for Model A and Model B).
    Emits the filepath and the id of the selected model.
    """
    model_load_requested = pyqtSignal(object, Path)
    model_unload_requested = pyqtSignal(object)

    def __init__(self, title: str = "Model Selection", initial_dir: Path = Path("./logs"), parent = None):
        super().__init__(title, parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()
        self.tab_a = ModelSelectionTab(initial_dir)
        self.tab_b = ModelSelectionTab(initial_dir)
        self.tabs.addTab(self.tab_a, Mode.MODEL_A.value)
        self.tabs.addTab(self.tab_b, Mode.MODEL_B.value)
        layout.addWidget(self.tabs)

        self.tab_a.model_selected.connect(lambda p: self.model_load_requested.emit(Mode.MODEL_A, p))
        self.tab_b.model_selected.connect(lambda p: self.model_load_requested.emit(Mode.MODEL_B, p))

        self.tab_a.unload_requested.connect(lambda: self.model_unload_requested.emit(Mode.MODEL_A))
        self.tab_b.unload_requested.connect(lambda: self.model_unload_requested.emit(Mode.MODEL_B))

    def highlight_item(self, tab_id: Mode, path: Path):
        (self.tab_a if tab_id == Mode.MODEL_A else self.tab_b).highlight_item(path)

    def clear_highlight(self, tab_id: Mode):
        tab = (self.tab_a if tab_id == Mode.MODEL_A else self.tab_b)
        tab.clear_highlight()
        tab.model_type.setText("Model Type: N/A")

    def set_model_type(self, tab_id: Mode, model_type: str):
        (self.tab_a.model_type if tab_id == Mode.MODEL_A else self.tab_b.model_type).setText(f"Model Type: {model_type}")

class VizOptions(QWidget):
    """Widget panel containing checkboxes and inputs for toggling visualization options (IDs, vectors, PID filtering)."""
    options_changed = pyqtSignal()
    filter_changed = pyqtSignal(int)

    def __init__(self, parent = None):
        super().__init__(parent)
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

        chk_layout = QHBoxLayout()
        chk_layout.addWidget(self.chk_ids)
        chk_layout.addWidget(self.chk_vecs)
        chk_layout.addStretch()
        layout.addLayout(chk_layout)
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
    """A semi-transparent overlay widget designed to block UI interaction and display a loading message."""

    def __init__(self, parent = None):
        super().__init__(parent)
        # WA_StyledBackground ensures the widget respects the CSS color of the background
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.setStyleSheet("background-color: rgba(0, 0, 0, 120);")

        layout = QVBoxLayout(self)
        self.label = QLabel("Loading...", self)
        self.label.setStyleSheet("color: white; font-weight: bold; font-size: 14px;")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.label)
        self.hide()

    def show_loading(self, text: str = "Loading..."):
        self.label.setText(text)
        self.show()
        self.raise_()  # bring to front in z-order
        self.repaint()
        QApplication.processEvents()  # force UI update immediately

    def hide_loading(self):
        self.hide()

class OverlayContainer(QWidget):
    """Wrapper widget that sets the content widget over a target content widget (used for LoadingOverlay)."""
    def __init__(self, content_widget: QWidget, parent = None):
        super().__init__(parent)
        self.content = content_widget
        self.content.setParent(self)

        self.overlay = LoadingOverlay(self)
        self.overlay.raise_()

    def resizeEvent(self, event: Any):
        self.content.setGeometry(self.rect())
        self.overlay.setGeometry(self.rect())
        super().resizeEvent(event)

    def sizeHint(self):
        return self.content.sizeHint()

    def minimumSizeHint(self):
        return self.content.minimumSizeHint()

class TimelineTick(QWidget):
    """Custom graphical widget to draw colored vertical markers corresponding to each simulation/GT scene length."""
    def __init__(self, parent = None):
        super().__init__(parent)
        self.ticks = []

    def set_ticks(self, ticks: list):
        self.ticks = ticks
        self.update()

    def paintEvent(self, event: Any):
        opt = QStyleOption()
        opt.initFrom(self)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        self.style().drawPrimitive(QStyle.PrimitiveElement.PE_Widget, opt, p, self)
        handle_width = 14
        avail_width = self.width() - handle_width

        # draw each vertical tick based on its ratio along the slider
        for ratio, color in self.ticks:
            x = int(ratio * avail_width) + handle_width//2
            pen = QPen(color, 4)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawLine(x, 3, x, self.height() - 3)

class Timeline(QWidget):
    """Playback controls and scrubbing slider."""
    seek_requested = pyqtSignal(int)
    play_toggled = pyqtSignal()

    def __init__(self, parent = None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        self.btn_play = QPushButton("Play")
        self.btn_play.clicked.connect(self.play_toggled.emit)

        # stack container layers the slider on top of the colored ticks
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

    def on_slider_change(self, val: int):
        self.seek_requested.emit(val)
        self.update_label()

    def set_max(self, max_val: int):
        self.slider.setMaximum(max_val)
        self.update_label()

    def set_value(self, val: int):
        self.slider.setValue(val)
        self.update_label()

    def update_ticks(self, gt_len: int, sim_a_len: int, sim_b_len: int):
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

    def set_playing_state(self, is_playing: bool):
        self.btn_play.setText("Pause" if is_playing else "Play")

    def value(self):
        return self.slider.value()

    def maximum(self):
        return self.slider.maximum()


class SaveSimulationDialog(QDialog):
    """Pop-up dialog allowing the user to select which simulation model to save and in what format."""
    def __init__(self, disabled_buttons: list, parent = None):
        super().__init__(parent)
        self.setWindowTitle("Save Simulation")

        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QVBoxLayout.SizeConstraint.SetFixedSize)
        layout.setContentsMargins(5, 5, 5, 5)

        self.simulation_buttons = RadioButtonGroup("Save trajectories of:", {
            Mode.GT: Mode.GT.value, Mode.MODEL_A: Mode.MODEL_A.value, Mode.MODEL_B: Mode.MODEL_B.value
        }, Mode.MODEL_A)
        self.simulation_buttons.set_enabled(disabled_buttons, False)
        # select the first available option that isn't disabled
        for mode in [Mode.GT, Mode.MODEL_A, Mode.MODEL_B]:
            if mode not in disabled_buttons:
                self.simulation_buttons.buttons[mode].setChecked(True)
                break
        layout.addWidget(self.simulation_buttons)
        layout.addSpacing(10)

        self.format_buttons = RadioButtonGroup("Save as:", {
            "json": ".json (allows to load a scene with obstacles and predicted velocities, accelerations, etc.)",
            "txt": ".txt (saves raw trajectories)",
            "mp4": ".mp4 (exports video of the simulated trajectories)"
        }, "json")
        layout.addWidget(self.format_buttons)

        layout.addSpacing(10)
        self.dialog_buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.dialog_buttons.accepted.connect(self.accept)
        self.dialog_buttons.rejected.connect(self.reject)
        layout.addWidget(self.dialog_buttons)

    def get_values(self) -> tuple[Mode, str]:
        return self.simulation_buttons.get_checked(), self.format_buttons.get_checked()

class ModelLoadDialog(QDialog):
    """Pop-up dialog for confirming the loading of a new model and selecting the model (DirectForceNet or FusionForceNet)."""
    def __init__(self, tab_id: Mode, file_path: Path, loading_failed: bool, parent = None):
        super().__init__(parent)
        self.setWindowTitle(f"Load Model")

        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QVBoxLayout.SizeConstraint.SetFixedSize)
        layout.setContentsMargins(5, 5, 5, 5)

        if loading_failed:
            lbl_fail = QLabel("Loading failed, please try again.")
            lbl_fail.setStyleSheet("font-weight: bold; color: red")
            layout.addWidget(lbl_fail)

        lbl = QLabel(f"Load {tab_id.value}: {file_path.name}?")
        lbl.setStyleSheet("font-weight: bold; margin-bottom: 5px;")
        layout.addWidget(lbl)

        type_layout = QHBoxLayout()
        type_layout.addWidget(QLabel("Model Type:"))
        self.model_type = QComboBox()
        self.model_type.addItems(["fusion_net", "direct_net"])
        type_layout.addWidget(self.model_type)
        type_layout.addStretch()
        layout.addLayout(type_layout)

        layout.addSpacing(10)
        self.dialog_buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.dialog_buttons.accepted.connect(self.accept)
        self.dialog_buttons.rejected.connect(self.reject)
        layout.addWidget(self.dialog_buttons)

    def get_model_type(self) -> str:
        return self.model_type.currentText()

class ConfigPanel(QGroupBox):
    """A settings panel for adjusting global variables such as rotation or FDM window size."""
    def __init__(self, parent = None):
        super().__init__("Global Settings", parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)

        scene_lbl = QLabel("Scene Loading:")
        scene_lbl.setStyleSheet("font-weight: bold;")
        layout.addWidget(scene_lbl)

        grid = QGridLayout()
        grid.addWidget(QLabel("Rotation (degrees):"), 0, 0)
        self.spin_rotation = QDoubleSpinBox()
        self.spin_rotation.setRange(-360.0, 360.0)
        self.spin_rotation.setValue(0.0)
        grid.addWidget(self.spin_rotation, 0, 1)

        grid.addWidget(QLabel("FDM Win Size:"), 1, 0)
        self.spin_fdm = QSpinBox()
        self.spin_fdm.setRange(1, 999)
        self.spin_fdm.setValue(4)
        grid.addWidget(self.spin_fdm, 1, 1)
        layout.addLayout(grid)

        layout.addSpacing(10)

        sim_lbl = QLabel("Simulation:")
        sim_lbl.setStyleSheet("font-weight: bold;")
        layout.addWidget(sim_lbl)

        sim_grid = QGridLayout()
        sim_grid.addWidget(QLabel("Goal Radius (m):"), 0, 0)
        self.spin_goal_radius = QDoubleSpinBox()
        self.spin_goal_radius.setRange(0.1, 10.0)
        self.spin_goal_radius.setSingleStep(0.1)
        self.spin_goal_radius.setValue(1.0)
        sim_grid.addWidget(self.spin_goal_radius, 0, 1)
        layout.addLayout(sim_grid)

        self.chk_visibility = QCheckBox("Compute Visibility")
        self.chk_visibility.setChecked(True)
        layout.addWidget(self.chk_visibility)

        layout.addStretch()

    @property
    def rotation(self) -> float: return self.spin_rotation.value()

    @property
    def fdm_win_size(self) -> int: return self.spin_fdm.value()

    @property
    def goal_radius(self) -> float: return self.spin_goal_radius.value()

    @property
    def compute_visibility(self) -> bool: return self.chk_visibility.isChecked()


class SimulationControlPanel(QWidget):
    """Simulation run/save controls and metric readouts."""

    simulate_clicked = pyqtSignal()
    save_clicked = pyqtSignal()

    def __init__(self, parent = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)  # Flush with parent layout

        sim_controls = QHBoxLayout()
        self.btn_simulate = QPushButton("Run Simulation")
        self.btn_save = QPushButton("Save Simulation")
        self.btn_save.setEnabled(False)

        sim_controls.addWidget(self.btn_simulate)
        sim_controls.addWidget(self.btn_save)
        layout.addLayout(sim_controls)

        self.btn_simulate.clicked.connect(self.simulate_clicked.emit)
        self.btn_save.clicked.connect(self.save_clicked.emit)

        self.lbl_cached_traj = QLabel("No cached trajectories.")
        self.lbl_cached_traj.setStyleSheet("color: red")
        layout.addWidget(self.lbl_cached_traj)

        layout.addSpacing(10)

        self.lbl_metrics_a = QLabel("ADE: - | FDE: -")
        self.lbl_metrics_b = QLabel("ADE: - | FDE: -")
        self.lbl_metrics_a.setStyleSheet(f"font-weight: bold; font-size: 14px; color: rgb{const.MODEL_A_COLOR};")
        self.lbl_metrics_b.setStyleSheet(f"font-weight: bold; font-size: 14px; color: rgb{const.MODEL_B_COLOR};")

        metrics_layout = QHBoxLayout()
        metrics_layout.addWidget(self.lbl_metrics_a)
        metrics_layout.addWidget(self.lbl_metrics_b)
        layout.addLayout(metrics_layout)

    def update_metrics(self, model_id: Mode, ade: Optional[float], fde: Optional[float]):
        fmt = lambda metric: "-" if metric is None else f"{metric:.2f}"
        text = f"ADE: {fmt(ade)} | FDE: {fmt(fde)}"

        if model_id == Mode.MODEL_A:
            self.lbl_metrics_a.setText(text)
        else:
            self.lbl_metrics_b.setText(text)

    def set_simulation_state(self, is_simulating: bool, has_cache: bool = False):
        if is_simulating:
            self.lbl_cached_traj.setText("Caching trajectories...")
            self.lbl_cached_traj.setStyleSheet("color: orange")
            self.btn_save.setEnabled(False)
            self.btn_simulate.setText("Simulating... (Click to Stop)")
        elif has_cache:
            self.lbl_cached_traj.setText("Trajectories cached")
            self.lbl_cached_traj.setStyleSheet("color: green")
            self.btn_save.setEnabled(True)
            self.btn_simulate.setText("Run Simulation")
        else:
            self.lbl_cached_traj.setText("No cached trajectories.")
            self.lbl_cached_traj.setStyleSheet("color: red")
            self.btn_save.setEnabled(False)
            self.btn_simulate.setText("Run Simulation")