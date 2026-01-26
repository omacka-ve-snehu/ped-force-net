from pathlib import Path
from app.simulation import Simulation
from app.custom_widgets import (SimulationCanvas, OverlayContainer,
                                SceneSelectionList, ModelSelectionGroup,
                                VizOptions, RadioButtonGroup, Timeline)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QGroupBox, QMessageBox,
                             QSlider)

class WindowApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pedestrian Dynamics Visualizer")
        self.resize(1300, 850)

        self.sim_a = Simulation()
        self.sim_b = Simulation()

        self.scene_dir = Path("./data/datasets")
        self.model_dir = Path("./my_weights")
        self.cached_scene_path = ""
        self.cached_weight_path_a = ""
        self.cached_weight_path_b = ""

        # --- UI Components ---
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)

        # Controls
        control_panel = QGroupBox("Controls")
        control_panel.setFixedWidth(340)
        ctrl_layout = QVBoxLayout(control_panel)

        self.scene_selector = SceneSelectionList(self.scene_dir)
        self.model_selector = ModelSelectionGroup("Model Selection", self.model_dir)
        self.viz_options = VizOptions()

        # Connect Signals
        self.scene_selector.file_selected.connect(self.confirm_and_load_scene)
        self.model_selector.model_load_requested.connect(self.confirm_and_load_model)
        self.viz_options.options_changed.connect(self.update_viz_options)
        self.viz_options.filter_changed.connect(self.update_filter)

        # Simulation Controls
        self.btn_simulate = QPushButton("Run Simulation")
        self.btn_simulate.clicked.connect(self.run_simulation)
        self.lbl_cached_trajectories = QLabel("No cached trajectories.")
        self.lbl_cached_trajectories.setStyleSheet("color: red")

        # Metrics
        self.lbl_metrics_a = QLabel("ADE: - | FDE: -")
        self.lbl_metrics_b = QLabel("ADE: - | FDE: -")
        self.lbl_metrics_a.setStyleSheet("font-weight: bold; font-size: 14px; color: #00aaff;")
        self.lbl_metrics_b.setStyleSheet("font-weight: bold; font-size: 14px; color: #7800ff")

        # Active View
        self.active_view_group = RadioButtonGroup("Active View",
                                                  ["Ground Truth", "Model A", "Model B"],
                                                  default_option="Ground Truth")
        self.active_view_group.set_enabled(["Model A", "Model B"], False)
        self.active_view_group.selection_changed.connect(self.on_active_mode_changed)

        # Overlay View
        self.overlay_view_group = RadioButtonGroup("Overlay View",
                                                   ["None", "Ground Truth", "Model A", "Model B"],
                                                   default_option="None")
        self.overlay_view_group.set_enabled(["Ground Truth", "Model A", "Model B"], False)
        self.overlay_view_group.selection_changed.connect(self.on_overlay_mode_changed)

        # Add to Control Layout
        ctrl_layout.addWidget(self.scene_selector)
        ctrl_layout.addWidget(self.model_selector)
        ctrl_layout.addSpacing(10)
        ctrl_layout.addWidget(self.btn_simulate)
        ctrl_layout.addWidget(self.lbl_cached_trajectories)
        ctrl_layout.addSpacing(10)
        ctrl_layout.addWidget(self.lbl_metrics_a)
        ctrl_layout.addWidget(self.lbl_metrics_b)
        ctrl_layout.addSpacing(10)
        ctrl_layout.addWidget(self.active_view_group)
        ctrl_layout.addSpacing(10)
        ctrl_layout.addWidget(self.overlay_view_group)
        ctrl_layout.addSpacing(10)
        ctrl_layout.addWidget(self.viz_options)
        ctrl_layout.addStretch()

        # 2. Canvas & Timeline
        viz_layout = QVBoxLayout()
        viz_layout.setContentsMargins(0, 0, 0, 0)

        self.canvas = SimulationCanvas(self.sim_a, self.sim_b)
        self.canvas_container = OverlayContainer(self.canvas)
        self.canvas_overlay = self.canvas_container.overlay
        viz_layout.addWidget(self.canvas_container, stretch=1)

        # Timeline
        self.timeline = Timeline()
        self.timeline.play_toggled.connect(self.toggle_playback)
        self.timeline.seek_requested.connect(self.seek)
        viz_layout.addWidget(self.timeline)

        layout.addWidget(control_panel)
        layout.addLayout(viz_layout)

        # Timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.next_frame)
        self.playing = False

        self.canvas_overlay.show_loading("Load a scene to begin.")

    def reset_ui(self):
        self.active_view_group.set_checked("Ground Truth")
        self.overlay_view_group.set_checked("None")

        self.active_view_group.set_enabled(["Model A", "Model B"], False)
        self.overlay_view_group.set_enabled(["Ground Truth" ,"Model A", "Model B"], False)

        self.canvas.set_active("GT")
        self.canvas.set_overlay("NONE")
        self.stop_simulation(reset_cache=True)
        self.sim_a.reset_pred_frames()
        self.sim_b.reset_pred_frames()

    def confirm_and_load_scene(self, file_path):
        reply = QMessageBox.question(self, 'Confirm Load Scene', f"Load scene: {file_path.name}?",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                     QMessageBox.StandardButton.No)
        if reply == QMessageBox.StandardButton.Yes:
            self.load_scene(file_path)

    def confirm_and_load_model(self, tab_id, file_path, model_type):
        reply = QMessageBox.question(self, 'Confirm Load Model', f"Load Model {tab_id}: {file_path.name}?",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                     QMessageBox.StandardButton.No)
        if reply == QMessageBox.StandardButton.Yes:
            self.load_model(tab_id, file_path, model_type)

    def load_scene(self, file_path):
        if file_path != self.cached_scene_path:
            self.canvas_overlay.show_loading("Loading scene...")
            self.cached_scene_path = file_path
            self.reset_ui()

            if self.playing:
                self.toggle_playback()

            self.sim_a.load_scene(file_path.parent, file_path.name)
            if self.sim_a.gt_scene:
                self.sim_a.gt_scene = self.sim_a.gt_scene.approximate_accelerations(
                    n_window_elements=12,
                    fdm_method="central",
                    print_progress=False
                )
                self.canvas.fit_scene(self.sim_a.gt_scene)
                self.reset_timeline(len(self.sim_a.gt_scene.frames))

            self.sim_b.reset_pred_frames()
            self.sim_b.gt_scene = self.sim_a.gt_scene

            self.scene_selector.highlight_item(file_path)
            self.canvas.update()
            self.canvas_overlay.hide_loading()

    def load_model(self, tab_id, file_path, model_type):
        self.canvas_overlay.show_loading("Loading model...")
        target_sim = self.sim_a if tab_id == "A" else self.sim_b
        target_sim.load_model(file_path, model_type)

        if tab_id == "A":
            self.cached_weight_path_a = file_path
        else:
            self.cached_weight_path_b = file_path

        self.model_selector.highlight_item(tab_id, file_path)
        self.stop_simulation(reset_cache=True)

        self.active_view_group.set_enabled(f"Model {tab_id}", False)
        self.overlay_view_group.set_enabled(f"Model {tab_id}", False)

        if not self.sim_a.gt_scene:
            self.canvas_overlay.show_loading(f"Load a scene to begin.")
        else:
            self.canvas_overlay.hide_loading()

    def run_simulation(self):
        if not self.cached_scene_path: return
        if not self.sim_a.model and not self.sim_b.model: return

        if self.sim_a.model: self.sim_a.start_simulation_async(None, self.on_new_frame_generated, self.check_finished)
        if self.sim_b.model: self.sim_b.start_simulation_async(None, self.on_new_frame_generated, self.check_finished)

        self.lbl_cached_trajectories.setText("Caching trajectories...");
        self.lbl_cached_trajectories.setStyleSheet("color: orange")

        self.overlay_view_group.set_enabled("Ground Truth", True)
        if self.sim_a.model:
            self.active_view_group.set_enabled("Model A", True)
            self.overlay_view_group.set_enabled("Model A", True)
        if self.sim_b.model:
            self.active_view_group.set_enabled("Model B", True)
            self.overlay_view_group.set_enabled("Model B", True)

        self.btn_simulate.setText("Simulating... (Click to Stop)")
        self.btn_simulate.clicked.disconnect()
        self.btn_simulate.clicked.connect(self.stop_simulation)

    def check_finished(self):
        # Only stop UI when both are done (or if one is running, wait for it)
        running_a = self.sim_a.worker and self.sim_a.worker.isRunning()
        running_b = self.sim_b.worker and self.sim_b.worker.isRunning()
        if not running_a and not running_b:
            self.stop_simulation()

    def stop_simulation(self, reset_cache=False):
        if self.sim_a.worker:
            self.sim_a.worker.stop()
            self.sim_a.worker.wait()
        if self.sim_b.worker:
            self.sim_b.worker.stop()
            self.sim_b.worker.wait()

        self.btn_simulate.setText("Run Simulation")
        self.btn_simulate.clicked.disconnect()
        self.btn_simulate.clicked.connect(self.run_simulation)

        if not reset_cache:
            self.lbl_cached_trajectories.setText("Trajectories cached")
            self.lbl_cached_trajectories.setStyleSheet("color: green")
        else:
            self.lbl_cached_trajectories.setText("No cached trajectories.")
            self.lbl_cached_trajectories.setStyleSheet("color: red")
            self.timeline.set_simulation_progress(0)

    def on_new_frame_generated(self, frame_num, frame_obj):
        self.timeline.set_max(max(
            len(self.sim_a.gt_scene.frames),
            len(self.sim_a.pred_frames),
            len(self.sim_b.pred_frames)
        ) - 1)
        self.timeline.set_simulation_progress(len(self.sim_a.pred_frames))

    def reset_timeline(self, total_frames):
        self.timeline.set_max(total_frames - 1)
        self.timeline.set_value(0)
        self.timeline.set_simulation_progress(0)

    def on_active_mode_changed(self, label):
        self.canvas.set_active(label)
        self.canvas.update()

    def on_overlay_mode_changed(self, label):
        self.canvas.set_overlay(label)
        self.canvas.update()

    def update_viz_options(self):
        self.canvas.show_ids = self.viz_options.show_ids
        self.canvas.show_vectors = self.viz_options.show_vectors
        self.canvas.update()

    def update_filter(self, val):
        self.canvas.filter_pid = val
        self.canvas.update()

    def toggle_playback(self):
        if self.playing:
            self.timer.stop()
            self.timeline.set_playing_state(False)
        else:
            scene_fps = 20.0
            if self.sim_a.gt_scene:
                scene_fps = self.sim_a.gt_scene.fps
            self.timer.start(int(1000/scene_fps))
            self.timeline.set_playing_state(True)
        self.playing = not self.playing

    def next_frame(self):
        curr = self.timeline.value()
        if curr < self.timeline.maximum():
            self.timeline.set_value(curr + 1)
        else:
            self.toggle_playback()

    def seek(self, val):
        self.canvas.current_frame_idx = val

        ade_a, fde_a = self.sim_a.get_ade(val), self.sim_a.get_fde(val)
        ade_b, fde_b = self.sim_b.get_ade(val), self.sim_b.get_fde(val)

        fmt = lambda metric: "-" if not metric else f"{metric:.3f}"
        self.lbl_metrics_a.setText(f"ADE: {fmt(ade_a)} | FDE: {fmt(fde_a)}")
        self.lbl_metrics_b.setText(f"ADE: {fmt(ade_b)} | FDE: {fmt(fde_b)}")

        self.canvas.update()