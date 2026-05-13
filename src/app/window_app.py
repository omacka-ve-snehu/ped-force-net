from pathlib import Path
from typing import Any

from entities.frame import Frames

from entities.scene import Scene

from app.simulation import Simulation
from app.video_maker import VideoMakerThread
from app.custom_widgets import (SimulationCanvas, OverlayContainer,
                                SceneSelectionList, ModelSelectionGroup,
                                VizOptions, RadioButtonGroup, Timeline,
                                SaveSimulationDialog, ModelLoadDialog, ConfigPanel, Mode, SimulationControlPanel)
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QTabWidget, QMessageBox)

from utils import config


class WindowApp(QMainWindow):
    """
    The main application window that handles UI components, user input, and communicates informatioin from the
    Simulation class to the rendering Canvas.
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pedestrian Dynamics Visualizer")
        self.resize(1300, 850)

        self.sim_a = Simulation()
        self.sim_b = Simulation()

        self.scene_dir = Path("./data/datasets")
        self.model_dir = Path("./logs")
        self.cached_scene_path = ""

        self.build_ui()
        self.connect_signals()

        self.timer = QTimer()
        self.timer.timeout.connect(self.next_frame)
        self.playing = False

        self.canvas_overlay.show_loading("Load a scene to begin.")

    def build_ui(self):
        """Constructs and positions all UI widgets into the main layout."""
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)

        # sidebar setup
        self.sidebar_tabs = QTabWidget()
        self.sidebar_tabs.setFixedWidth(360)

        # primary sidebar (loading and simulating)
        self.config_panel = ConfigPanel()
        self.viz_options = VizOptions()

        self.active_view_group = RadioButtonGroup("Active View",
    {Mode.GT: Mode.GT.value, Mode.MODEL_A: Mode.MODEL_A.value, Mode.MODEL_B: Mode.MODEL_B.value},
            default_option=Mode.GT)
        self.active_view_group.set_enabled([Mode.MODEL_A, Mode.MODEL_B], False)

        self.overlay_view_group = RadioButtonGroup("Overlay View",
    {Mode.NONE: Mode.NONE.value, Mode.GT: Mode.GT.value, Mode.MODEL_A: Mode.MODEL_A.value, Mode.MODEL_B: Mode.MODEL_B.value},
            default_option=Mode.NONE)
        self.overlay_view_group.set_enabled([Mode.GT, Mode.MODEL_A, Mode.MODEL_B], False)

        tab_ops = QWidget()
        ops_layout = QVBoxLayout(tab_ops)
        self.scene_selector = SceneSelectionList(self.scene_dir)
        self.model_selector = ModelSelectionGroup("Model Selection", self.model_dir)
        ops_layout.addWidget(self.scene_selector, stretch=1)
        ops_layout.addWidget(self.model_selector, stretch=1)

        ops_layout.addSpacing(10)
        self.sim_control_panel = SimulationControlPanel()
        ops_layout.addWidget(self.sim_control_panel)

        ops_layout.addSpacing(10)
        views_layout = QHBoxLayout()
        views_layout.addWidget(self.active_view_group)
        views_layout.addWidget(self.overlay_view_group)
        ops_layout.addLayout(views_layout)

        ops_layout.addWidget(self.viz_options)
        self.sidebar_tabs.addTab(tab_ops, "Simulation")

        # secondary tab (loading and simulation settings)
        tab_settings = QWidget()
        settings_layout = QVBoxLayout(tab_settings)
        settings_layout.addWidget(self.config_panel)
        self.sidebar_tabs.addTab(tab_settings, "Settings")

        layout.addWidget(self.sidebar_tabs)

        # canvas and timeline
        viz_layout = QVBoxLayout()
        viz_layout.setContentsMargins(0, 0, 0, 0)

        self.canvas = SimulationCanvas(self.sim_a, self.sim_b)
        self.canvas_container = OverlayContainer(self.canvas)
        self.canvas_overlay = self.canvas_container.overlay
        viz_layout.addWidget(self.canvas_container, stretch=1)

        self.timeline = Timeline()
        viz_layout.addWidget(self.timeline)

        layout.addLayout(viz_layout)

    def connect_signals(self):
        """Binds all widget signals to their corresponding WindowApp methods."""
        self.scene_selector.file_selected.connect(self.confirm_and_load_scene)
        self.model_selector.model_load_requested.connect(self.confirm_and_load_model)
        self.model_selector.model_unload_requested.connect(self.unload_model)

        self.sim_control_panel.simulate_clicked.connect(self.toggle_simulation)
        self.sim_control_panel.save_clicked.connect(self.save_simulation)

        self.active_view_group.selection_changed.connect(self.on_active_mode_changed)
        self.overlay_view_group.selection_changed.connect(self.on_overlay_mode_changed)

        self.viz_options.options_changed.connect(self.update_viz_options)
        self.viz_options.filter_changed.connect(self.update_filter)

        self.timeline.play_toggled.connect(self.toggle_playback)
        self.timeline.seek_requested.connect(self.seek)

    def reset_ui(self):
        """Resets UI states and simulated frames to their default values."""
        self.viz_options.reset_to_default()
        self.active_view_group.reset_to_default()
        self.overlay_view_group.reset_to_default()

        self.canvas.set_active(Mode.GT)
        self.canvas.set_overlay(Mode.NONE)
        self.stop_simulation()
        self.sim_a.reset_pred_frames()
        self.sim_b.reset_pred_frames()

    def confirm_and_load_scene(self, file_path: Path):
        reply = QMessageBox.question(
            self, "Confirm Load Scene",
    f"Do you want to load the scene '{file_path.name}'?\nThis will clear any currently active simulation.",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
             QMessageBox.StandardButton.Yes
        )

        if reply == QMessageBox.StandardButton.Yes:
            self.load_scene(file_path)

    def confirm_and_load_model(self, tab_id: Mode, file_path: Path, loading_failed: bool = False):
        dialog = ModelLoadDialog(tab_id, file_path, loading_failed)
        if dialog.exec():
            selected_type = dialog.get_model_type()
            self.load_model(tab_id, file_path, selected_type)

    def load_scene(self, file_path: Path):
        self.canvas_overlay.show_loading("Loading scene...")
        self.cached_scene_path = file_path

        if self.playing:
            self.toggle_playback()

        self.sim_a.load_scene(
            dataset_path=file_path.parent,
            scene_file=file_path.name,
            fdm_win_size=self.config_panel.fdm_win_size,
            rotate=self.config_panel.rotation
        )
        self.canvas.fit_scene(self.sim_a.gt_scene)

        self.sim_a.reset_pred_frames()
        self.sim_b.reset_pred_frames()
        self.sim_b.gt_scene = self.sim_a.gt_scene

        self.scene_selector.highlight_item(file_path)
        self.canvas.update()
        self.canvas_overlay.hide_loading()
        self.reset_ui()

    def load_model(self, tab_id: Mode, file_path: Path, model_type: str):
        self.canvas_overlay.show_loading("Loading model...")
        target_sim = self.sim_a if tab_id == Mode.MODEL_A else self.sim_b

        try:
            target_sim.load_model(file_path, model_type)
        except Exception as e:
            print(f"Failed to load model: {e}")
            self.canvas_overlay.hide_loading()
            self.confirm_and_load_model(tab_id, file_path, loading_failed=True)
            return

        self.model_selector.highlight_item(tab_id, file_path)
        self.model_selector.set_model_type(tab_id, model_type)
        self.stop_simulation()

        self.active_view_group.set_enabled(tab_id, False)
        self.overlay_view_group.set_enabled(tab_id, False)

        if not self.sim_a.gt_scene:
            self.canvas_overlay.show_loading(f"Load a scene to begin.")
        else:
            self.canvas_overlay.hide_loading()

    def unload_model(self, tab_id: Mode):
        """
        Unloading a model means that when running a simulation again, the model won't actually predict, retaining the
        already simulated frames. (This is useful when comparing one model to multiple models)
        """
        target_sim = self.sim_a if tab_id == Mode.MODEL_A else self.sim_b
        target_sim.unload_model()
        self.model_selector.set_model_type(tab_id, Mode.NONE.value)
        self.model_selector.clear_highlight(tab_id)
        self.stop_simulation()
        self.canvas.update()

    def save_simulation(self):
        if not self.cached_scene_path: return
        has_gt = self.sim_a.gt_scene is not None
        sim_a_preds = self.sim_a.model and len(self.sim_a.pred_frames) > 0
        sim_b_preds = self.sim_b.model and len(self.sim_b.pred_frames) > 0
        if not has_gt and not sim_a_preds and not sim_b_preds: return

        # disable saving options for models that haven't generated predictions
        dialog = SaveSimulationDialog([Mode.MODEL_A if not sim_a_preds else None, Mode.MODEL_B if not sim_b_preds else None])
        if not dialog.exec():
            return

        model, file_format = dialog.get_values()
        target_sim = self.sim_a if model == Mode.MODEL_A else self.sim_b
        out_dir = Path("./predictions")

        if file_format == "mp4":
            self.start_mp4_export(model, out_dir)
        elif model != Mode.GT:
            # Ground truth data doesn't need exporting into .txt or .json
            target_sim.save_predictions(out_dir, file_format)

    def start_mp4_export(self, model: Mode, out_dir: Path):
        if model == Mode.GT:
            target_sim = self.sim_a
            frames_to_save = target_sim.gt_scene.frames
            base_color = config.Constants.GT_COLOR
        elif model == Mode.MODEL_A:
            target_sim = self.sim_a
            frames_to_save = target_sim.pred_frames
            base_color = config.Constants.MODEL_A_COLOR
        else:
            target_sim = self.sim_b
            frames_to_save = target_sim.pred_frames
            base_color = config.Constants.MODEL_B_COLOR

        predicted_scene = Scene(
            id=target_sim.gt_scene.id,
            frames=Frames(dict(frames_to_save)),
            bounding_box=target_sim.gt_scene.bounding_box,
            fps=target_sim.gt_scene.fps,
            frame_step=target_sim.gt_scene.frame_step,
            tag=target_sim.gt_scene.tag
        )

        out_dir_path = str(out_dir / target_sim.gt_scene.id)

        # Indicate work in background
        self.sim_control_panel.btn_save.setText("Exporting MP4...")
        self.sim_control_panel.btn_save.setEnabled(False)

        self.video_thread = VideoMakerThread(predicted_scene, out_dir_path, "prediction", base_color)
        self.video_thread.finished_export.connect(self.on_mp4_export_finished)
        self.video_thread.start()

    def on_mp4_export_finished(self, success: bool, msg: str):
        self.sim_control_panel.btn_save.setText("Save Simulation")
        self.sim_control_panel.btn_save.setEnabled(True)

        if success:
            print("[INFO] Background video export completed successfully!")
        else:
            print(f"[ERROR] Background video export failed: {msg}")
        self.video_thread = None


    def toggle_simulation(self):
        if self.sim_a.is_worker_running() or self.sim_b.is_worker_running():
            self.stop_simulation()
        else:
            self.run_simulation()

    def run_simulation(self):
        if not self.cached_scene_path: return

        sims_running = False
        for sim, mode in [(self.sim_a, Mode.MODEL_A), (self.sim_b, Mode.MODEL_B)]:
            if sim.model and not sim.unloaded_model:
                sim.start_simulation_async(
                    None,
                    self.on_new_frame_generated,
                    self.check_finished,
                    self.config_panel.goal_radius,
                    self.config_panel.compute_visibility
                )
                self.active_view_group.set_enabled(mode, True)
                self.overlay_view_group.set_enabled(mode, True)
                sims_running = True

        if sims_running:
            self.overlay_view_group.set_enabled(Mode.GT, True)
            self.sim_control_panel.set_simulation_state(is_simulating=True)

    def check_finished(self):
        if not self.sim_a.is_worker_running() and not self.sim_b.is_worker_running():
            self.stop_simulation()

    def stop_simulation(self):
        """Stops threads and synchronizes the playback UI state."""
        self.sim_a.stop_worker()
        self.sim_b.stop_worker()

        has_data = len(self.sim_a.pred_frames) > 0 or len(self.sim_b.pred_frames) > 0
        self.sim_control_panel.set_simulation_state(is_simulating=False, has_cache=has_data)

        self.sync_timeline(reset=not has_data)

    def on_new_frame_generated(self, frame_num, frame):
        self.sync_timeline()

    def sync_timeline(self, reset=False):
        """Synchronizes the limit of the scrubbable timeline with the total number of frames in GT/predictions."""
        len_gt = len(self.sim_a.gt_scene.frames) if self.sim_a.gt_scene else 0
        len_a = len(self.sim_a.pred_frames)
        len_b = len(self.sim_b.pred_frames)

        total_max = max(len_gt, len_a, len_b)
        self.timeline.set_max(max(0, total_max - 1))

        self.timeline.update_ticks(len_gt, len_a, len_b)

        if reset:
            self.timeline.set_value(0)

    def on_active_mode_changed(self, mode: Mode):
        self.canvas.set_active(mode)
        self.canvas.update()

    def on_overlay_mode_changed(self, mode: Mode):
        self.canvas.set_overlay(mode)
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
        """Method triggered by QTimer for advancing playback."""
        curr = self.timeline.value()
        if curr < self.timeline.maximum():
            self.timeline.set_value(curr + 1)
        else:
            self.toggle_playback()

    def seek(self, val: int):
        self.canvas.current_frame_idx = val

        self.sim_control_panel.update_metrics(Mode.MODEL_A, self.sim_a.get_ade(val), self.sim_a.get_fde(val))
        self.sim_control_panel.update_metrics(Mode.MODEL_B, self.sim_b.get_ade(val), self.sim_b.get_fde(val))

        self.canvas.update()

    def closeEvent(self, event: Any):
        if self.timer.isActive():
            self.timer.stop()
        self.sim_a.stop_worker()
        self.sim_b.stop_worker()
        event.accept()