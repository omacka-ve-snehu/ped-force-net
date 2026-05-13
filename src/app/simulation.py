import torch
import gc

from pathlib import Path
from typing import Optional, Callable
from PyQt6.QtCore import QThread, pyqtSignal

from entities.frame import Frame, Frames
from entities.scene import Scene
from models.predictor import Predictor
from utils.io_utils import load_scene, load_model


class SimulationWorker(QThread):
    """Background worker thread for running the prediction."""

    frame_generated = pyqtSignal(int, object)
    finished = pyqtSignal()

    def __init__(
        self,
        initial_scene: Scene,
        model: Predictor,
        steps: Optional[int],
        goal_radius: float,
        return_sim_info: bool
    ):
        super().__init__()
        self.initial_scene = initial_scene
        self.model = model
        self.steps = steps
        self.goal_radius = goal_radius
        self._is_running = True
        self.return_sim_info = return_sim_info

    def stop(self):
        self._is_running = False

    def run(self):
        scene = self.initial_scene
        frame_step = scene.frame_step
        delta_time = frame_step / scene.fps

        first_f_num = list(scene.frames.keys())[0]
        current_frame = scene.frames[first_f_num]

        finished_ids = set()
        all_pids = set([
            pid for frame in scene.frames.values()
            for pid in frame.persons.keys()
            if frame.persons[pid].velocity
        ])
        i = 0

        while self._is_running and finished_ids != all_pids and not (self.steps and i >= self.steps):
            pred = self.model.predict(current_frame, return_sim_info=self.return_sim_info)
            current_frame = current_frame.update_persons(pred)

            curr_f_num = first_f_num + i * frame_step
            self.frame_generated.emit(curr_f_num, current_frame)

            next_frame = current_frame.apply_kinematic_equation(delta_time, frame_step)

            # remove pedestrians who reached their goal or are out of bounds
            finished_ids.update(next_frame.get_person_ids_at_goal(self.goal_radius))
            finished_ids.update(next_frame.get_person_ids_outside(scene.bounding_box))

            # add new pedestrians from GT data
            next_f_num = first_f_num + (i + 1) * frame_step
            if next_f_num in scene.frames:
                next_frame = next_frame.add_persons(scene.frames[next_f_num].persons)
            next_frame = next_frame.remove_persons(finished_ids)

            current_frame = next_frame
            i += 1

        self.finished.emit()

class Simulation:
    """Manages a model, its prediction and the GT scene. Tracks metrics and creates SimulationWorker.

    Attributes:
        gt_scene: GT scene.
        model: Predictor class.
        pred_frames: Predicted frames produced by the model.
        worker: Active SimulationWorker thread.
        unloaded_model: Tracks whether a model was explicitly unloaded, does not predict unless a new scene or model is loaded.
        ade / fde: Per-step metrics.
    """

    def __init__(self, gt_scene: Optional[Scene] = None, model: Optional[Predictor] = None):
        self.gt_scene = gt_scene
        self.pred_frames = Frames()
        self.model = model
        self.worker = None
        self.unloaded_model = False

        self.ade, self.fde = [], []
        self.ade_map, self.fde_map = {}, {}

    def load_scene(
        self,
        dataset_path: Path,
        scene_file: str,
        fdm_win_size: int = 12,
        rotate: float = 0.0
    ):
        """Loads a scene with applied rotation and approximates velocities, accelerations."""
        self.stop_worker()
        self.__init__(model=self.model)

        self.gt_scene, _ = load_scene(
            dataset_folder=dataset_path,
            scene_file=scene_file,
            scene_name=None,
            fdm_win_size=fdm_win_size,
            rotate=rotate,
            print_progress=False
        )
        self.gt_scene = self.gt_scene.approximate_accelerations(
            n_window_elements=fdm_win_size, fdm_method="central", print_progress=False
        )
        self.unloaded_model = False

    def load_model(self, model_path, model_type):
        """Loads a model into memory, safely clears previous memory."""
        self.stop_worker()

        if self.model:
            del self.model
            self.model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self.__init__(gt_scene=self.gt_scene)
        if model_type != "GT" and model_path:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = load_model(Path(model_path).parent, Path(model_path).name, model_type, device=device)
            self.pred_frames = Frames()
        self.unloaded_model = False

    def unload_model(self):
        self.stop_worker()
        self.unloaded_model = True

    def is_worker_running(self):
        if self.worker is None:
            return False
        try:
            return self.worker.isRunning()
        except RuntimeError:
            return False

    def stop_worker(self):
        if not self.worker:
            return
        try:
            if self.worker.isRunning():
                self.worker.stop()
                self.worker.wait()
        except RuntimeError:
            return
        self.worker = None

    def start_simulation_async(
        self,
        steps: Optional[int],
        on_frame_callback: Callable,
        on_finished_callback: Callable,
        goal_radius: float,
        return_sim_info: bool
    ):
        """
        Initializes a worker and starts a simulation asynchronously.

        Args:
            steps: Maximum number of predicted frames.
            on_frame_callback: Function that will be called on each frame prediction.
            on_finished_callback: Function that will be called on finished prediction.
            goal_radius: Radius of the goal at which pedestrians will be removed.
            return_sim_info: Whether to return visibility information.
        """
        if not self.model or not self.gt_scene: return
        self.stop_worker()
        self.pred_frames = Frames()
        self.ade, self.fde = [], []
        self.ade_map, self.fde_map = {}, {}

        self.worker = SimulationWorker(self.gt_scene, self.model, steps, goal_radius, return_sim_info)
        self.worker.frame_generated.connect(self.handle_new_frame)
        self.worker.frame_generated.connect(on_frame_callback)
        self.worker.finished.connect(on_finished_callback)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.start()

    def handle_new_frame(self, frame_num: int, frame_obj: Frame):
        self.pred_frames[frame_num] = frame_obj
        self.update_metrics(frame_num, frame_obj)

    def reset_pred_frames(self):
        self.stop_worker()
        self.__init__(self.gt_scene, self.model)

    def update_metrics(self, frame_num: int, pred_frame: Frame):
        if not self.gt_scene or frame_num not in self.gt_scene.frames:
            return

        gt_frame = self.gt_scene.frames[frame_num]

        for pid, pred_person in pred_frame.persons.items():
            if pid in gt_frame.persons:
                gt_person = gt_frame.persons[pid]
                dist = (pred_person.position - gt_person.position).magnitude()

                if pid not in self.ade_map:
                    self.ade_map[pid] = []
                self.ade_map[pid].append(dist)
                self.fde_map[pid] = dist

        if self.ade_map:
            person_means = [sum(dists) / len(dists) for dists in self.ade_map.values()]
            self.ade.append(sum(person_means) / len(person_means))
            self.fde.append(sum(self.fde_map.values()) / len(self.fde_map))

    def get_pred_frame(self, idx: int) -> Optional[Frame]:
        keys = sorted(list(self.pred_frames.keys()))
        if idx < len(keys):
            return self.pred_frames[keys[idx]]
        return None

    def get_gt_frame(self, idx: int) -> Optional[Frame]:
        if self.gt_scene:
            keys = sorted(list(self.gt_scene.frames.keys()))
            if idx < len(keys):
                return self.gt_scene.frames[keys[idx]]
        return None

    def get_ade(self, idx: int) -> Optional[float]:
        if len(self.ade) == 0:
            return None
        if idx >= len(self.ade):
            return self.ade[-1]
        return self.ade[idx]

    def get_fde(self, idx: int) -> Optional[float]:
        if len(self.fde) == 0:
            return None
        if idx >= len(self.fde):
            return self.fde[-1]
        return self.fde[idx]

    def save_predictions(self, path: Path, file_format: str):
        path = path / self.gt_scene.id / f"sim_prediction.{file_format}"
        path.parent.mkdir(parents=True, exist_ok=True)
        scene = Scene(
            id=self.gt_scene.id,
            frames=Frames(self.pred_frames),
            bounding_box=self.gt_scene.bounding_box,
            fps=self.gt_scene.fps,
            frame_step=self.gt_scene.frame_step,
            tag=self.gt_scene.tag
        )

        if file_format == "json":
            scene.to_json(path)
        elif file_format == "txt":
            scene.to_txt(path)