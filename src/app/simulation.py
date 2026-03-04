from pathlib import Path
import torch
import gc
from PyQt6.QtCore import QThread, pyqtSignal
from utils.io_utils import load_scene, load_model

class SimulationWorker(QThread):
    frame_generated = pyqtSignal(int, object)
    finished = pyqtSignal()

    def __init__(self, initial_scene, model, steps, goal_radius):
        super().__init__()
        self.initial_scene = initial_scene
        self.model = model
        self.steps = steps
        self.goal_radius = goal_radius
        self._is_running = True

    def stop(self):
        self._is_running = False

    def run(self):
        scene = self.initial_scene
        frame_step = scene.frame_step
        delta_time = frame_step / scene.fps

        first_f_num = list(scene.frames.keys())[0]
        current_frame = scene.frames[first_f_num]

        finished_ids = set()
        all_pids = set([pid for frame in scene.frames.values() for pid in frame.persons.keys() if frame.persons[pid].velocity])
        i = 0

        while True:
            if (
                not self._is_running or
                finished_ids == all_pids or
                (self.steps and i >= self.steps)
            ): break

            pred = self.model.predict(current_frame, return_visibility_masks=True)
            acc_pred = {}
            obs_mask = {}
            for pid, item in pred.items():
                acc_pred[pid] = item[0]
                obs_mask[pid] = item[1]

            current_frame = current_frame.set_accelerations(acc_pred)
            current_frame = current_frame.set_obstacle_masks(obs_mask)
            curr_f_num = first_f_num + i * frame_step
            self.frame_generated.emit(curr_f_num, current_frame)

            next_frame = current_frame.apply_kinematic_equation(delta_time, frame_step)

            # Handle Exits/Goals (Optional: remove people who reached goal)
            finished_ids.update(next_frame.get_person_ids_at_goal(self.goal_radius))
            finished_ids.update(next_frame.get_person_ids_outside(scene.bounding_box))

            # Add New Entrants (if defined in ground truth)
            next_f_num = first_f_num + (i + 1) * frame_step
            if next_f_num in scene.frames:
                next_frame = next_frame.add_persons(scene.frames[next_f_num].persons)
            next_frame = next_frame.remove_persons(finished_ids)

            current_frame = next_frame
            i += 1

        self.finished.emit()

class Simulation:
    def __init__(self, gt_scene = None, model = None):
        self.gt_scene = gt_scene
        self.pred_frames = {}
        self.trajectories_gt = {}
        self.trajectories_pred = {}
        self.model = model
        self.worker = None

        self.ade = []
        self.fde = []
        self.ade_sum = 0.0
        self.ade_count = 0
        self.fde_map = {}

    def reset_pred_frames(self):
        self.stop_worker()
        self.__init__(self.gt_scene, self.model)

    def load_scene(self, dataset_path, scene_file, fdm_win_size=20, rotate=0.0):
        self.stop_worker()
        self.__init__(model=self.model)
        self.gt_scene, _ = load_scene(dataset_path, scene_file, None, fdm_win_size=fdm_win_size, rotate=rotate, print_progress=False)
        self.gt_scene = self.gt_scene.approximate_accelerations(n_window_elements=fdm_win_size, fdm_method="central", print_progress=False)

    def load_model(self, model_path, model_type):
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

    def is_worker_running(self):
        if self.worker is None: return False
        try:
            return self.worker.isRunning()
        except RuntimeError:
            return False

    def stop_worker(self):
        if self.worker:
            try:
                if self.worker.isRunning():
                    self.worker.stop()
                    self.worker.wait()
            except RuntimeError:
                return
            self.worker = None

    def start_simulation_async(self, steps, on_frame_callback, on_finished_callback):
        if not self.model or not self.gt_scene: return
        self.stop_worker()

        self.pred_frames = {}
        self.ade = []
        self.fde = []
        self.ade_sum = 0.0
        self.ade_count = 0
        self.fde_map = {}

        self.worker = SimulationWorker(self.gt_scene, self.model, steps, goal_radius=1.0)
        self.worker.frame_generated.connect(self.handle_new_frame)
        self.worker.frame_generated.connect(on_frame_callback)  # Hook for UI update
        self.worker.finished.connect(on_finished_callback)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.start()

    def handle_new_frame(self, frame_num, frame_obj):
        # This method runs in the Main Thread (via Signal)
        self.pred_frames[frame_num] = frame_obj
        self._update_metrics(frame_num, frame_obj)

    def _update_metrics(self, frame_num, pred_frame):
        if not self.gt_scene or frame_num not in self.gt_scene.frames:
            return

        gt_frame = self.gt_scene.frames[frame_num]

        for pid, pred_person in pred_frame.persons.items():
            if pid in gt_frame.persons:
                gt_person = gt_frame.persons[pid]
                dist = (pred_person.position - gt_person.position).magnitude()

                self.ade_sum += dist
                self.ade_count += 1
                self.fde_map[pid] = dist

        if self.ade_count > 0:
            self.ade.append(self.ade_sum / self.ade_count)
        if len(self.fde_map) > 0:
            self.fde.append(sum(self.fde_map.values()) / len(self.fde_map))

    def get_pred_frame(self, idx):
        # Helper to get frame by index from the dict
        keys = sorted(list(self.pred_frames.keys()))
        if idx < len(keys):
            return self.pred_frames[keys[idx]]
        return None

    def get_gt_frame(self, idx):
        if self.gt_scene:
            keys = sorted(list(self.gt_scene.frames.keys()))
            if idx < len(keys):
                return self.gt_scene.frames[keys[idx]]
        return None

    def get_ade(self, idx):
        if len(self.ade) == 0:
            return None
        if idx >= len(self.ade):
            return self.ade[-1]
        return self.ade[idx]

    def get_fde(self, idx):
        if len(self.fde) == 0:
            return None
        if idx >= len(self.fde):
            return self.fde[-1]
        return self.fde[idx]