import torch
import numpy as np
from entities.scene import Scenes, Scene
from entities.frame import Frame
from entities.batched_frames import BatchedFrames
from tqdm import tqdm
from dataclasses import dataclass

@dataclass
class SceneInfo:
    pred_steps: int
    delta_time: float
    f_step: int
    positions_by_frame: torch.Tensor
    velocities_by_frame: torch.Tensor
    persons_mask_by_frame: torch.Tensor
    person_id_map: np.ndarray
    goals: torch.Tensor
    obstacles: torch.Tensor

class TorchSceneDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        scenes: Scenes,
        pred_horizon: float,
        dtype: torch.dtype,
        print_progress: bool = True,
    ):
        self.pred_horizon = pred_horizon
        self.dtype = dtype
        self.print_progress = print_progress
        self.scene_info = dict()
        self.samples = self._compute_samples(scenes)

    @staticmethod
    def _compute_scene_info(scene: Scene) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
        """
        Computes scene-specific data.

        Parameters
        ----------
            scene: Scene

        Returns
        -------
        positions_by_frame: torch.Tensor
            Positions of valid (have velocity) persons per frame

        velocities_by_frame: torch.Tensor
            Velocities of valid persons per frame

        persons_mask_by_frame: torch.Tensor
            Mask of valid persons in the scene per frame

        goals: torch.Tensor
            Mapping of person_id to their goal

        obstacles_by_scene: torch.Tensor
            Scene's obstacles

        person_id_map: np.ndarray
            Mapping of person_id to torch.Tensor index per frame
        """
        num_frames = len(scene.frames)
        frame_ids = scene.frames.keys() # already sorted

        max_persons = max(len(frame.persons) for frame in scene.frames.values())    # maximum number of persons in any given frame
        max_person_id = max(person_id for frame in scene.frames.values() for person_id in frame.persons.keys())
        # (could add minimum person id for offset computation as well, right now expecting pid to start at 1)

        positions_by_frame = np.zeros((num_frames, max_persons, 2), dtype=np.float32)
        velocities_by_frame = np.zeros((num_frames, max_persons, 2), dtype=np.float32)
        persons_mask_by_frame = np.zeros((num_frames, max_persons), dtype=bool)

        person_id_map = -np.ones((num_frames, max_person_id), dtype=np.int16)
        goals = np.zeros((max_person_id, 2), dtype=np.float32)

        for frame_index, frame_id in enumerate(frame_ids):
            next_index = 0
            frame = scene.frames[frame_id]

            for person_id, person in frame.persons.items():
                shifted_pid = person_id - 1
                goals[shifted_pid] = torch.from_numpy(person.goal.np_array)
                if person.velocity is not None:
                    person_id_map[frame_index, shifted_pid] = next_index
                    positions_by_frame[frame_index, next_index] = person.position.np_array
                    velocities_by_frame[frame_index, next_index] = person.velocity.np_array
                    persons_mask_by_frame[frame_index, next_index] = True
                    next_index += 1

        first_frame = next(iter(scene.frames.items()))[1]

        num_obstacles = len(first_frame.obstacles)
        obstacles = np.zeros((num_obstacles, 4), dtype=np.float32)

        for obstacle_index, obstacle in enumerate(first_frame.obstacles):
            obstacles[obstacle_index] = np.concatenate([obstacle.p1.np_array, obstacle.p2.np_array])

        return (
            torch.from_numpy(positions_by_frame),
            torch.from_numpy(velocities_by_frame),
            torch.from_numpy(persons_mask_by_frame),
            torch.from_numpy(goals),
            torch.from_numpy(obstacles),
            person_id_map
            )

    def _compute_samples(self, scenes: Scenes) -> list[tuple[int, str, list[int], int, int]]:
        """
        Computes samples (data points for training) for each scene, as well as scene-specific info.

        Parameters
        ----------
            scenes: Scenes

        Returns
        -------
        samples: list
            A sample is a tuple in the form: (person_id, scene_id, person_indices, start_frame, end_frame),
            where person_indices is the mapping of person's id to index in respective tensors 
        """
        samples = []
        
        if self.print_progress:
            total_samples = 0
            for scene_id, scene in scenes.items():
                pred_steps = 0 if np.isnan(scene.fps) else int(scene.fps / scene.frame_step * self.pred_horizon)
                for traj in scene.frames.to_trajectories().values():
                    total_samples += len(
                        traj.get_frames_with_valid_predecessors(pred_steps + 1, scene.frame_step)
                    )
            sample_pbar = tqdm(total=total_samples, desc="Precalculating samples")

        for scene_id, scene in scenes.items():
            f_step = scene.frame_step
            delta_time = f_step / scene.fps
            pred_steps = 0 if np.isnan(scene.fps) else int(self.pred_horizon/delta_time)
            frame_offset = next(iter(scene.frames.items()))[0]

            positions_by_frame, velocities_by_frame, persons_mask_by_frame, goals, obstacles, person_id_map = self._compute_scene_info(scene)

            num_persons_by_frame = persons_mask_by_frame.sum(dim = 1)

            self.scene_info[scene_id] = SceneInfo(
                pred_steps=pred_steps,
                delta_time=delta_time,
                f_step=f_step,
                positions_by_frame=positions_by_frame,
                velocities_by_frame=velocities_by_frame,
                persons_mask_by_frame=persons_mask_by_frame,
                person_id_map=person_id_map,
                goals=goals,
                obstacles=obstacles,
            )

            trajectories = scene.frames.to_trajectories()
            for person_id, trajectory in trajectories.items():
                end_frames = trajectory.get_frames_with_valid_predecessors(pred_steps + 1, f_step) # in ascending order
                for end_frame in end_frames:
                    end_frame = end_frame - frame_offset
                    start_frame = end_frame - pred_steps * f_step

                    num_persons = num_persons_by_frame[start_frame:end_frame + 1:f_step]
                    samples.append((person_id, scene_id, end_frame, num_persons))
                    if self.print_progress:
                        sample_pbar.update(1)

        if self.print_progress:
            sample_pbar.close()
        return samples

    def __len__ (self) -> int:
        return len(self.samples)

    def __getitem__ (self, idx: int) -> tuple:
        return self.samples[idx]

    def prepare_batch(self, data: list) -> tuple[tuple, torch.Tensor]:
        """
        Prepares a batch from list of samples. Generates batched tensors of data for the BatchedFrames initializing
        method and passes them to the calling function to create a BatchedFrames instance.
        """
        batch_size = len(data)
        first_scene_id = data[0][1]
        pred_steps = self.scene_info[first_scene_id].pred_steps
        delta_time = self.scene_info[first_scene_id].delta_time
        num_steps = pred_steps + 1

        person_ids = torch.zeros((batch_size,), dtype=torch.int16)

        max_persons_batch = max(1, max(sample[-1].max() for sample in data))
        max_obstacles_batch = max(1, max(self.scene_info[sample[1]]['num_obstacles'] for sample in data))

        batched_positions = torch.zeros((batch_size, num_steps, max_persons_batch, 2), dtype=self.dtype)
        batched_velocities = torch.zeros((batch_size, num_steps, max_persons_batch, 2), dtype=self.dtype)
        batched_persons_mask = torch.zeros((batch_size, num_steps, max_persons_batch), dtype=torch.bool)
        batched_obstacles = torch.zeros((batch_size, num_steps, max_obstacles_batch, 4), dtype=self.dtype)
        batched_obstacles_mask = torch.zeros((batch_size, num_steps, max_obstacles_batch), dtype=torch.bool)

        focus_positions = torch.zeros((batch_size, 2), dtype=self.dtype)
        focus_velocities = torch.zeros((batch_size, 2), dtype=self.dtype)
        focus_goals = torch.zeros((batch_size, 2), dtype=self.dtype)

        gt_next_positions = torch.zeros((batch_size, pred_steps, 2), dtype=self.dtype) if pred_steps > 0 else None

        rows_indices = torch.arange(num_steps)  # allows to index multiple tensors at different places in one slice        

        for i, sample in enumerate(data):
            person_id, scene_id, end_frame, num_persons = sample

            scene = self.scene_info[scene_id]
            person_ids[i] = person_id
            shifted_pid = person_id - 1

            f_step = scene.f_step
            start_frame = end_frame - pred_steps * f_step

            max_persons = num_persons.max()
            num_obstacles = len(scene.obstacles)
            person_indices = scene.person_id_map[start_frame:end_frame + 1:f_step, shifted_pid]

            batched_positions[i,:,:max_persons] = scene.positions_by_frame[start_frame:end_frame + 1:f_step,:max_persons]
            batched_velocities[i,:,:max_persons] = scene.velocities_by_frame[start_frame:end_frame + 1:f_step,:max_persons]
            batched_persons_mask[i,:,:max_persons] = scene.persons_mask_by_frame[start_frame:end_frame + 1:f_step,:max_persons]

            # inserts last persons positions and velocities, effectively deleting focus person from other persons' info
            batched_positions[i,rows_indices,person_indices] = batched_positions[i,rows_indices,num_persons - 1]
            batched_velocities[i,rows_indices,person_indices] = batched_velocities[i,rows_indices,num_persons - 1]
            batched_persons_mask[i,rows_indices,num_persons - 1] = False
            batched_positions[i,rows_indices,num_persons - 1] = 0
            batched_velocities[i,rows_indices,num_persons - 1] = 0

            batched_obstacles[i,:,:num_obstacles] = scene.obstacles
            batched_obstacles_mask[i,:,:num_obstacles] = True    

            focus_positions[i] = scene.positions_by_frame[start_frame,person_indices[0]]
            focus_velocities[i] = scene.velocities_by_frame[start_frame,person_indices[0]]
            focus_goals[i] = scene.goals[shifted_pid]
            if gt_next_positions is not None:
                gt_next_indices = torch.arange(start = start_frame + 1, end = end_frame + 1, step = f_step)
                gt_next_positions[i] = scene.positions_by_frame[gt_next_indices, person_indices[1:]]

        if max_persons_batch > 1:
            batched_positions = batched_positions[:,:,:max_persons_batch - 1]   # resizes to match the max number of other persons   
            batched_velocities = batched_velocities[:,:,:max_persons_batch - 1]
            batched_persons_mask = batched_persons_mask[:,:,:max_persons_batch - 1]

        batched_features = (
            person_ids,
            delta_time,
            pred_steps,
            (focus_positions, focus_velocities, focus_goals),
            (batched_positions, batched_velocities, batched_persons_mask),
            (batched_obstacles, batched_obstacles_mask)
        )
        return batched_features, gt_next_positions

class SceneBatchSampler(torch.utils.data.Sampler):
    """
    Batch sampler for TorchSceneDataset. Yields batches of indices of samples all with the same frame rate (prediction
    steps).
    """
    def __init__(
        self,
        data_source: 'TorchSceneDataset',
        batch_size: int,
        shuffle: bool = False,
        generator: torch.Generator = None
    ):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.generator = generator
        self.data, self.len = self._compute_indices(data_source, batch_size)

    @staticmethod
    def _compute_indices(data_source: 'TorchSceneDataset', batch_size: int):
        """
        Divides sample indices into buckets based on their frame rate.
        """
        scene_info = data_source.scene_info
        samples = data_source.samples
        data = {}
        for i, sample in enumerate(samples):
            scene_id = sample[1]
            pred_steps = scene_info[scene_id].pred_steps

            if pred_steps in data:
                data[pred_steps].append(i)
            else:
                data[pred_steps] = [i]

        total = 0
        for pred_steps, samples in data.items():
            data[pred_steps] = np.array(samples, dtype=np.int64)
            total += (len(samples) + batch_size - 1) // batch_size
        return data, total

    def __len__(self):
        return self.len

    def __iter__(self):
        """
        Returns generator. If shuffle=True, shuffles samples of each bucket, divides into blocks of size batch_size and
        finally shuffles batch_size blocks.
        """
        if self.generator is None:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            generator = torch.Generator()
            generator.manual_seed(seed)
        else:
            generator = self.generator

        batches = []
        for pred_steps, samples in self.data.items():
            if self.shuffle:
                perm = torch.randperm(len(samples), generator=generator).numpy()
                samples = samples[perm]
            for i in range(0, len(samples), self.batch_size):
                batches.append(samples[i:i + self.batch_size].tolist())

        if self.shuffle:
            for i in torch.randperm(len(batches), generator = generator).tolist():
                yield batches[i]
        else:
            for i in range(len(batches)):
                yield batches[i]
