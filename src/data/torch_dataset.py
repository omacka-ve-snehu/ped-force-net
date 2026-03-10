import torch
import numpy as np
from entities.scene import Scenes, Scene
from entities.batched_frames import BatchedFrames
from tqdm import tqdm
from tensordict import TensorDict, tensorclass
from typing import Optional

@tensorclass
class SceneInfo:
    pred_steps: int
    delta_time: float
    f_step: int
    positions_by_frame: torch.Tensor
    velocities_by_frame: torch.Tensor
    persons_mask_by_frame: torch.Tensor
    num_persons_by_frame: torch.Tensor
    person_id_map: torch.Tensor
    goals: torch.Tensor
    obstacles: torch.Tensor

class TorchSceneDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        scenes: Scenes,
        pred_horizon: float,
        dtype: torch.dtype = torch.float32,
        print_progress: bool = True,
        augmentation: int = 0
    ):
        self.pred_horizon = pred_horizon
        self.dtype = dtype
        self.print_progress = print_progress
        self.augmentation = augmentation
        self.scene_info = TensorDict({}, batch_size=[])
        self.samples = self._compute_samples(scenes)

    @staticmethod
    def _compute_scene_info(scene: Scene) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        frame_offset = next(iter(scene.frames.items()))[0]
        frame_ids = scene.frames.keys() # already sorted
        num_frames = max(frame_ids) - frame_offset + 1

        max_persons = max(len(frame.persons) for frame in scene.frames.values())    # maximum number of persons in any given frame
        max_person_id = max(person_id for frame in scene.frames.values() for person_id in frame.persons.keys())
        # (could add minimum person id for offset computation as well, right now expecting pid to start at 0)

        positions_by_frame = np.zeros((num_frames, max_persons, 2), dtype=np.float32)
        velocities_by_frame = np.zeros((num_frames, max_persons, 2), dtype=np.float32)
        persons_mask_by_frame = np.zeros((num_frames, max_persons), dtype=bool)

        person_id_map = -np.ones((num_frames, max_person_id + 1), dtype=np.int32)
        goals = np.zeros((max_person_id + 1, 2, 2), dtype=np.float32)

        for frame_id in frame_ids:
            frame_index = frame_id - frame_offset
            next_index = 0
            frame = scene.frames[frame_id]

            for person_id, person in frame.persons.items():
                goals[person_id] = np.stack((person.goal.p1.np_array, person.goal.p2.np_array))
                if person.velocity is not None:
                    person_id_map[frame_index, person_id] = next_index
                    positions_by_frame[frame_index, next_index] = person.position.np_array
                    velocities_by_frame[frame_index, next_index] = person.velocity.np_array
                    persons_mask_by_frame[frame_index, next_index] = True
                    next_index += 1

        first_frame = scene.frames[frame_offset]
        num_obstacles = len(first_frame.obstacles)
        obstacles = np.zeros((num_obstacles, 2, 2), dtype=np.float32)

        for obstacle_index, obstacle in enumerate(first_frame.obstacles):
            obstacles[obstacle_index] = np.stack((obstacle.p1.np_array, obstacle.p2.np_array))

        return (
            torch.from_numpy(positions_by_frame),
            torch.from_numpy(velocities_by_frame),
            torch.from_numpy(persons_mask_by_frame),
            torch.from_numpy(goals),
            torch.from_numpy(obstacles),
            torch.from_numpy(person_id_map)
            )

    def _compute_samples(self, scenes: Scenes) -> np.ndarray:
        """
        Computes samples (data points for training) for each scene, as well as scene-specific info.

        Parameters
        ----------
            scenes: Scenes

        Returns
        -------
        samples: np.ndarray
            A sample is a tuple consisting of (person_id, scene_index, end_frame, max_num_persons), where each
            scene_id (string) is replaced with scene_index (integer). max_num_persons refers to the maximum number of
            people that appear in pred_steps + 1 frames.
        """
        total_samples = 0
        for scene_id, scene in scenes.items():
            pred_steps = 0 if np.isnan(scene.fps) else int(scene.fps/scene.frame_step * self.pred_horizon)
            for traj in scene.frames.to_trajectories().values():
                total_samples += len(traj.get_frames_with_valid_predecessors(pred_steps + 1, scene.frame_step))

        if self.augmentation > 0:
            total_samples += (self.augmentation - 1) * total_samples

        if self.print_progress:
            sample_pbar = tqdm(total=total_samples, desc="Precalculating samples")

        samples = np.zeros((total_samples, 4), dtype=np.int16)
        samples_index = 0
        samples_index_step = max(1, self.augmentation)
        for scene_index, (scene_id, scene) in enumerate(scenes.items()):
            f_step = scene.frame_step
            delta_time = f_step / scene.fps
            pred_steps = 0 if np.isnan(scene.fps) else int(self.pred_horizon/delta_time)
            frame_offset = next(iter(scene.frames.items()))[0]

            positions_by_frame, velocities_by_frame, persons_mask_by_frame, goals, obstacles, person_id_map = self._compute_scene_info(scene)
            num_persons_by_frame = persons_mask_by_frame.sum(dim = 1, dtype=torch.int32)

            self.scene_info[str(scene_index)] = SceneInfo(
                pred_steps=pred_steps,
                delta_time=delta_time,
                f_step=f_step,
                positions_by_frame=positions_by_frame,
                velocities_by_frame=velocities_by_frame,
                persons_mask_by_frame=persons_mask_by_frame,
                num_persons_by_frame=num_persons_by_frame,
                person_id_map=person_id_map,
                goals=goals,
                obstacles=obstacles,
                batch_size=[]
            )

            trajectories = scene.frames.to_trajectories()
            for person_id, trajectory in trajectories.items():
                end_frames = trajectory.get_frames_with_valid_predecessors(pred_steps + 1, f_step) # in ascending order
                for end_frame in end_frames:
                    end_frame = end_frame - frame_offset
                    start_frame = end_frame - pred_steps * f_step

                    max_num_persons = num_persons_by_frame[start_frame:end_frame + 1:f_step].max()

                    sample = np.array([person_id, scene_index, end_frame, max_num_persons])
                    samples[samples_index:samples_index + samples_index_step] = np.tile(sample, (samples_index_step, 1))
                    samples_index += samples_index_step

                    if self.print_progress:
                        sample_pbar.update(samples_index_step)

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
        first_scene_id = str(data[0][1])

        pred_steps = self.scene_info[first_scene_id].pred_steps
        delta_time = self.scene_info[first_scene_id].delta_time
        num_steps = pred_steps + 1

        person_ids = np.zeros((batch_size,), dtype=np.int16)

        max_persons_batch = max(1, max(sample[3] for sample in data))
        max_obstacles_batch = max(1, max(len(self.scene_info[str(sample[1])].obstacles) for sample in data))

        batched_positions = torch.zeros((batch_size, num_steps, max_persons_batch, 2), dtype=self.dtype)
        batched_velocities = torch.zeros((batch_size, num_steps, max_persons_batch, 2), dtype=self.dtype)
        batched_persons_mask = torch.zeros((batch_size, num_steps, max_persons_batch), dtype=torch.bool)
        batched_obstacles = torch.zeros((batch_size, max_obstacles_batch, 2, 2), dtype=self.dtype)
        batched_obstacles_mask = torch.zeros((batch_size, max_obstacles_batch), dtype=torch.bool)

        focus_positions = torch.zeros((batch_size, 2), dtype=self.dtype)
        focus_velocities = torch.zeros((batch_size, 2), dtype=self.dtype)
        focus_goals = torch.zeros((batch_size, 2, 2), dtype=self.dtype)

        gt_next_positions = torch.zeros((batch_size, pred_steps, 2), dtype=self.dtype) if pred_steps > 0 else None

        rows_indices = torch.arange(num_steps)  # allows to index multiple tensors at different places in one slice
        for i, sample in enumerate(data):
            person_id, scene_index, end_frame, max_persons = sample

            scene = self.scene_info[str(scene_index)]
            person_ids[i] = person_id

            f_step = scene.f_step
            start_frame = end_frame - pred_steps * f_step

            num_obstacles = len(scene.obstacles)
            person_indices = scene.person_id_map[start_frame:end_frame + 1:f_step, person_id]
            last_person_indices = scene.num_persons_by_frame[start_frame:end_frame + 1:f_step] - 1

            batched_positions[i,:,:max_persons] = scene.positions_by_frame[start_frame:end_frame + 1:f_step,:max_persons]
            batched_velocities[i,:,:max_persons] = scene.velocities_by_frame[start_frame:end_frame + 1:f_step,:max_persons]
            batched_persons_mask[i,:,:max_persons] = scene.persons_mask_by_frame[start_frame:end_frame + 1:f_step,:max_persons]

            # inserts last persons positions and velocities, effectively deleting focus person from other persons' info
            batched_positions[i,rows_indices,person_indices] = batched_positions[i,rows_indices,last_person_indices]
            batched_velocities[i,rows_indices,person_indices] = batched_velocities[i,rows_indices,last_person_indices]
            batched_persons_mask[i,rows_indices,last_person_indices] = False
            batched_positions[i,rows_indices,last_person_indices] = 0
            batched_velocities[i,rows_indices,last_person_indices] = 0

            batched_obstacles[i,:num_obstacles] = scene.obstacles
            batched_obstacles_mask[i,:num_obstacles] = True

            focus_positions[i] = scene.positions_by_frame[start_frame,person_indices[0]]
            focus_velocities[i] = scene.velocities_by_frame[start_frame,person_indices[0]]
            focus_goals[i] = scene.goals[person_id]
            if gt_next_positions is not None:
                gt_next_indices = torch.arange(start = start_frame + 1, end = end_frame + 1, step = f_step)
                gt_next_positions[i] = scene.positions_by_frame[gt_next_indices, person_indices[1:]]

        if max_persons_batch > 1:
            batched_positions = batched_positions[:,:,:max_persons_batch - 1]   # resizes to match the max number of other persons   
            batched_velocities = batched_velocities[:,:,:max_persons_batch - 1]
            batched_persons_mask = batched_persons_mask[:,:,:max_persons_batch - 1]

        if self.augmentation > 0:
            angles = 2 * np.pi * torch.rand((batch_size,), dtype=torch.float32)
            flips = torch.where(torch.rand((batch_size,)) > 0.5, -1.0, 1.0)
            cos_angles = torch.cos(angles)
            sin_angles = torch.sin(angles)

            r_mat = torch.stack([
                torch.stack([flips * cos_angles, -sin_angles], dim=1),
                torch.stack([flips * sin_angles, cos_angles], dim=1)
            ], dim=1).to(self.dtype)    # shape (B, 2, 2)

            batched_positions = torch.einsum('bxy,btpy->btpx', r_mat, batched_positions)
            batched_velocities = torch.einsum('bxy,btpy->btpx', r_mat, batched_velocities)

            batched_obstacles = torch.einsum('bxy,boiy->boix', r_mat, batched_obstacles)
            flip_indices = (flips < 0)
            batched_obstacles[flip_indices] = batched_obstacles[flip_indices].flip(dims=[2])

            focus_positions = torch.einsum('bxy,by->bx', r_mat, focus_positions)
            focus_velocities = torch.einsum('bxy,by->bx', r_mat, focus_velocities)
            focus_goals = torch.einsum('bxy,biy->bix', r_mat, focus_goals)

            if gt_next_positions is not None:
                gt_next_positions = torch.einsum('bxy,bty->btx', r_mat, gt_next_positions).contiguous()

        torch._dynamo.mark_dynamic(batched_positions, [1, 2])
        torch._dynamo.mark_dynamic(batched_velocities, [1, 2])
        torch._dynamo.mark_dynamic(batched_persons_mask, [1, 2])
        torch._dynamo.mark_dynamic(batched_obstacles, [1])
        torch._dynamo.mark_dynamic(batched_obstacles_mask, [1])

        batched_features = (
            person_ids,
            delta_time,
            pred_steps,
            (focus_positions, focus_velocities, focus_goals),
            (batched_positions, batched_velocities, batched_persons_mask),
            (batched_obstacles, batched_obstacles_mask)
        )
        return batched_features, gt_next_positions

    @staticmethod
    def prepare_prediction_batch(frame) -> Optional[BatchedFrames]:
        persons = {pid: person for pid, person in frame.persons.items() if person.velocity}
        if not persons:
            return None

        person_ids = np.array(list(persons.keys()))
        n_persons = len(persons)

        focus_positions = torch.zeros((n_persons, 2), dtype=torch.float32)
        focus_velocities = torch.zeros((n_persons, 2), dtype=torch.float32)
        focus_goals = torch.zeros((n_persons, 2, 2), dtype=torch.float32)

        for i, person in enumerate(persons.values()):
            focus_positions[i] = torch.from_numpy(person.position.np_array)
            focus_velocities[i] = torch.from_numpy(person.velocity.np_array)
            focus_goals[i] = torch.stack((
                torch.from_numpy(person.goal.p1.np_array),
                torch.from_numpy(person.goal.p2.np_array)
            ))

        batched_positions = focus_positions.unsqueeze(0).unsqueeze(0).expand(n_persons, 1, n_persons, 2)
        batched_velocities = focus_velocities.unsqueeze(0).unsqueeze(0).expand(n_persons, 1, n_persons, 2)
        batched_persons_mask = 1.0 - torch.eye(n_persons, dtype=torch.float32).unsqueeze(1)

        n_obstacles = len(frame.obstacles)
        batched_obstacles = torch.zeros((n_persons, n_obstacles, 2, 2), dtype=torch.float32)
        batched_obstacles_mask = torch.ones((n_persons, n_obstacles), dtype=torch.bool)

        indices = torch.arange(n_persons)
        for i, obstacle in enumerate(frame.obstacles):
            batched_obstacles[indices, i] = torch.stack((
                torch.from_numpy(obstacle.p1.np_array),
                torch.from_numpy(obstacle.p2.np_array)
            ))

        return BatchedFrames(
            person_ids,
            0.0,
            1,
            (focus_positions, focus_velocities, focus_goals),
            (batched_positions, batched_velocities, batched_persons_mask),
            (batched_obstacles, batched_obstacles_mask)
        )

class SceneBatchSampler(torch.utils.data.Sampler):
    """
    Batch sampler for TorchSceneDataset. Yields batches of indices corresponding to samples all with the same frame rate.
    """
    def __init__(
        self,
        data_source: 'TorchSceneDataset',
        batch_size: int,
        shuffle: bool = False,
        drop_last: bool = True,
        generator: torch.Generator = None
    ):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.generator = generator
        self.data, self.len = self._compute_indices(data_source)

    def _compute_indices(self, data_source: 'TorchSceneDataset'):
        """
        Divides sample indices into buckets based on scene frame rate.
        """
        scene_info = data_source.scene_info
        samples = data_source.samples
        data = {}
        for i, sample in enumerate(samples):
            scene_index = str(sample[1])
            pred_steps = str(scene_info[scene_index].pred_steps)
            if pred_steps in data:
                data[pred_steps].append(i)
            else:
                data[pred_steps] = [i]

        total = 0
        for pred_steps, samples in data.items():
            data[pred_steps] = np.array(samples, dtype=np.int32)
            if not self.drop_last:
                total += (len(samples) + self.batch_size - 1) // self.batch_size
            else:
                total += len(samples) // self.batch_size
        tensor_data = TensorDict(data, batch_size=[])
        return tensor_data, total

    def __len__(self):
        return self.len

    def __iter__(self):
        """
        Returns generator.
        """
        if self.generator is None:
            seed = int(torch.empty((), dtype=torch.int32).random_().item())
            generator = torch.Generator()
            generator.manual_seed(seed)
        else:
            generator = self.generator

        batches = np.zeros((self.__len__(), self.batch_size), dtype=np.int32)
        num_samples_per_batch = np.full((self.__len__()), self.batch_size, dtype=np.int32)
        idx = 0
        for samples in self.data.values():
            if self.shuffle:
                perm = torch.randperm(len(samples), generator=generator).numpy()
                samples = samples[perm]
            n = len(samples) - len(samples) % self.batch_size
            for i in range(0, n, self.batch_size):
                batches[idx] = samples[i:i + self.batch_size]
                idx += 1
            if not self.drop_last:
                rest = len(samples) % self.batch_size
                batches[idx,:rest] = samples[n:]
                num_samples_per_batch[idx] = rest
                idx += 1

        if self.shuffle:
            for i in torch.randperm(len(batches), generator = generator).tolist():
                yield batches[i,:num_samples_per_batch[i]]
        else:
            for i in range(len(batches)):
                yield batches[i,:num_samples_per_batch[i]]