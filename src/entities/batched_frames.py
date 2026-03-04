import torch
import numpy as np

def orientation(a, b, c) -> torch.Tensor:
    return (c[..., 1] - a[..., 1]) * (b[..., 0] - a[..., 0]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])

class BatchedFrames:
    def __init__(
        self,
        person_ids: np.ndarray,
        delta_time: float,
        pred_steps: int,
        focus_persons_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        other_persons_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        obstacles_data: tuple[torch.Tensor, torch.Tensor],
        epsilon: float = 1e-8,
    ):
        self.person_ids = person_ids        # ids are only used by model when predicting
        self.epsilon = epsilon
        self.steps_count = pred_steps
        self.step = 0
        self.delta_times = torch.full((len(self.person_ids),), delta_time, dtype=torch.float32)
        self.person_positions, self.person_velocities, self.person_goals = focus_persons_data
        self.other_positions, self.other_velocities, self.other_mask = other_persons_data
        self.obstacles, self.obstacles_mask = obstacles_data

    def to(self, device: torch.device, non_blocking: bool = False):
        self.delta_times = self.delta_times.to(device=device, non_blocking=non_blocking)

        self.person_positions = self.person_positions.to(device=device, non_blocking=non_blocking)
        self.person_velocities = self.person_velocities.to(device=device, non_blocking=non_blocking)
        self.person_goals = self.person_goals.to(device=device, non_blocking=non_blocking)

        self.other_positions = self.other_positions.to(device=device, non_blocking=non_blocking)
        self.other_velocities = self.other_velocities.to(device=device, non_blocking=non_blocking)
        self.other_mask = self.other_mask.to(device=device, non_blocking=non_blocking)
        self.obstacles = self.obstacles.to(device=device, non_blocking=non_blocking)
        self.obstacles_mask = self.obstacles_mask.to(device=device, non_blocking=non_blocking)

        return self
    
    def update(self, new_person_positions: torch.Tensor, new_person_velocities: torch.Tensor) -> None:
        self.person_positions = new_person_positions
        self.person_velocities = new_person_velocities
        self.step = self.step + 1

        if self.step >= self.steps_count:
            raise ValueError("No more steps to update.")

    @staticmethod
    def compute_individual_features(
        person_positions: torch.Tensor,  # (batch_size, 2)
        person_velocities: torch.Tensor,  # (batch_size, 2)
        person_goals: torch.Tensor,  # (batch_size, 2, 2)
        epsilon: float,
        return_positions: bool = False
    ) -> torch.Tensor:
        p1 = person_goals[:, 0]
        p2 = person_goals[:, 1]
        p1_to_p2 = p2 - p1

        p1_to_person = person_positions - p1  # (batch_size, 2)
        line_lengths_sq = torch.sum(p1_to_p2 ** 2, dim=1, keepdim=True)  # (batch_size, 1)
        projections = torch.sum(p1_to_person * p1_to_p2, dim=1, keepdim=True) / (line_lengths_sq + epsilon)
        projections = torch.clamp(projections, min=0, max=1)  # Clamp to segment [0, 1]
        closest_points = p1 + projections * p1_to_p2  # (batch_size, 2)

        diffs_to_goal = closest_points - person_positions
        dists_to_goal = torch.norm(diffs_to_goal, dim=1, keepdim=True)  # (batch_size, 1)
        directions = diffs_to_goal / (dists_to_goal + epsilon)  # (batch_size, 2)
        vel_towards_goal = torch.sum(person_velocities * directions, dim=1, keepdim=True)  # (batch_size, 1)
        if return_positions:
            features = torch.cat((
                person_velocities,  # Velocity components (batch_size, 2)
                directions,         # Direction to goal components (batch_size, 2)
                vel_towards_goal,    # Velocity towards goal (batch_size, 1)
                person_positions
            ), dim=1)  # Shape: (batch_size, 6)
        else:
            features = torch.cat((
                person_velocities,  # Velocity components (batch_size, 2)
                directions,         # Direction to goal components (batch_size, 2)
                vel_towards_goal,    # Velocity towards goal (batch_size, 1)
            ), dim=1)  # Shape: (batch_size, 6)
        return features

    @staticmethod
    def get_individual_feature_mapping(return_positions: bool = False):
        if return_positions:
            feature_names = ['vel_x', 'vel_y', 'goal_dir_x', 'goal_dir_y', 'goal_vel', 'pos_x', 'pos_y']
        else:
            feature_names = ['vel_x', 'vel_y', 'goal_dir_x', 'goal_dir_y', 'goal_vel']
        return {name: index for index, name in enumerate(feature_names)}

    @staticmethod
    def get_individual_feature_index(name: str, return_positions: bool = False):
        return BatchedFrames.get_individual_feature_mapping(return_positions)[name]

    @staticmethod
    def compute_interaction_features(
        person_positions: torch.Tensor,  # (batch_size, 2)
        person_velocities: torch.Tensor,  # (batch_size, 2)
        other_positions: torch.Tensor,  # (batch_size, M, 2)
        other_velocities: torch.Tensor,  # (batch_size, M, 2)
        epsilon: float
    ) -> torch.Tensor:
        diffs = (other_positions - person_positions[:, None, :]) # (batch_size, M, 2)
        distances = torch.norm(diffs, dim=2, keepdim=True)  # (batch_size, M, 1)
        directions = diffs / (distances + epsilon)  # (batch_size, M, 2)
        vel_diffs = (other_velocities - person_velocities[:, None, :])  # (batch_size, M, 2)
        relative_velocities = torch.norm(vel_diffs, dim=2, keepdim=True)  # (batch_size, M, 1)
        alignments = torch.sum(person_velocities[:, None, :] * directions, dim=2, keepdim=True)  # (batch_size, M, 1)

        interaction_features = torch.cat((
            distances,         # Distance (batch_size, M, 1)
            directions,        # Direction components (batch_size, M, 2)
            relative_velocities,  # Relative velocity (batch_size, M, 1)
            alignments         # Alignment (batch_size, M, 1)
        ), dim=2)  # Shape: (batch_size, M, 5)
        return interaction_features

    @staticmethod
    def get_interaction_feature_mapping():
        feature_names = ['dist', 'dir_x', 'dir_y', 'rel_vel', 'alig']
        return {name: index for index, name in enumerate(feature_names)}

    @staticmethod
    def get_interaction_feature_index(name: str):
        return BatchedFrames.get_interaction_feature_mapping()[name]

    @staticmethod
    def compute_obstacle_features(
        person_positions: torch.Tensor,  # (batch_size, 2)
        line_obstacles: torch.Tensor,  # (batch_size, n_line_obstacles, 2, 2)
        epsilon: float,
        return_signed_mask: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p1 = line_obstacles[:, :, 0]  # (batch_size, n_line_obstacles, 2)
        p2 = line_obstacles[:, :, 1]  # (batch_size, n_line_obstacles, 2)
        p1_to_p2 = p2 - p1  # (batch_size, n_line_obstacles, 2)

        # Compute projections of the person onto the line segment
        person_positions_exp = person_positions[:, None, :]  # (batch_size, 1, 2)
        p1_to_person = person_positions_exp - p1  # (batch_size, n_line_obstacles, 2)
        line_lengths_sq = torch.sum(p1_to_p2 ** 2, dim=2, keepdim=True)  # (batch_size, n_line_obstacles, 1)
        projections = torch.sum(p1_to_person * p1_to_p2, dim=2, keepdim=True) / (line_lengths_sq + epsilon)
        projections = torch.clamp(projections, min=0, max=1)  # Clamp to segment [0, 1]
        closest_points = p1 + projections * p1_to_p2  # (batch_size, n_line_obstacles, 2)

        # Combine p1, p2, and closest_points into a single tensor
        diff_closest = closest_points - person_positions_exp  # (batch_size, n, 2)
        diff_p1 = p1 - person_positions_exp  # (batch_size, n, 2)
        diff_p2 = p2 - person_positions_exp  # (batch_size, n, 2)

        dist_closest = torch.norm(diff_closest, dim=2, keepdim=True)  # (batch_size, n, 1)
        dist_p1 = torch.norm(diff_p1, dim=2, keepdim=True)
        dist_p2 = torch.norm(diff_p2, dim=2, keepdim=True)

        dir_closest = diff_closest / (dist_closest + epsilon)
        dir_p1 = diff_p1 / (dist_p1 + epsilon)
        dir_p2 = diff_p2 / (dist_p2 + epsilon)

        # Flatten to (batch_size, n, 9)
        obstacle_features = torch.cat([
            dist_closest, dir_closest,
            dist_p1, dir_p1,
            dist_p2, dir_p2,
        ], dim=2)

        # ray calculation
        ray_target_projections = torch.clamp(projections, min=1e-6, max=1.0 - 1e-6)  # shrink wall segments to account for corner occlusion
        ray_targets = p1 + ray_target_projections * p1_to_p2

        A = person_positions[:, None, None, :]
        B = ray_targets[:, :, None, :]
        C = p1[:, None, :, :]
        D = p2[:, None, :, :]

        intersects = (orientation(A, B, C) * orientation(A, B, D) < 0) & \
                     (orientation(C, D, A) * orientation(C, D, B) < 0)
        num_intersections = intersects.sum(dim=2, dtype=torch.int32)  # (batch_size, n_line_obstacles)
        visibility_mask = (num_intersections == 0)

        if return_signed_mask:
            signs = torch.sign(orientation(p1, p2, person_positions_exp))
            return obstacle_features, signs * visibility_mask

        return obstacle_features, visibility_mask

    @staticmethod
    def get_obstacle_feature_mapping():
        feature_names = [
            'dist_closest', 'dir_closest_x', 'dir_closest_y', 
            'dist_p1', 'dir_p1_x', 'dir_p1_y',
            'dist_p2', 'dir_p2_x', 'dir_p2_y'
        ]
        return {name: index for index, name in enumerate(feature_names)}

    @staticmethod
    def get_obstacle_feature_index(name: str):
        return BatchedFrames.get_obstacle_feature_mapping()[name]

    def compute_all_features(
        self,
        return_positions: bool = False,
        return_distances: bool = False
    ) -> (tuple[tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor] |
          tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]):
        """
        Returns preprocessed tensor features. 
        
        The first tensor in the tuple is reserved for the individual features. The second represents
        the interaction features together with its mask. Third, also with mask, corresponds to the
        obstacle features.
        """
        individual_features = self.compute_individual_features(
            self.person_positions,
            self.person_velocities,
            self.person_goals,
            self.epsilon,
            return_positions
        )
        interaction_features = self.compute_interaction_features(
            self.person_positions,
            self.person_velocities,
            self.other_positions[:,self.step,:,:],
            self.other_velocities[:,self.step,:,:],
            self.epsilon
        )
        obstacle_features, visibility_mask = self.compute_obstacle_features(
            self.person_positions,
            self.obstacles,
            self.epsilon,
            return_distances
        )
        interaction = (interaction_features, self.other_mask[:,self.step,:])
        obstacle = (obstacle_features, self.obstacles_mask * visibility_mask.abs().to(dtype=torch.bool))
        features = (individual_features, interaction, obstacle)
        if return_distances:
            interaction_distances = interaction_features[:, :, 0]
            obstacle_distances = obstacle_features[:, :, 0] * visibility_mask
            return features, interaction_distances, obstacle_distances
        return features

    def get_delta_times(self) -> torch.Tensor:
        return self.delta_times
