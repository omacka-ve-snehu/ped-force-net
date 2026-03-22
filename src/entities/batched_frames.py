import torch
import numpy as np

def orientation(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return (c[..., 1] - a[..., 1]) * (b[..., 0] - a[..., 0]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])

def calculate_closest_points(p1: torch.Tensor, p2: torch.Tensor, persons: torch.Tensor,
                             epsilon: float) -> torch.Tensor:
    p1_to_p2 = p2 - p1
    p1_to_person = persons - p1

    denominator = torch.sum(p1_to_p2 ** 2, dim=-1, keepdim=True)
    projections = torch.sum(p1_to_person * p1_to_p2, dim=-1, keepdim=True) / (denominator + epsilon)
    projections = torch.clamp(projections, min=0, max=1)

    closest_points = p1 + projections * p1_to_p2
    return closest_points

class BatchedFrames:
    def __init__(
        self,
        person_ids: np.ndarray,
        delta_time: float,
        pred_steps: int,
        focus_persons_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        other_persons_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        obstacles_data: tuple[torch.Tensor, torch.Tensor],
        epsilon: float = 1e-4,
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

    def apply_augmentation(self, ys: torch.Tensor | None = None) -> torch.Tensor:
        batch_size = len(self.person_ids)
        device = self.person_positions.device
        dtype = self.person_positions.dtype

        angles = 2 * torch.pi * torch.rand((batch_size,), dtype=torch.float32, device=device)
        flips = torch.where(torch.rand((batch_size,), device=device) > 0.5, -1.0, 1.0)
        cos_angles = torch.cos(angles)
        sin_angles = torch.sin(angles)

        r_mat = torch.stack([
            torch.stack([flips * cos_angles, -sin_angles], dim=1),
            torch.stack([flips * sin_angles, cos_angles], dim=1)
        ], dim=1).to(dtype)

        self.person_positions = torch.einsum('bxy,by->bx', r_mat, self.person_positions).contiguous()
        self.person_velocities = torch.einsum('bxy,by->bx', r_mat, self.person_velocities).contiguous()
        self.person_goals = torch.einsum('bxy,biy->bix', r_mat, self.person_goals).contiguous()

        self.other_positions = torch.einsum('bxy,btpy->btpx', r_mat, self.other_positions).contiguous()
        self.other_velocities = torch.einsum('bxy,btpy->btpx', r_mat, self.other_velocities).contiguous()

        self.obstacles = torch.einsum('bxy,boiy->boix', r_mat, self.obstacles).contiguous()
        flip_indices = (flips < 0)
        self.obstacles[flip_indices] = self.obstacles[flip_indices].flip(dims=[2])

        if ys is not None:
            ys = torch.einsum('bxy,bty->btx', r_mat, ys).contiguous()
        return ys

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
    def compute_corner_peeking(
        p1: torch.Tensor,
        p2: torch.Tensor,
        person_positions: torch.Tensor,
        is_p1_visible: torch.Tensor,
        is_p2_visible: torch.Tensor,
        visibility_mask: torch.Tensor,
        epsilon: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p1_to_p2 = p2 - p1
        # Setup broadcasting to check CCW Adjacency (Using L1 norm for extreme speed)
        p1_target = p1.unsqueeze(2)  # Targets (Hidden walls)
        p2_target = p2.unsqueeze(2)
        p1_occluder = p1.unsqueeze(1)  # Occluders (Visible walls)
        p2_occluder = p2.unsqueeze(1)

        # Peek from P1: Hidden Wall's P1 touches a VISIBLE P2 of another wall
        touch_visible_p2 = (torch.abs(p1_target - p2_occluder).sum(dim=-1) < epsilon) & is_p2_visible
        peek_p1 = touch_visible_p2.any(dim=-1) & ~visibility_mask

        # Peek from P2: Hidden Wall's P2 touches a VISIBLE P1 of another wall
        touch_visible_p1 = (torch.abs(p2_target - p1_occluder).sum(dim=-1) < epsilon) & is_p1_visible
        peek_p2 = touch_visible_p1.any(dim=-1) & ~visibility_mask

        # Create the small fake visible segments for the peeked walls
        peek_dist = 0.15
        wall_lengths = torch.norm(p1_to_p2, dim=-1, keepdim=True)
        wall_dirs = p1_to_p2 / (wall_lengths + epsilon)
        actual_peek = torch.clamp(wall_lengths, max=peek_dist)  # Prevent peeking past the wall's length

        peek_radius = 1.0
        closest_point = calculate_closest_points(p1, p2, person_positions, epsilon)
        wall_dists = torch.norm(closest_point - person_positions, dim=-1)
        is_close = wall_dists < peek_radius

        # If peeking from p1, segment is [p1, p1 + peek]. If from p2, segment is [p2 - peek, p2].
        p1_peek = torch.where(peek_p1.unsqueeze(-1), p1, p2 - actual_peek * wall_dirs)
        p2_peek = torch.where(peek_p1.unsqueeze(-1), p1 + actual_peek * wall_dirs, p2)

        # Merge the fake peek walls with the standard visibility arrays
        is_peek = (peek_p1 | peek_p2) & is_close

        return p1_peek, p2_peek, is_peek

    @staticmethod
    def compute_intersect_mask(
        p1: torch.Tensor,
        p2: torch.Tensor,
        person_positions: torch.Tensor,
        n_segments: int
    ) -> torch.Tensor:
        batch_size, n_walls = p1.shape[0], p1.shape[1]
        p1_to_p2 = p2 - p1

        t = torch.linspace(0, 1, n_segments, device=p1.device).view(1, 1, n_segments, 1)
        wall_points = p1.unsqueeze(2) + t * p1_to_p2.unsqueeze(2)
        # Shrink the ray target 0.01% towards the pedestrian so the ray stops right before touching the wall, preventing self-occlusion artifacts.
        ray_targets = wall_points - (wall_points - person_positions.unsqueeze(2)) * 1e-4

        A = person_positions.view(batch_size, 1, 1, 1, 2)
        B = ray_targets.unsqueeze(3)  # (batch_size, n_line_obstacles, s_points, 1, 2)
        C = p1.view(batch_size, 1, 1, n_walls, 2)
        D = p2.view(batch_size, 1, 1, n_walls, 2)

        # Checks if ray (A -> B_ray) is intersected by occluder (C -> D)
        intersects = (orientation(A, B, C) * orientation(A, B, D) < 0) & \
                     (orientation(C, D, A) * orientation(C, D, B) < 0)

        # A wall cannot occlude itself
        eye = torch.eye(n_walls, dtype=torch.bool, device=p1.device).view(1, n_walls, 1, n_walls)
        intersects.masked_fill_(eye, False)

        return intersects

    @staticmethod
    def compute_obstacle_truncation(
        p1: torch.Tensor,
        p2: torch.Tensor,
        person_positions: torch.Tensor,
        n_segments: int,
        epsilon: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p1_to_p2 = p2 - p1

        intersects = BatchedFrames.compute_intersect_mask(p1, p2, person_positions, n_segments)
        is_point_visible = ~(intersects.any(dim=-1))  # (batch_size, n_walls, s_points)

        # Find the first and last index of visible points on a line segment
        vis_int = is_point_visible.int()
        first_vis_idx = torch.argmax(vis_int, dim=-1)  # (batch_size, n_walls)
        last_vis_idx = (n_segments - 1) - torch.argmax(vis_int.flip(dims=[-1]), dim=-1)

        # Prevents a visible wall segment of length 0
        visibility_mask = is_point_visible.any(dim=-1) & (first_vis_idx != last_vis_idx)  # (batch_size, n_walls)

        # Find visible line segments
        t_start = first_vis_idx.float() / (n_segments - 1)
        t_end = last_vis_idx.float() / (n_segments - 1)

        p1_vis = p1 + t_start.unsqueeze(-1) * p1_to_p2
        p2_vis = p1 + t_end.unsqueeze(-1) * p1_to_p2

        is_p1_visible = ((first_vis_idx == 0) & visibility_mask).unsqueeze(1)
        is_p2_visible = ((last_vis_idx == n_segments - 1) & visibility_mask).unsqueeze(1)

        p1_peek, p2_peek, is_peek = BatchedFrames.compute_corner_peeking(p1, p2, person_positions, is_p1_visible, is_p2_visible, visibility_mask, epsilon)

        # Merge the fake peek walls with the standard visibility arrays
        p1_vis = torch.where(is_peek.unsqueeze(-1), p1_peek, p1_vis)
        p2_vis = torch.where(is_peek.unsqueeze(-1), p2_peek, p2_vis)
        visibility_mask = visibility_mask | is_peek

        return p1_vis, p2_vis, visibility_mask

    @staticmethod
    def compute_obstacle_features(
        person_positions: torch.Tensor,  # (batch_size, 2)
        line_obstacles: torch.Tensor,  # (batch_size, n_line_obstacles, 2, 2)
        epsilon: float,
        return_signed_mask: bool = False,
        return_visible_obstacles: bool = False,
        n_segments: int = 30
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p1 = line_obstacles[:, :, 0]  # (batch_size, n_line_obstacles, 2)
        p2 = line_obstacles[:, :, 1]  # (batch_size, n_line_obstacles, 2)
        person_positions_exp = person_positions.unsqueeze(1)

        p1_vis, p2_vis, visibility_mask = BatchedFrames.compute_obstacle_truncation(p1, p2, person_positions_exp, n_segments, epsilon)

        # Find the closest visible point
        closest_points_vis = calculate_closest_points(p1_vis, p2_vis, person_positions_exp, epsilon)

        def get_features(points: torch.Tensor, persons: torch.Tensor):
            diff = points - persons
            dist = torch.norm(diff, dim=-1, keepdim=True)
            direction = diff / (dist + epsilon)
            return diff, dist, direction

        diff_closest, dist_closest, dir_closest = get_features(closest_points_vis, person_positions_exp)
        diff_p1, dist_p1, dir_p1 = get_features(p1_vis, person_positions_exp)
        diff_p2, dist_p2, dir_p2 = get_features(p2_vis, person_positions_exp)

        obstacle_features = torch.cat([
            dist_closest, dir_closest,
            dist_p1, dir_p1,
            dist_p2, dir_p2,
        ], dim=-1)

        if return_visible_obstacles:
            visible_obstacles = torch.stack((p1_vis, p2_vis), dim=-2)
            obstacle_features = (obstacle_features, visible_obstacles)

        if return_signed_mask:
            signed_visibility_mask = visibility_mask * torch.sign(orientation(p1, p2, person_positions_exp))
            return obstacle_features, signed_visibility_mask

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
        return_distances: bool = False,
        return_visible_obstacles: bool = False
    ) -> tuple:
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
            return_distances,
            return_visible_obstacles
        )
        interaction = (interaction_features, self.other_mask[:,self.step,:])
        obstacle = (obstacle_features[0] if return_visible_obstacles else obstacle_features,
                    self.obstacles_mask * visibility_mask.abs().to(dtype=torch.bool))
        features = (individual_features, interaction, obstacle)

        torch._dynamo.mark_dynamic(interaction[0], 1)
        torch._dynamo.mark_dynamic(interaction[1], 1)
        torch._dynamo.mark_dynamic(obstacle[0], 1)
        torch._dynamo.mark_dynamic(obstacle[1], 1)

        if return_distances:
            interaction_distances = interaction_features[:, :, 0]
            obstacle_distances = obstacle_features[:, :, 0] * visibility_mask
            return features, interaction_distances, obstacle_distances

        if return_visible_obstacles:
            return features, obstacle_features[1]
        return features

    def get_delta_times(self) -> torch.Tensor:
        return self.delta_times

    @staticmethod
    def torch_compile():
        BatchedFrames.compute_individual_features = staticmethod(
            torch.compile(BatchedFrames.compute_individual_features, fullgraph=True)
        )
        BatchedFrames.compute_interaction_features = staticmethod(
            torch.compile(BatchedFrames.compute_interaction_features, fullgraph=True)
        )
        BatchedFrames.compute_obstacle_features = staticmethod(
            torch.compile(BatchedFrames.compute_obstacle_features, fullgraph=True)
        )