from typing import Optional

import torch
import numpy as np

def relation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Relation operator.
    Returns < 0 if 'b' lies to the left of 'a'
    Returns > 0 if 'b' lies to the right of 'a'
    """
    return a[..., 1] * b[..., 0] - a[..., 0] * b[..., 1]

def get_magnitude_and_direction(vector: torch.Tensor, epsilon: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the norm and unit direction of a vector. If a vector is near-zero, returns a zero vector and zero norm."""
    mag_sq = torch.sum(vector ** 2, dim=-1, keepdim=True)
    near_zero = mag_sq < (epsilon ** 2)

    norm = torch.sqrt(torch.clamp(mag_sq, min=epsilon ** 2))
    norm = torch.where(near_zero, torch.zeros_like(norm), norm)
    direction = vector / norm
    direction = torch.where(near_zero.expand_as(direction), torch.zeros_like(direction), direction)
    return norm, direction

def compute_closest_points(
    p1: torch.Tensor,
    p2: torch.Tensor,
    persons: torch.Tensor,
    epsilon: float
) -> torch.Tensor:
    """Calculates the orthogonal projection of points onto line segments [p1, p2]."""
    p1_to_p2 = p2 - p1
    p1_to_person = persons - p1

    denominator = torch.sum(p1_to_p2 ** 2, dim=-1, keepdim=True)
    projections = torch.sum(p1_to_person * p1_to_p2, dim=-1, keepdim=True) / (denominator + epsilon)
    projections = torch.clamp(projections, min=0, max=1)
    return p1 + projections * p1_to_p2

class BatchedFrames:
    """
    Base class responsible for computing the input features from data gathered by TorchSceneDataset.
    Implements individual and interaction feature computation, obstacle feature computation is implemented in children.
    
    Attributes:
        person_ids: List of person ids (focus persons for whom predictions are created).
        delta_time: Duration of one frame.
        pred_steps: Number of prediction steps.
        focus_persons_data: Positions, velocities and ground-truth trajectories of focus persons.
        other_persons_data: Positions, velocities of other persons and masks to mask out invalid padded entries.
        obstacles_data: Line segments forming obstacles and masks to mask out invalid padded entries.
    """
    
    eps: float = 1e-8

    def __init__(
        self,
        person_ids: np.ndarray,
        delta_time: float,
        pred_steps: int,
        focus_persons_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        other_persons_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        obstacles_data: tuple[torch.Tensor, torch.Tensor],
    ):
        self.person_ids = person_ids        # ids are only used by model when predicting
        self.steps_count = pred_steps
        self.step = 0
        self.delta_times = torch.full((len(self.person_ids),), delta_time, dtype=torch.float32)
        self.person_positions, self.person_velocities, self.person_goals = focus_persons_data
        self.other_positions, self.other_velocities, self.other_mask = other_persons_data
        self.obstacles, self.obstacle_mask = obstacles_data

    def to(self, device: torch.device, non_blocking: bool = False) -> "BatchedFrames":
        self.delta_times = self.delta_times.to(device=device, non_blocking=non_blocking)

        self.person_positions = self.person_positions.to(device=device, non_blocking=non_blocking)
        self.person_velocities = self.person_velocities.to(device=device, non_blocking=non_blocking)
        self.person_goals = self.person_goals.to(device=device, non_blocking=non_blocking)

        self.other_positions = self.other_positions.to(device=device, non_blocking=non_blocking)
        self.other_velocities = self.other_velocities.to(device=device, non_blocking=non_blocking)
        self.other_mask = self.other_mask.to(device=device, non_blocking=non_blocking)
        self.obstacles = self.obstacles.to(device=device, non_blocking=non_blocking)
        self.obstacle_mask = self.obstacle_mask.to(device=device, non_blocking=non_blocking)

        return self

    def update(self, new_person_positions: torch.Tensor, new_person_velocities: torch.Tensor) -> None:
        self.person_positions = new_person_positions.float()
        self.person_velocities = new_person_velocities.float()
        self.step = self.step + 1

        if self.step > self.steps_count:
            raise ValueError("No more steps to update.")

    @staticmethod
    def compute_individual_features(
        person_positions: torch.Tensor,     # (batch_size, 2)
        person_velocities: torch.Tensor,    # (batch_size, 2)
        person_goals: torch.Tensor,         # (batch_size, 2, 2)
        return_positions: bool = False
    ) -> torch.Tensor:
        """Computes individual features, optionally returns the positions in the feature tensor."""
        p1, p2 = person_goals[:, 0], person_goals[:, 1]
        epsilon = BatchedFrames.eps

        closest_points = compute_closest_points(p1, p2, person_positions, epsilon)
        _, directions = get_magnitude_and_direction(closest_points - person_positions, epsilon)
        vel_towards_goal = torch.sum(person_velocities * directions, dim=1, keepdim=True)

        individual_features = [person_velocities, directions, vel_towards_goal] # Shape: (batch_size, 5)
        if return_positions:
            individual_features.append(person_positions) # Shape: (batch_size, 7)
        return torch.cat(individual_features, dim=1)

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
        person_positions: torch.Tensor,     # (batch_size, 2)
        person_velocities: torch.Tensor,    # (batch_size, 2)
        other_positions: torch.Tensor,      # (batch_size, m_others, 2)
        other_velocities: torch.Tensor,     # (batch_size, m_others, 2)
        other_mask: torch.Tensor,           # (batch_size, m_others)
        line_obstacles: torch.Tensor,       # (batch_size, n_walls, 2, 2)
        obstacle_mask: torch.Tensor,        # (batch_size, n_walls)
        return_distances: bool = False,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], Optional[torch.Tensor]]:
        """Computes interaction features and an occlusion mask (pedestrians behind walls)."""
        epsilon = BatchedFrames.eps
        person_radius = 0.2
        distances, directions = get_magnitude_and_direction(other_positions - person_positions[:, None, :], epsilon)

        p1, p2 = line_obstacles[:, :, 0], line_obstacles[:, :, 1]  # (batch_size, n_walls, 2)
        # targets on the other pedestrians
        perp_directions = torch.stack([-directions[..., 1], directions[..., 0]], dim=-1)  # (batch_size, m_others, 2)
        targets = torch.stack([
            other_positions + (person_radius * perp_directions),
            other_positions - (person_radius * perp_directions)
        ], dim=-2)

        # determine visibility
        intersects = BatchedFrames.compute_intersect_mask(p1, p2, person_positions, targets)
        intersects = intersects & obstacle_mask.view(line_obstacles.shape[0], 1, 1, line_obstacles.shape[1])
        is_target_visible = ~(intersects.any(dim=-1))
        vis_mask = is_target_visible.any(dim=-1)
        other_mask = other_mask & vis_mask

        vel_diffs = other_velocities - person_velocities[:, None, :]  # (batch_size, m_others, 2)
        relative_velocities = torch.norm(vel_diffs, dim=2, keepdim=True)  # (batch_size, m_others, 1)
        alignments = torch.sum(person_velocities[:, None, :] * directions, dim=2, keepdim=True)  # (batch_size, m_others, 1)

        interaction_features = torch.cat(
            [distances, directions, relative_velocities, alignments], dim=2
        )  # Shape: (batch_size, m_others, 5)

        if return_distances:
            return (interaction_features, other_mask), interaction_features[:, :, 0]
        return (interaction_features, other_mask), None

    @staticmethod
    def get_interaction_feature_mapping():
        feature_names = ['dist', 'dir_x', 'dir_y', 'rel_vel', 'alig']
        return {name: index for index, name in enumerate(feature_names)}

    @staticmethod
    def get_interaction_feature_index(name: str):
        return BatchedFrames.get_interaction_feature_mapping()[name]

    @staticmethod
    def compute_intersect_mask(
        p1: torch.Tensor,
        p2: torch.Tensor,
        person_positions: torch.Tensor,
        ray_targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Returns a boolean mask indicating which person_positions->ray_targets line segments intersect p1->p2 line
        segments.
        """
        # shape broadcasting
        batch_size, n_walls = p1.shape[0], p1.shape[1]
        mid_dims = ray_targets.dim() - 2

        A_shape = [batch_size] + [1] * mid_dims + [1, 2]
        CD_shape = [batch_size] + [1] * mid_dims + [n_walls, 2]

        A = person_positions.view(*A_shape)  # (batch_size, 1 * (mid_dims), 1, 2)
        B = ray_targets.unsqueeze(-2)  # (batch_size, 1 * (mid_dims), 1, 2)
        C = p1.view(*CD_shape)  # (batch_size, (mid_dims), n_walls, 2)
        D = p2.view(*CD_shape)  # (batch_size, 1 * (mid_dims), n_walls, 2)

        # intersects if each line segment straddles the other line segment
        intersects = (relation(B - A, C - A) * relation(B - A, D - A) < 0) & \
                     (relation(D - C, A - C) * relation(D - C, B - C) < 0)
        return intersects

    @staticmethod
    def compute_point_in_polygon_sign(
        person_positions: torch.Tensor,     # (batch_size, 1, 2)
        p1: torch.Tensor,                   # (batch_size, n_walls, 2)
        p2: torch.Tensor,                   # (batch_size, n_walls, 2)
        obstacle_mask: torch.Tensor         # (batch_size, n_walls)
    ) -> torch.Tensor:
        """
        Determines the true global inside/outside sign by casting a ray into the positive direction of x.
        Returns -1.0 for inside, 1.0 for outside.
        """
        device = person_positions.device

        person_y = person_positions[..., 1]
        p1y, p2y = p1[..., 1], p2[..., 1]

        # half-open interval y-bounds: [p1y, p2y) or (p1y, p2y] to prevent counting two crossings at a shared endpoint
        # skips collinear line segments
        upward = (p1y <= person_y) & (p2y > person_y)
        downward = (p1y > person_y) & (p2y <= person_y)

        rel = relation(p2 - p1, person_positions - p1)

        # num of crosses of upward pointing line segments (position is to the left)
        cross_up = upward & (rel < 0) & obstacle_mask
        # num of crosses of downward pointing line segments (position is to the right)
        cross_down = downward & (rel > 0) & obstacle_mask

        total_crossings = cross_up.int().sum(dim=-1) + cross_down.int().sum(dim=-1)
        is_inside = (total_crossings % 2 == 1)
        signs = torch.where(is_inside, torch.tensor(-1.0, device=device), torch.tensor(1.0, device=device))
        return signs

    @staticmethod
    def compute_obstacle_features(
        person_positions: torch.Tensor,
        person_velocities: torch.Tensor,
        person_goals: torch.Tensor,
        line_obstacles: torch.Tensor,
        obstacle_mask: torch.Tensor,
        n_points: int,
        return_distances: bool = False
    ) -> tuple:
        """Abstract method implemented in children."""
        pass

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
        n_points: int,
        return_positions: bool = False,
        return_distances: bool = False,
    ) -> tuple:
        """Computes preprocessed tensor features.

        Args:
             n_points: The resolution of obstacle visibility (number of cones/number of points to sample on each line)
             return_positions: Whether to return positions in individual feature tensor.
             return_distances: Whether to return distances between pedestrians and signed distances between pedestrians and obstacles.

        Returns:
            (individual_features, (interaction_features, interaction_mask), obstacle_output)
            If return_distances: wrapped as (features_tuple, (int_distances, obs_distances))
        """
        individual_features = self.compute_individual_features(
            person_positions=self.person_positions,
            person_velocities=self.person_velocities,
            person_goals=self.person_goals,
            return_positions=return_positions
        )
        interaction, int_distances = self.compute_interaction_features(
            person_positions=self.person_positions,
            person_velocities=self.person_velocities,
            other_positions=self.other_positions[:,self.step,:,:],
            other_velocities=self.other_velocities[:,self.step,:,:],
            other_mask=self.other_mask[:,self.step,:],
            line_obstacles=self.obstacles,
            obstacle_mask=self.obstacle_mask,
            return_distances=return_distances
        )
        obstacle, obs_distances = self.compute_obstacle_features(
            person_positions=self.person_positions,
            person_velocities=self.person_velocities,
            person_goals=self.person_goals,
            line_obstacles=self.obstacles,
            obstacle_mask=self.obstacle_mask,
            n_points=n_points,
            return_distances=return_distances
        )
        # mark dynamic dimensions for torch.compile
        torch._dynamo.mark_dynamic(interaction[0], 1)
        torch._dynamo.mark_dynamic(interaction[1], 1)
        if isinstance(obstacle, tuple):
            torch._dynamo.mark_dynamic(obstacle[0], 1)
            torch._dynamo.mark_dynamic(obstacle[1], 1)

        features = (individual_features, interaction, obstacle)
        if return_distances:
            collision_feats = int_distances, obs_distances
            return features, collision_feats

        return features

    def get_delta_times(self) -> torch.Tensor:
        return self.delta_times

    @classmethod
    def configure(cls, epsilon: float = 1e-4):
        cls.eps = epsilon

    @classmethod
    def torch_compile(cls):
        cls.compute_individual_features = staticmethod(
            torch.compile(cls.compute_individual_features, fullgraph=True)
        )
        cls.compute_interaction_features = staticmethod(
            torch.compile(cls.compute_interaction_features, fullgraph=True)
        )
        cls.compute_obstacle_features = staticmethod(
            torch.compile(cls.compute_obstacle_features, fullgraph=True)
        )

class BatchedFramesCones(BatchedFrames):
    """Computes obstacle features using vision cones representation."""

    @staticmethod
    def compute_facing_directions(
        person_positions: torch.Tensor,     # (batch_size, 2)
        person_velocities: torch.Tensor,    # (batch_size, m_others, 2)
        person_goals: torch.Tensor,         # (batch_size, 2, 2)
    ) -> torch.Tensor:
        """
        Computes a person's facing direction, which is the velocity direction, falling back to goal direction when
        stationary.
        """
        epsilon = BatchedFrames.eps
        p1, p2 = person_goals[:, 0], person_goals[:, 1]
        closest_points = compute_closest_points(p1, p2, person_positions, epsilon)

        _, dir_goals = get_magnitude_and_direction(closest_points - person_positions, epsilon)
        norm, dir_vels = get_magnitude_and_direction(person_velocities, epsilon)
        directions = torch.where(norm > 0, dir_vels, dir_goals)
        return directions

    @staticmethod
    def get_cone_indices(
        points: torch.Tensor,               # (batch_size, n_walls, 2)
        person_positions: torch.Tensor,     # (batch_size, 1, 2)
        back_facing_angles: torch.Tensor,   # (batch_size, 1)
        cone_step: float,
        n_cones: int
    ) -> torch.Tensor:
        """Returns the cone index for each point."""
        vector = points - person_positions  # (batch_size, n_walls, 2)
        vector_angles = torch.atan2(vector[..., 1], vector[..., 0]) # (batch_size, n_walls)
        relative_angles = (vector_angles - back_facing_angles) % (2.0 * torch.pi) # (batch_size, n_walls)
        return torch.floor(relative_angles / cone_step).long() % n_cones

    @staticmethod
    def get_point_distances(
        points: torch.Tensor,           # (batch_size, n_walls, 2)
        mask: torch.Tensor,             # (batch_size, n_walls, 2)
        person_positions: torch.Tensor, # (batch_size, 1, 2)
        cone_indices: torch.Tensor,     # (batch_size, n_walls)
        n_cones: int,
    ) -> torch.Tensor:
        """Assigns points into vision cones, calculates distances. Invalid or empty entries are set to 1e9."""
        batch_size, n_walls = points.shape[0], points.shape[1]
        one_hot = torch.nn.functional.one_hot(cone_indices, num_classes=n_cones).transpose(1, 2).bool()
        valid_points = one_hot & mask.unsqueeze(1) # (batch_size, n_cones, n_walls)

        dist_norm = torch.norm(points - person_positions, dim=-1) # (batch_size, n_walls)
        distances = torch.where(
            valid_points,
            dist_norm.unsqueeze(1).expand(batch_size, n_cones, n_walls),
            1e9
        )
        return distances

    @staticmethod
    def compute_line_intersection(
        p1: torch.Tensor,               # (batch_size, n_walls, 2)
        p2: torch.Tensor,               # (batch_size, n_walls, 2)
        obstacle_mask: torch.Tensor,    # (batch_size, n_walls)
        person_positions: torch.Tensor, # (batch_size, 2)
        cone_directions: torch.Tensor,  # (batch_size, n_cones, 2)
        epsilon: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Calculates exact intersection points between p1->p2 line segment and a ray person_positions->cone_directions
        using parametrization.

        Returns:
            Parameters where the lines intersect and a boolean mask indicating whether the line segments and rays
            intersect.
        """
        batch_size, n_walls = p1.shape[0], p1.shape[1]
        mid_dims = cone_directions.dim() - 2

        person_positions_shape = [batch_size] + [1] * mid_dims + [1, 2]
        p1p2_shape = [batch_size] + [1] * mid_dims + [n_walls, 2]

        person_positions = person_positions.view(*person_positions_shape)  # (batch_size, 1 * (mid_dims), 1, 2)
        cone_directions = cone_directions.unsqueeze(-2)  # (batch_size, 1 * (mid_dims), 1, 2)
        p1 = p1.view(*p1p2_shape)  # (batch_size, 1 * (mid_dims), n_walls, 2)
        p2 = p2.view(*p1p2_shape)  # (batch_size, 1 * (mid_dims), n_walls, 2)
        p1_to_p2 = p2 - p1

        # solve for p1 + k*p1_to_p2 = person_positons + t*cone_directions
        nominator = person_positions - p1
        denominator = relation(p1_to_p2, cone_directions)

        # avoid division by zero while preserving sign
        sign = torch.where(denominator >= 0, 1.0, -1.0)
        denominator = torch.where(denominator.abs() < epsilon, epsilon * sign, denominator)

        t_param = relation(nominator, p1_to_p2) / denominator
        k_param = relation(nominator, cone_directions) / denominator

        # hit if lies on the ray and on the line segment
        hit = (t_param >= 0) & (k_param >= 0) & (k_param <= 1) & obstacle_mask.view(batch_size, 1, n_walls)
        return hit, t_param, k_param

    @staticmethod
    def compute_cone_separators(
        back_facing_directions: torch.Tensor,   # (batch_size, 2)
        n_cones: int
    ) -> torch.Tensor:
        """Constructs unit-direction vectors that define the cone separators, relative to the facing direction."""
        cone_step = (2.0 * torch.pi) / n_cones
        device = back_facing_directions.device

        # take all steps excluding 2pi angle
        angles = torch.linspace(start=0.0, end=2 * torch.pi, steps=n_cones + 1, device=device)[:n_cones]
        angles = angles + (cone_step / 2.0)  # align the facing vector with the center of a cone
        cos_angles = torch.cos(angles)
        sin_angles = torch.sin(angles)
        r_mat = torch.stack([
            torch.stack([cos_angles, -sin_angles], dim=1),
            torch.stack([sin_angles, cos_angles], dim=1)
        ], dim=1)
        cone_separators = torch.einsum('nxy,by->bnx', r_mat, back_facing_directions)

        return cone_separators

    @staticmethod
    def compute_obstacle_features(
        person_positions: torch.Tensor,     # (batch_size, 2)
        person_velocities: torch.Tensor,    # (batch_size, 2)
        person_goals: torch.Tensor,         # (batch_size, 2, 2)
        line_obstacles: torch.Tensor,       # (batch_size, n_walls, 2, 2)
        obstacle_mask: torch.Tensor,        # placeholder to match the signature of obstacle truncation version
        n_points: int,
        return_distances: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Computes vision cone representation of obstacle features."""
        epsilon = BatchedFrames.eps
        n_cones = n_points
        cone_step = (2.0 * torch.pi) / n_cones

        batch_size, n_walls = line_obstacles.shape[0], line_obstacles.shape[1]
        p1 = line_obstacles[:, :, 0]
        p2 = line_obstacles[:, :, 1]

        # calculation of back-facing directions and cone separator unit vectors
        facing_directions = BatchedFramesCones.compute_facing_directions(
            person_positions, person_velocities, person_goals
        )
        back_facing_directions = -facing_directions
        back_facing_angles = torch.atan2(back_facing_directions[..., 1], back_facing_directions[..., 0])
        cone_separators = BatchedFramesCones.compute_cone_separators(
            back_facing_directions, n_cones
        )

        # calculate intersection points between line segments and ray separators
        hit, t_param, _ = BatchedFramesCones.compute_line_intersection(
            p1, p2, obstacle_mask, person_positions, cone_separators, epsilon
        )
        person_positions_exp = person_positions.unsqueeze(1)
        cone_separators_exp = cone_separators.unsqueeze(-2)

        # calculate the points and directions of where the left cone separator hits a line segment
        dist_separator_left = torch.where(hit, t_param, torch.full_like(t_param, 1e9))
        dir_separator_left = cone_separators_exp.expand(batch_size, n_cones, n_walls, 2)

        # calculate the points and directions of where the right cone separator hits a line segment
        dist_separator_right = torch.roll(dist_separator_left, shifts=-1, dims=1)
        dir_separator_right = torch.roll(dir_separator_left, shifts=-1, dims=1)

        # calculate orthogonal projections of persons onto wall segments
        line_closest_points = compute_closest_points(p1, p2, person_positions_exp, epsilon)
        # find in which cone the orthogonal projection is located
        cone_indices = BatchedFramesCones.get_cone_indices(
            line_closest_points, person_positions_exp, back_facing_angles.view(batch_size, 1) + (cone_step / 2.0),
            cone_step, n_cones
        )
        dist_closest_points = BatchedFramesCones.get_point_distances(
            line_closest_points, obstacle_mask, person_positions_exp, cone_indices, n_cones
        )
        dir_closest = ((line_closest_points.unsqueeze(1) - person_positions_exp.unsqueeze(1)) /
                       (dist_closest_points.unsqueeze(-1) + epsilon))

        # merge all three candidate points per cone, pick the nearest
        all_dists = torch.stack([dist_separator_left, dist_separator_right, dist_closest_points], dim=2)
        all_dists_flat = all_dists.view(batch_size, n_cones, 3 * n_walls)
        all_dirs = torch.stack([dir_separator_left, dir_separator_right, dir_closest], dim=2)
        all_dirs_flat = all_dirs.view(batch_size, n_cones, 3 * n_walls, 2)

        min_dists, indices = torch.min(all_dists_flat, dim=2, keepdim=True)
        final_min_dists = torch.where(min_dists == 1e9, torch.full_like(min_dists, -1.0), min_dists)

        gather_indices = indices.unsqueeze(-1).expand(batch_size, n_cones, 1, 2)
        closest_points_dirs = torch.gather(all_dirs_flat, dim=2, index=gather_indices).squeeze(2)
        # create directions for cones for empty cones
        cone_dirs = ((dir_separator_left + dir_separator_right) /
                     torch.norm(dir_separator_left + dir_separator_right, dim=-1, keepdim=True))
        cone_dirs = cone_dirs[:, :, 0, :]
        final_dirs = torch.where(final_min_dists == -1.0, cone_dirs, closest_points_dirs)

        # find relative directions to facing direction
        cos = facing_directions[:, 0]
        sin = facing_directions[:, 1]
        r_mat = torch.stack([
            torch.stack([cos, sin], dim=1),
            torch.stack([-sin, cos], dim=1)
        ], dim=1)
        final_dirs = torch.einsum('bxy,bny->bnx', r_mat, final_dirs)

        obstacle_features = torch.cat((final_min_dists, final_dirs), dim=2).view(batch_size, n_cones * 3)

        if return_distances:
            dist_raw = torch.norm(line_closest_points - person_positions_exp, dim=-1)
            sign = BatchedFrames.compute_point_in_polygon_sign(
                person_positions_exp, p1, p2, obstacle_mask
            )
            signed_dists = dist_raw * sign.unsqueeze(-1)
            return obstacle_features, signed_dists

        return obstacle_features, None

class BatchedFramesRays(BatchedFrames):
    """Computes obstacle features using obstacle truncation."""

    @staticmethod
    def compute_corner_peeking(
        p1: torch.Tensor,               # (batch_size, n_walls, 2)
        p2: torch.Tensor,               # (batch_size, n_walls, 2)
        person_positions: torch.Tensor, # (batch_size, 1, 2)
        is_p1_visible: torch.Tensor,    # (batch_size, 1, n_walls)
        is_p2_visible: torch.Tensor,    # (batch_size, 1, n_walls)
        visibility_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Slightly extends visible corners to allow 'peeking' around a corner.

        Returns:
            Modified endpoints and validity mask.
        """
        epsilon = BatchedFrames.eps
        p1_to_p2 = p2 - p1

        # setup broadcasting to check adjacency
        p1_target = p1.unsqueeze(2)  # targets (occluded walls)
        p2_target = p2.unsqueeze(2)
        p1_occluder = p1.unsqueeze(1)  # occluders (visible walls)
        p2_occluder = p2.unsqueeze(1)

        # endpoint p2 of a visible wall meets with startpoint p1 of an occluded wall -> extension from p1
        touch_visible_p2 = (torch.abs(p1_target - p2_occluder).sum(dim=-1) < epsilon) & is_p2_visible
        create_peek_from_p1 = touch_visible_p2.any(dim=-1) & ~visibility_mask

        # endpoint p2 of an occluded wall meets with startpoint p1 of a visible wall -> extension to p2
        touch_visible_p1 = (torch.abs(p2_target - p1_occluder).sum(dim=-1) < epsilon) & is_p1_visible
        create_peek_to_p2 = touch_visible_p1.any(dim=-1) & ~visibility_mask

        # create the small fake visible segments for the peeked walls
        peek_dist = 0.15
        wall_lengths = torch.norm(p1_to_p2, dim=-1, keepdim=True)
        wall_dirs = p1_to_p2 / (wall_lengths + epsilon)
        actual_peek = torch.clamp(wall_lengths, max=peek_dist)  # prevent peeking past the wall's length

        # if a person is a certain distance from the wall, enable peeking
        peek_radius = 1.0
        closest_point = compute_closest_points(p1, p2, person_positions, epsilon)
        wall_dists = torch.norm(closest_point - person_positions, dim=-1)
        is_close = wall_dists < peek_radius

        # if p1 is part of the occluded wall, segment is [p1, p1 + peek]
        # if p2 is part of the occluded wall, segment is [p2 - peek, p2]
        p2_peek = torch.where(create_peek_from_p1.unsqueeze(-1), p1 + actual_peek * wall_dirs, p2)
        p1_peek = torch.where(create_peek_to_p2.unsqueeze(-1), p2 - actual_peek * wall_dirs, p1)

        # create a final merged mask
        is_peek = (create_peek_from_p1 | create_peek_to_p2) & is_close
        return p1_peek, p2_peek, is_peek

    @staticmethod
    def compute_obstacle_truncation(
        p1: torch.Tensor,               # (batch_size, n_walls, 2)
        p2: torch.Tensor,               # (batch_size, n_walls, 2)
        person_positions: torch.Tensor, # (batch_size, 1, 2)
        n_points: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Determines the truncated form of a wall segment that is visible, along with peeking.

        Returns:
             Endpoints of truncated form and visibility mask.
        """
        batch_size, n_walls = p1.shape[0], p1.shape[1]
        p1_to_p2 = p2 - p1

        # segment walls to n points
        t = torch.linspace(0, 1, n_points, device=p1.device).view(1, 1, n_points, 1)
        wall_points = p1.unsqueeze(2) + t * p1_to_p2.unsqueeze(2)
        # shrink the ray target 0.01% towards the pedestrian to avoid self-occlusion at endpoints
        ray_targets = wall_points - (wall_points - person_positions.unsqueeze(2)) * 1e-4

        intersects = BatchedFrames.compute_intersect_mask(p1, p2, person_positions, ray_targets)
        # a wall cannot occlude itself
        eye = torch.eye(n_walls, dtype=torch.bool, device=p1.device).view(1, n_walls, 1, n_walls)
        intersects.masked_fill_(eye, False)
        is_point_visible = ~(intersects.any(dim=-1))  # (batch_size, n_walls, n_points)

        # find the first and last index of visible points on a line segment
        vis_int = is_point_visible.int()
        first_vis_idx = torch.argmax(vis_int, dim=-1)  # (batch_size, n_walls)
        last_vis_idx = (n_points - 1) - torch.argmax(vis_int.flip(dims=[-1]), dim=-1)  # (batch_size, n_walls)

        # prevents a visible wall segment of length 0
        visibility_mask = is_point_visible.any(dim=-1) & (first_vis_idx != last_vis_idx)  # (batch_size, n_walls)

        # find visible line segments, convert points on wall to parametric positions on wall
        t_start = first_vis_idx.float() / (n_points - 1)
        t_end = last_vis_idx.float() / (n_points - 1)

        p1_vis = p1 + t_start.unsqueeze(-1) * p1_to_p2
        p2_vis = p1 + t_end.unsqueeze(-1) * p1_to_p2

        # compute inputs for corner peeking (take into account walls, whose endpoints are visible)
        is_p1_visible = ((first_vis_idx == 0) & visibility_mask).unsqueeze(1)
        is_p2_visible = ((last_vis_idx == n_points - 1) & visibility_mask).unsqueeze(1)
        p1_peek, p2_peek, is_peek = BatchedFramesRays.compute_corner_peeking(
            p1, p2, person_positions, is_p1_visible, is_p2_visible, visibility_mask
        )

        # merge the fake peek walls with the standard visibility arrays
        p1_vis = torch.where(is_peek.unsqueeze(-1), p1_peek, p1_vis)
        p2_vis = torch.where(is_peek.unsqueeze(-1), p2_peek, p2_vis)
        visibility_mask = visibility_mask | is_peek

        return p1_vis, p2_vis, visibility_mask

    @staticmethod
    def compute_obstacle_features(
        person_positions: torch.Tensor,     # (batch_size, 2)
        person_velocities: torch.Tensor,    # placeholder to match the signature of cone vision version
        person_goals: torch.Tensor,         # placeholder to match the signature of cone vision version
        line_obstacles: torch.Tensor,       # (batch_size, n_walls, 2, 2)
        obstacle_mask: torch.Tensor,        # (batch_size, n_walls)
        n_points: int,
        return_distances: bool = False,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], Optional[torch.Tensor]]:
        """Computes obstacle features using obstacle truncation."""
        epsilon = BatchedFrames.eps
        p1, p2 = line_obstacles[:, :, 0], line_obstacles[:, :, 1]  # (batch_size, n_walls, 2)
        person_positions_exp = person_positions.unsqueeze(1)

        p1_vis, p2_vis, visibility_mask = BatchedFramesRays.compute_obstacle_truncation(
            p1, p2, person_positions_exp, n_points
        )
        closest_points_vis = compute_closest_points(p1_vis, p2_vis, person_positions_exp, epsilon)
        visibility_mask = obstacle_mask & visibility_mask

        dist_closest, dir_closest = get_magnitude_and_direction(closest_points_vis - person_positions_exp, epsilon)
        dist_p1, dir_p1 = get_magnitude_and_direction(p1_vis - person_positions_exp, epsilon)
        dist_p2, dir_p2 = get_magnitude_and_direction(p2_vis - person_positions_exp, epsilon)

        obstacle_features = torch.cat(
            [dist_closest, dir_closest, dist_p1, dir_p1, dist_p2, dir_p2,], dim=-1
        )

        if return_distances:
            sign = BatchedFrames.compute_point_in_polygon_sign(
                person_positions_exp, p1, p2, obstacle_mask
            )
            signed_dists = dist_closest.squeeze(-1) * sign.unsqueeze(-1)
            return (obstacle_features, visibility_mask), signed_dists

        return (obstacle_features, visibility_mask), None
