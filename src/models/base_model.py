import torch
import torch.nn as nn
from entities.vector2d import kinematic_equation
from entities.batched_frames import BatchedFrames, BatchedFramesRays, BatchedFramesCones
from models.trainable_module import TrainableModule
from abc import ABC, abstractmethod

class BaseModel(TrainableModule, ABC):
    """Base class for DirectForceNet and FusionForceNet. Implements shared functionalities, such as the unrolling step
    during training, saving and loading, etc. It is a child class of TrainableModule.

    Attributes:
         individual_fts_dim: Number of features in the individual feature vector.
         interaction_fts_dim: Number of features in the interaction feature vector.
         obstacle_fts_dim: Number of features in the obstacle feature vector.
         hidden_dims: A tuple of lists containing the hidden layer sizes of the feature MLP and the force MLP, respectively.
         output_dim: Number of output dimensions.
         dropout: Dropout probability.
         static_obs_fts: If true, vision cones are used, otherwise obstacle truncation is used.
         obs_resolution: Sampling size during obstacle feature calculation.
    """
    def __init__(
        self,
        individual_fts_dim: int,
        interaction_fts_dim: int,
        obstacle_fts_dim: int,
        hidden_dims: tuple[list[int], list[int]],
        dropout: float,
        batch_norm: bool,
        feature_dropout: float,
        layer_norm: bool,
        static_obs_fts: bool,
        obs_resolution: int
    ):
        super(BaseModel, self).__init__()
        self.individual_fts_dim = individual_fts_dim
        self.interaction_fts_dim = interaction_fts_dim
        self.obstacle_fts_dim = obstacle_fts_dim
        hidden_dims = ([hidden_dims[0]], hidden_dims[1:]) if isinstance(hidden_dims, list) else hidden_dims
        self.hidden_dims = hidden_dims
        self.output_dim = 2
        self.dropout = dropout
        self.batch_norm = batch_norm
        self.feature_dropout = feature_dropout
        self.layer_norm = layer_norm
        self.static_obs_fts = static_obs_fts
        self.obs_resolution = obs_resolution

        self._fcs_interaction = self._build_mlp(
            input_dim=interaction_fts_dim,
            hidden_dims=hidden_dims[0][:-1],
            output_dim=hidden_dims[0][-1],
            dropout=feature_dropout,
            layer_norm=layer_norm
        )
        self._process_interaction = lambda x: self._process_feature(x[0], self._fcs_interaction, x[1])

        if not self.static_obs_fts:
            self._fcs_obstacle = self._build_mlp(
                input_dim=obstacle_fts_dim,
                hidden_dims=hidden_dims[0][:-1],
                output_dim=hidden_dims[0][-1],
                dropout=feature_dropout,
                layer_norm=layer_norm
            )
            self._process_obstacle = lambda x: self._process_feature(x[0], self._fcs_obstacle, x[1])
        else:
            self._process_obstacle = lambda x: x

        if self.static_obs_fts:
            self.batched_frames_cls = BatchedFramesCones
        else:
            self.batched_frames_cls = BatchedFramesRays

    @abstractmethod
    def forward_single(
        self, 
        x_individual: torch.Tensor, 
        interaction_features: tuple[torch.Tensor, torch.Tensor],
        obstacle_features: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        pass

    def forward(self, batched_frames: BatchedFrames) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through the model. Mainly intended for training purposes

        Args:
            batched_frames: BatchedFrames object
        Returns:
            The predicted positions over the number of steps determined by the prediction horizon. If collision penalty
            is active, returns the agent distances and obstacle signed distances.
        """
        pred_next_pos_all_steps = []
        agent_dists_all_steps = []
        obstacle_dists_all_steps = []

        # when collision penalty is active, loop for another step to recover the last distances
        for step in range(batched_frames.steps_count + self.collision_penalty):
            with torch.autocast(device_type=self.device.type, enabled=False):
                if self.collision_penalty and step > 0:
                    features, collision_feats = batched_frames.compute_all_features(
                        n_points=self.obs_resolution,
                        return_distances=True
                    )
                    agent_dists, obstacle_dists = collision_feats
                    agent_dists_all_steps.append(agent_dists)
                    obstacle_dists_all_steps.append(obstacle_dists)
                    if step == batched_frames.steps_count: break
                else:
                    features = batched_frames.compute_all_features(n_points=self.obs_resolution)

            pred_accs = self.forward_single(*features)
            pred_accs = pred_accs[0] if isinstance(pred_accs, tuple) else pred_accs  # Handle models that return (total, components)
            new_pos, new_vel = self.apply_predictions(
                cur_positions=batched_frames.person_positions,
                cur_velocities=batched_frames.person_velocities,
                delta_times=batched_frames.get_delta_times(),
                pred_accs=pred_accs
            )
            pred_next_pos_all_steps.append(new_pos)
            batched_frames.update(new_pos, new_vel)

        if self.collision_penalty:
            return (
                torch.stack(pred_next_pos_all_steps, dim=1),
                torch.stack(agent_dists_all_steps, dim=1),
                torch.stack(obstacle_dists_all_steps, dim=1)
            )
        return torch.stack(pred_next_pos_all_steps, dim=1)

    def apply_predictions(self, cur_positions, cur_velocities, delta_times, pred_accs) -> tuple[torch.Tensor, torch.Tensor]:
        next_pos_predicted, next_vel_predicted = kinematic_equation(
            cur_positions=cur_positions,
            cur_velocities=cur_velocities,
            delta_times=delta_times.unsqueeze(-1),
            cur_accelerations=pred_accs
        )
        return next_pos_predicted, next_vel_predicted

    def predict_step(self, xs, as_numpy=True, return_sim_info=False):
        """Forward pass through the model intended for simulation.

        Args:
            xs: BatchedFrames object.
            as_numpy: Whether to convert tensors to numpy arrays.
            return_sim_info: Whether to return simulation info along the predictions (interaction mask and ray points).
        Returns:
            A dictionary keyed by person ids of predicted accelerations, their decompositions, and optionally, the
            simulation info.
        """
        with torch.no_grad():
            batched_frames = self.batched_frames_cls(*xs).to(device=self.device)
            feats = batched_frames.compute_all_features(n_points=self.obs_resolution)

            out = self.forward_single(*feats)
            total, comps = (out if isinstance(out, tuple) else (out, None))

            preds = {
                "pids": batched_frames.person_ids,
                "total": total,
                "comps": comps,
            }
            if return_sim_info:
                preds.update({
                    "interaction_mask": feats[1][1],
                    "obs_feats": feats[2]
                })

            if as_numpy:
                preds_numpy = {}
                for k, v in preds.items():
                    if isinstance(v, torch.Tensor):
                        v = v.numpy(force=True)
                    elif isinstance(v, tuple):
                        v = tuple(inner.numpy(force=True) if isinstance(inner, torch.Tensor) else inner for inner in v)
                    preds_numpy[k] = v
                return preds_numpy

            return preds

    def predict(self, dataloader, as_numpy=True, device = None):
        """Compute predictions for the given dataset. An overriden method."""
        self.eval()
        predictions = []
        for batch in dataloader:
            xs_tuple = batch[0] if isinstance(batch, tuple) else batch
            xs = self.batched_frames_cls(*xs_tuple)
            if device is not None:
                xs = xs.to(device, non_blocking=True)
            predictions.extend(self.predict_step(xs, as_numpy=as_numpy))
        return predictions

    def _process_feature(self, x: torch.Tensor, mlp: nn.Sequential, mask: torch.Tensor) -> torch.Tensor:
        """Pass interaction and environment features through trained neural network, return their transformation"""
        if x.numel() > 0:
            x = mlp(x)
            x = x * mask.unsqueeze(-1)
            return torch.sum(x, dim=1)
        else:
            return torch.zeros(x.shape[0], mlp.out_features, device=x.device)

    @staticmethod
    def _build_mlp(
        input_dim: int,
        hidden_dims: list[int],
        output_dim: int,
        dropout: float,
        batch_norm: bool = False,
        layer_norm: bool = False
    ) -> nn.Sequential:
        layers = []
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(input_dim if i == 0 else hidden_dims[i - 1], hidden_dim))
            if batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            elif layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            if dropout != 0.0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dims[-1] if len(hidden_dims) > 0 else input_dim, output_dim))

        mlp = nn.Sequential(*layers)
        setattr(mlp, 'out_features', output_dim)
        return mlp

    @classmethod
    def from_weight_file(cls, path: str, device: str | torch.device = "cpu") -> "BaseModel":
        """Shared loading method, loads from checkpoint and constructs the child class, that is inferred.

        Args:
            path: Path to checkpoint file.
            device: Device to use.
        Returns:
            Either DirectForceName or FusionForceNet instance with loaded weights.
        """
        checkpoint = torch.load(path, map_location=device, weights_only=True)

        if cls.__name__ == 'BaseModel':
            model_class_name = checkpoint.get('model_class_name')
            if not model_class_name:
                raise ValueError(f"Cannot infer model class from {path}, the file does not contain a model_class_name")

            subclasses = {c.__name__: c for c in cls.__subclasses__()}
            target_cls = subclasses[model_class_name]
        else:
            target_cls = cls

        model = target_cls(
            individual_fts_dim=checkpoint['individual_fts_dim'],
            interaction_fts_dim = checkpoint['interaction_fts_dim'],
            obstacle_fts_dim = checkpoint['obstacle_fts_dim'],
            hidden_dims = checkpoint['hidden_dims'],
            dropout = checkpoint['dropout'],
            batch_norm = checkpoint.get('batch_norm', False),
            feature_dropout = checkpoint.get('feature_dropout', 0.0),
            layer_norm = checkpoint.get('layer_norm', False),
            static_obs_fts = checkpoint.get('static_obs_fts', False),
            obs_resolution = checkpoint.get('obs_resolution', 30),
        )

        clean_state_dict = {
            k: v for k, v in checkpoint['model_state_dict'].items()
            if not k.startswith(('loss.', 'loss_metric.', 'metrics.'))
        }   # do not load collision loss weights

        model.load_state_dict(clean_state_dict)
        model.to(device)
        model.device = device

        return model

    def save_model(self, path: str) -> None:
        """Save model weights to checkpoint file."""
        clean_state_dict = {
            k: v for k, v in self.state_dict().items()
            if not k.startswith(('loss.', 'loss_metric.', 'metrics.'))
        }   # do not store collision loss weights

        torch.save({
            'model_class_name': self.__class__.__name__,
            'model_state_dict': clean_state_dict,
            'individual_fts_dim': self.individual_fts_dim,
            'interaction_fts_dim': self.interaction_fts_dim,
            'obstacle_fts_dim': self.obstacle_fts_dim,
            'hidden_dims': self.hidden_dims,
            'dropout': self.dropout,
            'batch_norm': self.batch_norm,
            'feature_dropout': self.feature_dropout,
            'layer_norm': self.layer_norm,
            'static_obs_fts': self.static_obs_fts,
            'obs_resolution': self.obs_resolution,
        }, path + '.pth')
