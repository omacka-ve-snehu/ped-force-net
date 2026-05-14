import torch
import os
from entities.vector2d import Acceleration, ForceDecomposition
from entities.scene import Scenes
from models.base_model import BaseModel
from data.torch_dataset import TorchSceneDataset, SceneBatchSampler
from typing import Optional
from entities.frame import Frame
from utils.collision_loss import CollisionLoss, MSELoss

class Predictor:
    """
    Wrapper class for training and simulating. Communicates with TrainableModule and BaseModel directly.
    """
    def __init__(
        self, 
        model: BaseModel,
        device: str | torch.device,
        batch_size: int = 64, 
        logdir_path: Optional[str] = None,
        dtype: torch.dtype = torch.float32
    ):
        super().__init__()
        self.model = model
        self.model.eval()
        self.batch_size = batch_size
        self.logdir_path = logdir_path
        self.device = torch.device(device) if isinstance(device, str) else device
        self.dtype = dtype

    def train(
        self,
        train_data: Scenes,
        val_data: Scenes,
        pred_horizon: float,
        learning_rate: float,
        epochs: int,
        augmentation: int,
        loss: str = "mse",
        metrics: dict = {},
        num_workers: int = 0,
        prefetch_factor: int = 4,
        coll_weight: float = 1.0,
        collision_penalty: bool = False,
        agent_coll_thr: float = 0.2,
        obstacle_coll_thr: float = 0.07,
        print_progress: bool = True,
    ) -> dict[str, torch.Tensor]:
        """
        For training, initializes data loaders, samplers, the optimizer, and the TrainableModule itself.
        Returns:
             The training logs.
        """
        if loss != "mse":
            raise ValueError(f"Loss {loss} not supported")

        train_dataset = TorchSceneDataset(
            train_data,
            pred_horizon,
            augmentation=augmentation,
            print_progress=print_progress
        )
        eval_dataset = TorchSceneDataset(
            val_data,
            pred_horizon,
            print_progress=print_progress
        )

        train_sampler = SceneBatchSampler(
            data_source=train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )
        eval_sampler = SceneBatchSampler(
            data_source=eval_dataset,
            batch_size=self.batch_size
        )

        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            num_workers=num_workers,
            prefetch_factor=None if num_workers == 0 else prefetch_factor,
            pin_memory=True,
            collate_fn=train_dataset.prepare_batch,
            batch_sampler=train_sampler
        )
        eval_loader = torch.utils.data.DataLoader(
            eval_dataset,
            num_workers=num_workers,
            prefetch_factor=None if num_workers == 0 else prefetch_factor,
            pin_memory=True,
            collate_fn=eval_dataset.prepare_batch,
            batch_sampler=eval_sampler
        )

        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, eps=1e-4)
        self.model.configure(
            optimizer=optimizer,
            device=self.device,
            logdir=self.logdir_path,
            loss=CollisionLoss(agent_coll_thr, obstacle_coll_thr, coll_weight) if collision_penalty else MSELoss(),
            metrics=metrics,
            collision_penalty=collision_penalty
        )

        def save_model_func(self: BaseModel, epoch: int, logs: dict[str, torch.Tensor]) -> None:
            self.save_model(os.path.join(self.logdir, f'weights_run_epoch{epoch}'))
        
        logs = self.model.fit(
            train_loader, 
            epochs=epochs, 
            dev=eval_loader, 
            callbacks=[save_model_func],
            verbose=1 if print_progress else 2
        )

        return logs

    def predict( self, frame: Frame, return_decomposition: bool = False, return_sim_info: bool = False) -> dict[int, dict]:
        """
        Predicts for all pedestrians on one frame. Used by methods that simulate a scene.

        Returns:
            Dictionary of person ids and Person objects, enriched with predictions.
        """
        data = TorchSceneDataset.prepare_prediction_batch(frame)
        if data is None:
            return {}

        # Tensors in preds are stacked by batch_size, i.e. number of persons, to access person's acceleration tensors,
        # feature tensors, etc., each tensor in preds has to be indexed.
        preds = self.model.predict_step(data, as_numpy=True, return_sim_info=return_sim_info)

        predictions = {}
        for idx, pid in enumerate(preds["pids"]):
            prediction = dict()
            prediction["acceleration"] = Acceleration(float(preds["total"][idx][0]), float(preds["total"][idx][1]))

            if return_decomposition and all(preds["comps"][i][idx] is not None for i in range(3)):
                prediction["forces"] = ForceDecomposition(
                    desired=Acceleration(*map(float, preds["comps"][0][idx])),
                    repulsive_agents=Acceleration(*map(float, preds["comps"][1][idx])),
                    repulsive_obs=Acceleration(*map(float, preds["comps"][2][idx]))
                )

            if return_sim_info:
                prediction["interaction_mask"] = {
                    other_pid: bool(mask_val)
                    for other_pid, mask_val in zip(preds["pids"], preds["interaction_mask"][idx])
                }
                if not self.model.static_obs_fts:
                    obs_mask = preds["obs_feats"][1][idx]
                    obs_feats = preds["obs_feats"][0][idx][obs_mask]
                    prediction["ray_points"] = obs_feats[:, 3:].flatten()
                else:
                    prediction["ray_points"] = preds["obs_feats"][idx]

            predictions[pid] = prediction

        return predictions
