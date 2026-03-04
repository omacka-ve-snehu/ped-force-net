import torch
import os
from entities.vector2d import Acceleration, Point2D, ForceDecomposition
from entities.scene import Scenes, Scene
from entities.frame import Frame, Frames
from models.base_model import BaseModel
from data.torch_dataset import TorchSceneDataset, SceneBatchSampler
from typing import Optional
from entities.frame import Frame
from utils.weighted_loss import WeightedCollisionLoss

class Predictor:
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
        self.device = device
        self.dtype = dtype

    def train(
        self,
        train_data: Scenes,
        val_data: Scenes,
        pred_horizon: float,
        learning_rate: float,
        epochs: int,
        rotation_augmentation: int,
        loss: str = "mse",
        metrics: dict = {},
        num_workers: int = 0,
        prefetch_factor: int = 4,
        collision_penalty: bool = False,
        weighted_coll: bool = False,
        agent_coll_thr: float = 0.2,
        obstacle_coll_thr: float = 0.07,
    ) -> dict[str, torch.Tensor]:
        if loss != "mse":
            raise ValueError(f"Loss {loss} not supported")

        train_dataset = TorchSceneDataset(train_data, pred_horizon, dtype=self.dtype, rotation_augmentation=rotation_augmentation)
        eval_dataset = TorchSceneDataset(val_data, pred_horizon, dtype=self.dtype)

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

        self.model.configure(
            optimizer=torch.optim.Adam(self.model.parameters(), lr=learning_rate),
            device=self.device,
            logdir=self.logdir_path,
            loss=WeightedCollisionLoss(agent_coll_thr, obstacle_coll_thr, weighted=weighted_coll) if collision_penalty else torch.nn.MSELoss(),
            metrics=metrics,
            collision_penalty=collision_penalty,
        )

        def save_model_func(self: BaseModel, epoch: int, logs: dict[str, torch.Tensor]) -> None:
            self.save_model(os.path.join(self.logdir, f'weights_run_epoch{epoch}'))
        
        logs = self.model.fit(
            train_loader, 
            epochs=epochs, 
            dev=eval_loader, 
            callbacks=[save_model_func]
        )

        return logs

    def predict(
        self, frame: Frame, return_decomposition: bool = False, return_visibility_masks: bool = False
    ) -> dict[int, Acceleration] | dict[int, tuple[Acceleration, Optional[ForceDecomposition]]]:
        batch = TorchSceneDataset.prepare_prediction_batch(frame)
        if batch is None:
            return {}

        batch.to(device=self.device)
        preds = self.model.predict_step(batch, as_numpy=True)

        predictions = {}
        for pid, pred in preds.items():
            item = Acceleration(float(pred["total"][0]), float(pred["total"][1]))

            if return_decomposition and all(pred[x] is not None for x in ["desired", "repulsive_agents", "repulsive_obs"]):
                decomposition = ForceDecomposition(
                    desired=Acceleration(*map(float, pred["desired"])),
                    repulsive_agents=Acceleration(*map(float, pred["repulsive_agents"])),
                    repulsive_obs=Acceleration(*map(float, pred["repulsive_obs"]))
                )
                item = [item, decomposition]

            if return_visibility_masks:
                obs_mask = pred["obstacle_mask"]
                if isinstance(item, list):
                    item.append(obs_mask)
                else:
                    item = [item, obs_mask]
            predictions[pid] = item

        return predictions