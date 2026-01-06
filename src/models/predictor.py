import torch
import os
from entities.vector2d import Acceleration, Point2D, ForceDecomposition
from entities.scene import Scenes, Scene
from entities.frame import Frame, Frames
from models.base_model import BaseModel
from data.torch_dataset import TorchSceneDataset, SceneBatchSampler
from typing import Optional
from entities.frame import Frame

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
        prefetch_factor: int = 4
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
            loss=torch.nn.MSELoss(),
            metrics=metrics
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
        self, frame: Frame, return_decomposition: bool = False
    ) -> dict[int, Acceleration] | dict[int, tuple[Acceleration, Optional[ForceDecomposition]]]:
        mock_scene = Scene(
            id="mock",
            frames=Frames({frame.number: frame}),
            bounding_box=(Point2D.zero(), Point2D.zero()),
            fps=float("nan"),
        )
        dataset = TorchSceneDataset(Scenes({"mock": mock_scene}), pred_horizon=0.0, dtype=self.dtype, print_progress = False)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, collate_fn=dataset.prepare_batch)
        preds = self.model.predict(loader, as_numpy=True, device=self.device)

        if not return_decomposition:
            # return {pid: Acceleration(*f["total"]) for pid, f in preds.items()}
            return {
                pid: Acceleration(float(f["total"][0]), float(f["total"][1]))
                for pid, f in preds.items()
            }

        return {
            pid: (
                Acceleration(float(f["total"][0]), float(f["total"][1])),
                None if any(v is None for k, v in f.items() if k != "total") else ForceDecomposition(
                    desired=Acceleration(*map(float, f["desired"])),
                    repulsive_agents=Acceleration(*map(float, f["repulsive_agents"])),
                    repulsive_obs=Acceleration(*map(float, f["repulsive_obs"])),
                )
            )
            for pid, f in preds.items()
        }
