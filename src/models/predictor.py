import torch
import os
from entities.vector2d import Acceleration, Point2D, ForceDecomposition
from entities.scene import Scenes, Scene
from entities.frame import Frame, Frames
from models.base_model import BaseModel
from data.torch_dataset import TorchSceneDataset
from typing import Optional
from entities.frame import Frame

import cProfile
import pstats

class Predictor:
    def __init__(
        self, 
        model: BaseModel,
        device: str | torch.device,
        batch_size: int = 64, 
        logdir_path: Optional[str] = None,
        dtype: torch.dtype = torch.float32,
        num_workers: int = None
    ):
        super().__init__()
        self.model = model
        self.model.eval()
        self.batch_size = batch_size
        self.logdir_path = logdir_path
        self.device = device
        self.dtype = dtype
        if num_workers is None and torch.get_num_threads() > 2:
            self.num_workers = 2    # ideal number of workers (may vary across devices)
        elif num_workers is None:
            self.num_workers = 0
        else:
            self.num_workers = num_workers

    def train(
        self,
        train_data: Scenes,
        val_data: Scenes,
        pred_steps: int,
        learning_rate: float,
        epochs: int,
        loss: str = "mse",
        metrics: dict = {}
    ) -> dict[str, torch.Tensor]:
        if loss != "mse":
            raise ValueError(f"Loss {loss} not supported")

        train_dataset = TorchSceneDataset(train_data, pred_steps, dtype=self.dtype) 
        eval_dataset = TorchSceneDataset(val_data, pred_steps, dtype=self.dtype) 
            
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=self.batch_size, num_workers=self.num_workers, prefetch_factor=10, pin_memory=True, shuffle=True, collate_fn=train_dataset.prepare_batch)
        eval_loader = torch.utils.data.DataLoader(eval_dataset, batch_size=self.batch_size, num_workers=self.num_workers, prefetch_factor=10, pin_memory=True, collate_fn=eval_dataset.prepare_batch)
        
        #in case of problems with multiprocessing and pin_memory errors, use the following:
        #train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, collate_fn=train_dataset.prepare_batch)
        #eval_loader = torch.utils.data.DataLoader(eval_dataset, batch_size=self.batch_size, collate_fn=eval_dataset.prepare_batch)

        self.model.configure(
            optimizer=torch.optim.Adam(self.model.parameters(), lr=learning_rate),
            device=self.device,
            logdir=self.logdir_path,
            loss=torch.nn.MSELoss(),
            metrics=metrics
        )

        def save_model_func(self: BaseModel, epoch: int, logs: dict[str, torch.Tensor]) -> None:
            self.save_model(os.path.join(self.logdir, f'weights_run_epoch{epoch}'))
        
        with cProfile.Profile() as pr:
            logs = self.model.fit(
                train_loader, 
                epochs=epochs, 
                dev=eval_loader, 
                callbacks=[save_model_func]
            )

        stats = pstats.Stats(pr)
        stats.sort_stats(pstats.SortKey.TIME)
        print("Training")
        stats.print_stats()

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
        dataset = TorchSceneDataset(Scenes({"mock": mock_scene}), pred_steps=0, dtype=self.dtype, print_progress = False)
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
