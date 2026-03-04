import torch
from torch.nn.modules.loss import _Loss
from torch.nn import functional as F
from entities.batched_frames import BatchedFrames

class MSELoss(_Loss):
    """Custom MSE Loss function allowing to pass BatchedFrames instances as an argument."""
    def forward(self, y_pred: torch.Tensor, y: torch.Tensor, xs: BatchedFrames) -> torch.Tensor:
        return F.mse_loss(y_pred, y, reduction=self.reduction)

class CollisionLoss(torch.nn.Module):
    def __init__(
        self,
        agent_coll_thr: float = 0.2,
        obstacle_coll_thr: float = 0.07,
        initial_weight: float = 1.0
    ):
        super().__init__()
        self.mse = torch.nn.MSELoss()
        self.agent_coll_thr = agent_coll_thr
        self.obstacle_coll_thr = obstacle_coll_thr

        self.register_buffer('coll_weight', torch.tensor(initial_weight))
        self.register_buffer('coll_loss', torch.tensor(0.0))
        self.register_buffer('interaction_loss', torch.tensor(0.0))
        self.register_buffer('obstacle_loss', torch.tensor(0.0))
        self.register_buffer('mse_loss', torch.tensor(0.0))

    def forward(self, y_pred: tuple, y_true: torch.Tensor, xs: BatchedFrames) -> torch.Tensor:
        if isinstance(y_pred, tuple):
            y_pred, agent_dists, signed_obstacle_dists, obstacle_mask = y_pred
        else:
            raise ValueError("Passed input y_pred does not contain distances.")
        normalization_denominator = y_pred.shape[0] * y_pred.shape[1]  # batch_size * pred_steps

        agent_mask = xs.other_mask[:, 1:]
        interaction_penalty = (torch.clamp(self.agent_coll_thr - agent_dists, min=0) ** 2) * agent_mask

        abs_obstacle_dists = torch.abs(signed_obstacle_dists)
        abs_obstacle_dists = abs_obstacle_dists.masked_fill(~obstacle_mask, 1e9)
        _, min_indices = torch.min(abs_obstacle_dists, dim=-1, keepdim=True)
        closest_signed_dists = torch.gather(signed_obstacle_dists, dim=-1, index=min_indices).squeeze(-1)
        obstacle_penalty = (torch.clamp(self.obstacle_coll_thr + closest_signed_dists, min=0) ** 2)

        interaction_loss = interaction_penalty.sum() / normalization_denominator
        obstacle_loss = obstacle_penalty.sum() / normalization_denominator
        coll_loss = (interaction_loss + obstacle_loss) * self.coll_weight
        mse_loss = self.mse(y_pred, y_true)

        with torch.no_grad():
            self.mse_loss.copy_(mse_loss)
            self.coll_loss.copy_(coll_loss)
            self.interaction_loss.copy_(interaction_loss)
            self.obstacle_loss.copy_(obstacle_loss)

        return mse_loss + coll_loss

    def get_last_logs(self) -> dict:
        """Returns a dictionary of the last computed loss components."""
        logs = {
            "MSE": self.mse_loss.item(),
            "Collision": self.coll_loss.item(),
            "Interaction": self.interaction_loss.item(),
            "Obstacle": self.obstacle_loss.item(),
        }
        return logs