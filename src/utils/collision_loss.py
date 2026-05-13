import torch
from torch.nn.modules.loss import _Loss
from torch.nn import functional as F
from entities.batched_frames import BatchedFrames

class MSELoss(_Loss):
    """Custom MSE Loss function allowing to pass BatchedFrames instances as an argument."""
    def forward(self, y_pred: torch.Tensor, y: torch.Tensor, xs: BatchedFrames) -> torch.Tensor:
        return F.mse_loss(y_pred, y, reduction=self.reduction)

class CollisionLoss(torch.nn.Module):
    """Custom loss class that combines MSE loss and collision loss.

    Attributes:
        agent_coll_thr: The agent collision threshold (default 0.2).
        obstacle_coll_thr: The obstacle collision threshold (default 0.07).
        weight: The value with which the collision loss is weighted against the MSE loss.
    """
    def __init__(
        self,
        agent_coll_thr: float = 0.2,
        obstacle_coll_thr: float = 0.07,
        weight: float = 1.0
    ):
        super().__init__()
        self.mse = torch.nn.MSELoss()
        self.agent_coll_thr = agent_coll_thr
        self.obstacle_coll_thr = obstacle_coll_thr
        self.coll_weight = weight

        self.register_buffer('coll_loss', torch.tensor(0.0))
        self.register_buffer('interaction_loss', torch.tensor(0.0))
        self.register_buffer('obstacle_loss', torch.tensor(0.0))
        self.register_buffer('mse_loss', torch.tensor(0.0))

    def forward(self, y_pred: tuple, y_true: torch.Tensor, xs: BatchedFrames) -> torch.Tensor:
        """Overloaded forward function computing the loss given prediction and ground truth data, along with distance
        data of agents and obstacles.

        Args:
            y_pred: A tuple containing the predicted positions, agent-agent distances, and agent-obstacle distances.
            y_true: A tensor containing the ground truth positions.
            xs: A BatchedFrames instance (used for recovering the agent and obstacle masks).
        """
        if isinstance(y_pred, tuple):
            y_pred, agent_dists, signed_obstacle_dists = y_pred
        else:
            raise ValueError("Passed input y_pred does not contain distances.")
        normalization_denominator = y_pred.shape[0] * y_pred.shape[1]  # batch_size * pred_steps

        agent_mask = xs.other_mask[:, 1:] # slice to remove initial step
        interaction_penalty = torch.clamp(self.agent_coll_thr - agent_dists, min=0) ** 2 * agent_mask

        obstacle_mask = xs.obstacle_mask.unsqueeze(1)
        abs_obstacle_dists = torch.abs(signed_obstacle_dists)
        abs_obstacle_dists = abs_obstacle_dists.masked_fill(~obstacle_mask, 1e9)
        _, min_indices = torch.min(abs_obstacle_dists, dim=-1, keepdim=True)
        closest_signed_dists = torch.gather(signed_obstacle_dists, dim=-1, index=min_indices).squeeze(-1)
        obstacle_penalty = torch.clamp(torch.exp(self.obstacle_coll_thr - closest_signed_dists) - 1.0, min=0)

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
