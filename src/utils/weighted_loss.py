import torch

class WeightedCollisionLoss(torch.nn.Module):
    def __init__(self, agent_coll_thr=0.2, obstacle_coll_thr=0.07, initial_weight=1000.0, weighted=False):
        super().__init__()
        self.mse = torch.nn.MSELoss()
        self.agent_coll_thr = agent_coll_thr
        self.obstacle_coll_thr = obstacle_coll_thr

        self.register_buffer('coll_weight', torch.tensor(initial_weight))
        self.register_buffer('coll_loss', torch.tensor(0.0))
        self.register_buffer('mse_loss', torch.tensor(0.0))
        self.weighted = weighted
        if self.weighted:
            self.register_buffer('ema_coll_loss', torch.tensor(0.0))
            self.alpha = 0.1

    def forward(self, y_pred, y_true, agent_dists, obstacle_dists, agent_mask, obstacle_mask):
        interaction_penalty = (torch.clamp(self.agent_coll_thr - agent_dists, min=0) ** 2) * agent_mask
        obstacle_penalty = (torch.clamp(self.obstacle_coll_thr - obstacle_dists, min=0) ** 2) * obstacle_mask

        coll_loss = interaction_penalty.mean() + obstacle_penalty.mean()
        mse_loss = self.mse(y_pred, y_true)

        with torch.no_grad():
            self.mse_loss.copy_(mse_loss)
            self.coll_loss.copy_(self.coll_weight * coll_loss)
            if self.training and self.weighted:
                if self.ema_coll_loss == 0.0:
                    self.ema_coll_loss.copy_(coll_loss)
                else:
                    self.ema_coll_loss.copy_(self.alpha * coll_loss + (1 - self.alpha) * self.ema_coll_loss)

                if coll_loss > self.ema_coll_loss:
                    self.coll_weight.copy_(torch.clamp(self.coll_weight * 1.01, max=10000.0))
                else:
                    self.coll_weight.copy_(torch.clamp(self.coll_weight * 0.99, min=1.0))

        return mse_loss + (self.coll_weight * coll_loss)