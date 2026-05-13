import torch
import utils.config as config
from models.base_model import BaseModel

class FusionNet(BaseModel):
    def __init__(self, **kwargs):
        super(FusionNet, self).__init__(**kwargs)

        self.fcs_individual = self._build_mlp(
            input_dim=self.individual_fts_dim,
            hidden_dims=self.hidden_dims[1],
            output_dim=self.output_dim,
            dropout=self.dropout,
            batch_norm=self.batch_norm
        )
        self.fcs_interaction = self._build_mlp(
            input_dim=self.hidden_dims[0][-1],
            hidden_dims=self.hidden_dims[1],
            output_dim=self.output_dim,
            dropout=self.dropout,
            batch_norm=self.batch_norm
        )
        self.fcs_obstacle = self._build_mlp(
            input_dim=self.obstacle_fts_dim if self.static_obs_fts else self.hidden_dims[0][-1],
            hidden_dims=self.hidden_dims[1],
            output_dim=self.output_dim,
            dropout=self.dropout,
            batch_norm=self.batch_norm
        )

        if config.TORCH_COMPILE:
            self.forward_single = torch.compile(self.forward_single, fullgraph=True)
            self.batched_frames_cls.torch_compile()

    def forward_single(
        self, 
        x_individual: torch.Tensor, 
        interaction_features: tuple[torch.Tensor, torch.Tensor],
        obstacle_features: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        # x_individual.shape: [batch_size, individual_fts_dim] 
        # x_interaction.shape: [batch_size, l, interaction_fts_dim]
        # x_obstacle.shape: [batch_size, k, obstacle_fts_dim]

        x_interaction = self._process_interaction(interaction_features)
        x_obstacle = self._process_obstacle(obstacle_features)

        individual_out = self.fcs_individual(x_individual)
        interaction_out = self.fcs_interaction(x_interaction)
        obstacle_out = self.fcs_obstacle(x_obstacle)

        return individual_out + interaction_out + obstacle_out, (individual_out, interaction_out, obstacle_out)
