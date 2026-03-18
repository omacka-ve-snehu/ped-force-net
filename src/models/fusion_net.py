import torch
import torch.nn as nn

import utils.config as config
from models.base_model import BaseModel

class FusionNet(BaseModel):
    def __init__(
        self, 
        individual_fts_dim: int, 
        interaction_fts_dim: int, 
        obstacle_fts_dim: int,
        hidden_dims: tuple[list[int], list[int]],
        dropout: float,
        batch_norm: bool,
        feature_dropout: float,
        layer_norm: bool
    ):
        super(FusionNet, self).__init__()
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

        self.fc_interaction = self._build_mlp(interaction_fts_dim, hidden_dims[0], feature_dropout, layer_norm = layer_norm)
        self.fc_obstacle = self._build_mlp(obstacle_fts_dim, hidden_dims[0], feature_dropout, layer_norm = layer_norm)

        self.fcs_individual = self._build_mlp(individual_fts_dim, hidden_dims[1], dropout, batch_norm = batch_norm)
        self.fcs_interaction = self._build_mlp(hidden_dims[0][-1], hidden_dims[1], dropout, batch_norm = batch_norm)
        self.fcs_obstacle = self._build_mlp(hidden_dims[0][-1], hidden_dims[1], dropout, batch_norm = batch_norm)

        self.fc_out_individual = nn.Linear(hidden_dims[1][-1], self.output_dim)
        self.fc_out_interaction = nn.Linear(hidden_dims[1][-1], self.output_dim)
        self.fc_out_obstacle = nn.Linear(hidden_dims[1][-1], self.output_dim)

        if config.TORCH_COMPILE:
            self.forward_single = torch.compile(self.forward_single, fullgraph=True)

    def forward_single(
        self, 
        x_individual: torch.Tensor, 
        interaction_features: tuple[torch.Tensor, torch.Tensor],
        obstacle_features: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        # x_individual.shape: [batch_size, individual_fts_dim] 
        # x_interaction.shape: [batch_size, l, interaction_fts_dim]
        # x_obstacle.shape: [batch_size, k, obstacle_fts_dim]
        x_interaction, interaction_mask = interaction_features
        x_obstacle, obstacle_mask = obstacle_features
        x_interaction = self._process_feature(x_interaction, self.fc_interaction, interaction_mask)
        x_obstacle = self._process_feature(x_obstacle, self.fc_obstacle, obstacle_mask)

        individual_out = self.fc_out_individual(self.fcs_individual(x_individual))
        interaction_out = self.fc_out_interaction(self.fcs_interaction(x_interaction))
        obstacle_out = self.fc_out_obstacle(self.fcs_obstacle(x_obstacle))

        return individual_out + interaction_out + obstacle_out, (individual_out, interaction_out, obstacle_out)

    def save_model(self, path: str) -> None:
        torch.save({
            'model_state_dict': self.state_dict(),
            'individual_fts_dim': self.individual_fts_dim,
            'interaction_fts_dim': self.interaction_fts_dim,
            'obstacle_fts_dim': self.obstacle_fts_dim,
            'hidden_dims': self.hidden_dims,
            'dropout': self.dropout,
            'batch_norm': self.batch_norm,
            'feature_dropout': self.feature_dropout,
            'layer_norm': self.layer_norm,
        }, path + '.pth')

    @staticmethod
    def from_weight_file(path: str, device: str | torch.device = "cpu") -> "FusionNet":
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        individual_fts_dim = checkpoint['individual_fts_dim']
        interaction_fts_dim = checkpoint['interaction_fts_dim']
        obstacle_fts_dim = checkpoint['obstacle_fts_dim']
        hidden_dims = checkpoint['hidden_dims']
        dropout = checkpoint['dropout']
        batch_norm = checkpoint.get('batch_norm', False)
        feature_dropout = checkpoint.get('feature_dropout', 0.0)
        layer_norm = checkpoint.get('layer_norm', False)

        model = FusionNet(
            individual_fts_dim=individual_fts_dim,
            interaction_fts_dim=interaction_fts_dim,
            obstacle_fts_dim=obstacle_fts_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            batch_norm=batch_norm,
            feature_dropout=feature_dropout,
            layer_norm=layer_norm,
        )

        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        model.to(device)
        model.device = device

        return model
