import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv, global_mean_pool, global_max_pool

class GraphNN1(nn.Module):
    def __init__(
        self,
        input_dim: int,
        edge_dim: int,
        graph_dim: int,
        hidden_dim: int = 64,
        output_dim: int = 11,
        num_outcome_classes: int = 6,
        num_pass_height_classes: int = 3,
    ):
        super().__init__()

        edge_network_1 = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim * input_dim),
        )
        edge_network_2 = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim * hidden_dim),
        )

        self.conv1 = NNConv(input_dim, hidden_dim, edge_network_1, aggr="mean")
        self.conv2 = NNConv(hidden_dim, hidden_dim, edge_network_2, aggr="mean")

        self.node_norm1 = nn.LayerNorm(hidden_dim)
        self.node_norm2 = nn.LayerNorm(hidden_dim)

        combined_dim = hidden_dim + graph_dim
        self.graph_mlp = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.LeakyReLU(negative_slope=0.01),
            nn.LayerNorm(hidden_dim),
        )

        self.outcome_head = nn.Linear(hidden_dim, num_outcome_classes)
        self.pass_height_head = nn.Linear(hidden_dim, num_pass_height_classes)
        self.flag_head = nn.Linear(hidden_dim, 3)
        self.regression_head = nn.Linear(hidden_dim, 2)

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        batch = getattr(
            data,
            "batch",
            torch.zeros(x.size(0), dtype=torch.long, device=x.device),
        )

        x = self.conv1(x, edge_index, edge_attr)
        x = self.node_norm1(F.leaky_relu(x, negative_slope=0.01))

        x = self.conv2(x, edge_index, edge_attr)
        x = self.node_norm2(F.leaky_relu(x, negative_slope=0.01))

        graph_embedding = global_mean_pool(x, batch)
        graph_embedding = torch.cat([graph_embedding, data.graph_attr], dim=1)
        graph_embedding = self.graph_mlp(graph_embedding)

        outcome_logits = self.outcome_head(graph_embedding)
        pass_height_logits = self.pass_height_head(graph_embedding)
        flag_logits = self.flag_head(graph_embedding)
        regression = self.regression_head(graph_embedding)

        return outcome_logits, pass_height_logits, flag_logits, regression

"""
Epoch 1: train_loss=3.887737 validation_loss=3.708125 outcome_acc=0.4846 height_acc=0.6128 flag_acc=0.7237 reg_rmse=0.1913
Epoch 2: train_loss=3.546539 validation_loss=3.614610 outcome_acc=0.4434 height_acc=0.6264 flag_acc=0.7424 reg_rmse=0.1825
Epoch 3: train_loss=3.444067 validation_loss=3.563923 outcome_acc=0.5186 height_acc=0.6975 flag_acc=0.7994 reg_rmse=0.1777
Epoch 4: train_loss=3.367879 validation_loss=3.629910 outcome_acc=0.6081 height_acc=0.6796 flag_acc=0.8713 reg_rmse=0.1699
Epoch 5: train_loss=3.322756 validation_loss=3.541983 outcome_acc=0.6254 height_acc=0.6832 flag_acc=0.7717 reg_rmse=0.1669
Epoch 6: train_loss=3.272018 validation_loss=3.688563 outcome_acc=0.4908 height_acc=0.6495 flag_acc=0.8393 reg_rmse=0.1718
Epoch 7: train_loss=3.241073 validation_loss=3.625842 outcome_acc=0.6214 height_acc=0.5853 flag_acc=0.8194 reg_rmse=0.1687
Epoch 8: train_loss=3.202454 validation_loss=3.594121 outcome_acc=0.5434 height_acc=0.7227 flag_acc=0.7732 reg_rmse=0.1677
Epoch 9: train_loss=3.163032 validation_loss=3.608479 outcome_acc=0.5101 height_acc=0.7303 flag_acc=0.8163 reg_rmse=0.1683
Epoch 10: train_loss=3.136970 validation_loss=3.704046 outcome_acc=0.6378 height_acc=0.6534 flag_acc=0.8476 reg_rmse=0.1662
Epoch 11: train_loss=3.103742 validation_loss=3.712374 outcome_acc=0.5026 height_acc=0.7267 flag_acc=0.7282 reg_rmse=0.1672
Epoch 12: train_loss=3.080205 validation_loss=3.783727 outcome_acc=0.4141 height_acc=0.6787 flag_acc=0.8475 reg_rmse=0.1666
Epoch 13: train_loss=3.048802 validation_loss=3.844095 outcome_acc=0.6858 height_acc=0.7190 flag_acc=0.8859 reg_rmse=0.1663
Epoch 14: train_loss=3.019810 validation_loss=3.786340 outcome_acc=0.4975 height_acc=0.6217 flag_acc=0.8406 reg_rmse=0.1652
Epoch 15: train_loss=2.992909 validation_loss=3.831547 outcome_acc=0.5878 height_acc=0.6778 flag_acc=0.8349 reg_rmse=0.1675
Early stopping at epoch 15
test metrics: {'loss': 3.4156541700427776, 'outcome_accuracy': 0.6330011956954962, 'pass_height_accuracy': 0.6897568752491032, 'flag_accuracy': 0.7621097382755414, 'regression_rmse': 0.16329282984403382}
"""

class GraphNNReg(nn.Module):
    def __init__(
        self,
        input_dim: int,
        edge_dim: int,
        graph_dim: int,
        hidden_dim: int = 64,
        output_dim: int = 11,
        num_outcome_classes: int = 6,
        num_pass_height_classes: int = 3,
    ):
        super().__init__()

        edge_network_1 = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim * input_dim),
        )
        edge_network_2 = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim * hidden_dim),
        )
        edge_network_3 = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim * hidden_dim),
        )

        self.conv1 = NNConv(input_dim, hidden_dim, edge_network_1, aggr="mean")
        self.conv2 = NNConv(hidden_dim, hidden_dim, edge_network_2, aggr="mean")
        self.conv3 = NNConv(hidden_dim, hidden_dim, edge_network_3, aggr="mean")

        self.node_norm1 = nn.LayerNorm(hidden_dim)
        self.node_norm2 = nn.LayerNorm(hidden_dim)
        self.node_norm3 = nn.LayerNorm(hidden_dim)

        # Conv1 changes input_dim -> hidden_dim, so project the residual into the
        # hidden dimension before adding it.
        self.input_projection = nn.Linear(input_dim, hidden_dim)

        combined_dim = 2 * hidden_dim + graph_dim
        self.graph_mlp = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.LeakyReLU(negative_slope=0.01),
            nn.LayerNorm(hidden_dim),
        )

        self.regression_head = nn.Linear(hidden_dim, output_dim)

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        batch = getattr(
            data,
            "batch",
            torch.zeros(x.size(0), dtype=torch.long, device=x.device),
        )

        residual = self.input_projection(x)
        x = self.conv1(x, edge_index, edge_attr)
        x = residual + self.node_norm1(F.leaky_relu(x, negative_slope=0.01))

        residual = x
        x = self.conv2(x, edge_index, edge_attr)
        x = residual + self.node_norm2(F.leaky_relu(x, negative_slope=0.01))

        residual = x
        x = self.conv3(x, edge_index, edge_attr)
        x = residual + self.node_norm3(F.leaky_relu(x, negative_slope=0.01))

        mean_embedding = global_mean_pool(x, batch)
        max_embedding = global_max_pool(x, batch)
        graph_embedding = torch.cat([mean_embedding, max_embedding, data.graph_attr], dim=1)
        graph_embedding = self.graph_mlp(graph_embedding)

        return self.regression_head(graph_embedding)