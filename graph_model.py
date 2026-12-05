import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv, global_add_pool

class MyGraphNN(nn.Module):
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

        self.conv1 = NNConv(input_dim, hidden_dim, edge_network_1, aggr="sum")
        self.conv2 = NNConv(hidden_dim, hidden_dim, edge_network_2, aggr="sum")
        self.conv3 = NNConv(hidden_dim, hidden_dim, edge_network_3, aggr="sum")

        self.node_norm1 = nn.LayerNorm(hidden_dim)
        self.node_norm2 = nn.LayerNorm(hidden_dim)
        self.node_norm3 = nn.LayerNorm(hidden_dim)

        combined_dim = hidden_dim + graph_dim
        self.graph_mlp = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.Softmax(dim=1),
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
        x = self.node_norm1(F.softmax(x))
        x = self.conv2(x, edge_index, edge_attr)
        x = self.node_norm2(F.softmax(x))
        x = self.conv3(x, edge_index, edge_attr)
        x = self.node_norm3(F.softmax(x))

        graph_embedding = global_add_pool(x, batch)
        graph_embedding = torch.cat([graph_embedding, data.graph_attr], dim=1)
        graph_embedding = self.graph_mlp(graph_embedding)

        outcome_logits = self.outcome_head(graph_embedding)
        pass_height_logits = self.pass_height_head(graph_embedding)
        flag_logits = self.flag_head(graph_embedding)
        regression = self.regression_head(graph_embedding)

        return outcome_logits, pass_height_logits, flag_logits, regression