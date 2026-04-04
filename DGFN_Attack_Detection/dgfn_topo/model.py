"""
=============================================================================
dgfn_topo/model.py — 动态图融合网络 (DGFN) 拓扑辨识模型
=============================================================================
从 DGFN_Topology_Project 移植并适配的核心模型。

模型输入: 支路特征 X (B, L, 6) + 邻接矩阵 A (B, L, L)
模型输出: 拓扑连通概率 τ (B, L) ∈ [0, 1] + 参数预测 (B, L, 2)

关键组件:
    1. RadiusGraph: 动态邻接矩阵构建
    2. TwoLayerGCN: 图卷积编码器（三子空间）
    3. Attention: 三子空间注意力融合
    4. 拓扑解码分支 + 参数解码分支
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class GCNLayer(nn.Module):
    """图卷积层（Kipf & Welling, 2017）"""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.size()
        eye = torch.eye(N, device=adj.device).unsqueeze(0)
        adj_hat = adj + eye
        degree = adj_hat.sum(dim=2, keepdim=True).clamp(min=1e-6)
        d_inv_sqrt = degree.pow(-0.5)
        adj_norm = adj_hat * d_inv_sqrt * d_inv_sqrt.transpose(1, 2)
        support = torch.bmm(adj_norm, x)
        return self.linear(support)


class TwoLayerGCN(nn.Module):
    """两层GCN编码器"""

    def __init__(self, in_dim: int, hidden_dims: list, dropout: float = 0.1):
        super().__init__()
        self.gcn1 = GCNLayer(in_dim, hidden_dims[0])
        self.gcn2 = GCNLayer(hidden_dims[0], hidden_dims[1])
        self.norm1 = nn.LayerNorm(hidden_dims[0])
        self.norm2 = nn.LayerNorm(hidden_dims[1])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm1(self.gcn1(x, adj)))
        h = self.dropout(h)
        h = F.relu(self.norm2(self.gcn2(h, adj)))
        return h


class RadiusGraph(nn.Module):
    """Radius Graph动态邻接矩阵构建"""

    def __init__(self, feature_dim: int, init_threshold: float = 0.5,
                 temperature: float = 10.0):
        super().__init__()
        self.transform = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim),
        )
        self.threshold = nn.Parameter(torch.tensor(init_threshold))
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = self.transform(x)
        x_norm = F.normalize(x_t, p=2, dim=2)
        sim = torch.bmm(x_norm, x_norm.transpose(1, 2))
        adj = torch.sigmoid((sim - self.threshold) * self.temperature)
        B, N, _ = adj.size()
        eye = torch.eye(N, device=adj.device).unsqueeze(0)
        adj = adj * (1 - eye)
        return adj


class STEBinarize(torch.autograd.Function):
    """Straight-Through Estimator 二值化"""

    @staticmethod
    def forward(ctx, input_tensor: torch.Tensor, threshold: float = 0.5):
        return (input_tensor > threshold).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class DGFN_Joint(nn.Module):
    """
    动态图融合网络 — 参数-拓扑联合辨识版本

    核心改动（相对论文原版DGFN）:
    1. 新增拓扑解码分支
    2. 拓扑分支使用STE可微二值化
    3. 拓扑-参数耦合损失
    """

    def __init__(self, feature_dim=6, gcn_hidden=None, fcn_hidden=None,
                 param_output_dim=2, init_threshold=0.5,
                 temperature=10.0, dropout=0.1, use_ste=True):
        super().__init__()
        if gcn_hidden is None:
            gcn_hidden = [128, 64]
        if fcn_hidden is None:
            fcn_hidden = [256, 128]

        self.use_ste = use_ste
        hidden_dim = gcn_hidden[-1]

        # 三个子空间编码器
        self.topo_encoder = TwoLayerGCN(feature_dim, gcn_hidden, dropout)
        self.feat_encoder = TwoLayerGCN(feature_dim, gcn_hidden, dropout)
        self.fusion_encoder = TwoLayerGCN(feature_dim, gcn_hidden, dropout)

        # Radius Graph
        self.radius_graph = RadiusGraph(feature_dim, init_threshold, temperature)

        # 注意力机制
        self.attn_W = nn.Linear(hidden_dim, hidden_dim)
        self.attn_H = nn.Linear(hidden_dim, 1)

        # 参数解码分支
        self.param_decoder = nn.Sequential(
            nn.Linear(hidden_dim, fcn_hidden[0]), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fcn_hidden[0], fcn_hidden[1]), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fcn_hidden[1], param_output_dim), nn.Sigmoid(),
        )

        # 拓扑解码分支
        self.topo_decoder = nn.Sequential(
            nn.Linear(hidden_dim, fcn_hidden[0] // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fcn_hidden[0] // 2, fcn_hidden[1] // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fcn_hidden[1] // 2, 1), nn.Sigmoid(),
        )

    def _attention(self, z_s, z_sf, z_f):
        s_s = self.attn_H(torch.tanh(self.attn_W(z_s)))
        s_sf = self.attn_H(torch.tanh(self.attn_W(z_sf)))
        s_f = self.attn_H(torch.tanh(self.attn_W(z_f)))
        scores = torch.cat([s_s, s_sf, s_f], dim=-1)
        alpha = F.softmax(scores, dim=-1)
        z_out = (alpha[..., 0:1] * z_s + alpha[..., 1:2] * z_sf + alpha[..., 2:3] * z_f)
        return z_out, alpha

    def compute_hsic(self, z1, z2):
        B, N, D = z1.size()
        K1 = torch.bmm(z1, z1.transpose(1, 2))
        K2 = torch.bmm(z2, z2.transpose(1, 2))
        H_mat = (torch.eye(N, device=z1.device) - 1.0 / N).unsqueeze(0).expand(B, -1, -1)
        K1c = torch.bmm(H_mat, torch.bmm(K1, H_mat))
        hsic = torch.einsum('bii->b', torch.bmm(K1c, K2))
        return hsic.mean() / ((N - 1) ** 2 + 1e-8)

    def forward(self, x, adj, compute_aux=True):
        adj_dynamic = self.radius_graph(x)

        z_s = self.topo_encoder(x, adj)
        z_f = self.feat_encoder(x, adj_dynamic)
        z_sf1 = self.fusion_encoder(x, adj)
        z_sf2 = self.fusion_encoder(x, adj_dynamic)
        z_sf = (z_sf1 + z_sf2) / 2.0

        z_final, alpha = self._attention(z_s, z_sf, z_f)

        pred_param = self.param_decoder(z_final)
        pred_topo = self.topo_decoder(z_final).squeeze(-1)

        if self.use_ste and self.training:
            pred_topo_hard = STEBinarize.apply(pred_topo, 0.5)
        else:
            pred_topo_hard = (pred_topo > 0.5).float()

        hsic_loss = torch.tensor(0.0, device=x.device)
        if compute_aux:
            hsic_loss = self.compute_hsic(z_s, z_sf1) + self.compute_hsic(z_f, z_sf2)

        return {
            'pred_param': pred_param,
            'pred_topo': pred_topo,
            'pred_topo_hard': pred_topo_hard,
            'hsic_loss': hsic_loss,
            'alpha': alpha,
            'adj_dynamic': adj_dynamic,
        }
