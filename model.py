"""
=============================================================================
model.py — 模块3: 动态图融合网络 (DGFN) — 拓扑-参数联合辨识
=============================================================================
基于 Wang et al. IEEE TII 2025 论文改造：

架构:
  输入: X (B, L, 6) 支路特征, A_s (B, L, L) 静态邻接矩阵
    ↓
  Radius Graph → A_f (动态邻接矩阵)
    ↓
  三个子空间编码:
    Z_s  = GCN(X, A_s)       拓扑结构空间
    Z_f  = GCN(X, A_f)       特征结构空间
    Z_sf = [GCN_shared(X, A_s) + GCN_shared(X, A_f)] / 2  融合空间
    ↓
  注意力融合: Z = α_s·Z_s + α_sf·Z_sf + α_f·Z_f
    ↓
  双分支解码:
    参数分支: FCN → sigmoid → (b, g)
    拓扑分支: FCN → sigmoid → τ ∈ [0,1] → STE二值化

损失函数:
  L = λ_p·L_MSE + λ_t·L_BCE + λ_h·L_HSIC + λ_c·L_coupling
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict


# =============================================================================
# 基础图卷积层
# =============================================================================

class GCNLayer(nn.Module):
    """
    图卷积层 (Kipf & Welling, 2017)

    Z^{l+1} = σ(D̃^{-1/2} Ã D̃^{-1/2} Z^l W^l)    (论文公式 3)
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:   (B, N, F_in)  节点/支路特征
            adj: (B, N, N)     邻接矩阵
        Returns:
            (B, N, F_out)
        """
        B, N, _ = x.size()

        # 添加自环: Ã = A + I
        eye = torch.eye(N, device=adj.device).unsqueeze(0)
        adj_hat = adj + eye

        # 度矩阵归一化: D̃^{-1/2} Ã D̃^{-1/2}
        degree = adj_hat.sum(dim=2, keepdim=True).clamp(min=1e-6)
        d_inv_sqrt = degree.pow(-0.5)
        adj_norm = adj_hat * d_inv_sqrt * d_inv_sqrt.transpose(1, 2)

        # 图卷积
        support = torch.bmm(adj_norm, x)
        output = self.linear(support)
        return output


class TwoLayerGCN(nn.Module):
    """两层 GCN 编码器（含 LayerNorm + ReLU + Dropout）"""

    def __init__(self, in_dim: int, hidden_dims: list, dropout: float = 0.1):
        super().__init__()
        self.gcn1 = GCNLayer(in_dim, hidden_dims[0])
        self.gcn2 = GCNLayer(hidden_dims[0], hidden_dims[1])
        self.norm1 = nn.LayerNorm(hidden_dims[0])
        self.norm2 = nn.LayerNorm(hidden_dims[1])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = self.gcn1(x, adj)
        h = self.norm1(h)
        h = F.relu(h)
        h = self.dropout(h)
        h = self.gcn2(h, adj)
        h = self.norm2(h)
        h = F.relu(h)
        return h


class RadiusGraph(nn.Module):
    """
    Radius Graph 动态邻接矩阵构建（论文公式 5, 6）

    通过余弦相似度 + 可学习阈值 + sigmoid 软阈值
    从节点特征动态构建邻接矩阵 A_f。
    """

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
        # 移除自环
        B, N, _ = adj.size()
        eye = torch.eye(N, device=adj.device).unsqueeze(0)
        adj = adj * (1 - eye)
        return adj


# =============================================================================
# Straight-Through Estimator (STE) 可微二值化
# =============================================================================

class STEBinarize(torch.autograd.Function):
    """正向: 硬阈值 → {0,1}; 反向: 梯度直通"""

    @staticmethod
    def forward(ctx, input_tensor: torch.Tensor, threshold: float = 0.5):
        return (input_tensor > threshold).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


def ste_binarize(x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    return STEBinarize.apply(x, threshold)


# =============================================================================
# DGFN 主模型
# =============================================================================

class DGFN_Joint(nn.Module):
    """
    Dynamic Graph Fusion Network — 拓扑-参数联合辨识

    改进点:
    1. 双分支解码（参数 + 拓扑）
    2. STE 可微二值化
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

        # 注意力融合（论文公式 11-14）
        self.attn_W = nn.Linear(hidden_dim, hidden_dim)
        self.attn_H = nn.Linear(hidden_dim, 1)

        # 参数解码分支
        self.param_decoder = nn.Sequential(
            nn.Linear(hidden_dim, fcn_hidden[0]),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fcn_hidden[0], fcn_hidden[1]),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fcn_hidden[1], param_output_dim),
            nn.Sigmoid(),
        )

        # 拓扑解码分支
        self.topo_decoder = nn.Sequential(
            nn.Linear(hidden_dim, fcn_hidden[0] // 2),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fcn_hidden[0] // 2, fcn_hidden[1] // 2),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fcn_hidden[1] // 2, 1),
            nn.Sigmoid(),
        )

    def _attention(self, z_s, z_sf, z_f):
        """三子空间注意力融合（论文公式 11-14）"""
        s_s = self.attn_H(torch.tanh(self.attn_W(z_s)))
        s_sf = self.attn_H(torch.tanh(self.attn_W(z_sf)))
        s_f = self.attn_H(torch.tanh(self.attn_W(z_f)))
        scores = torch.cat([s_s, s_sf, s_f], dim=-1)
        alpha = F.softmax(scores, dim=-1)
        z_out = (alpha[..., 0:1] * z_s +
                 alpha[..., 1:2] * z_sf +
                 alpha[..., 2:3] * z_f)
        return z_out, alpha

    def compute_hsic(self, z1, z2):
        """HSIC 独立性约束（论文公式 15-17）"""
        B, N, D = z1.size()
        K1 = torch.bmm(z1, z1.transpose(1, 2))
        K2 = torch.bmm(z2, z2.transpose(1, 2))
        H = (torch.eye(N, device=z1.device) - 1.0 / N).unsqueeze(0).expand(B, -1, -1)
        K1c = torch.bmm(H, torch.bmm(K1, H))
        hsic = torch.einsum('bii->b', torch.bmm(K1c, K2))
        return hsic.mean() / ((N - 1) ** 2 + 1e-8)

    def forward(self, x, adj, compute_aux=True):
        """
        Args:
            x:    (B, L, 6) 支路特征
            adj:  (B, L, L) 静态邻接矩阵
        Returns:
            字典: pred_param, pred_topo, pred_topo_hard, hsic_loss, alpha, adj_dynamic
        """
        # 动态邻接矩阵
        adj_dynamic = self.radius_graph(x)

        # 三子空间编码
        z_s = self.topo_encoder(x, adj)
        z_f = self.feat_encoder(x, adj_dynamic)
        z_sf1 = self.fusion_encoder(x, adj)
        z_sf2 = self.fusion_encoder(x, adj_dynamic)
        z_sf = (z_sf1 + z_sf2) / 2.0

        # 注意力融合
        z_final, alpha = self._attention(z_s, z_sf, z_f)

        # 双分支解码
        pred_param = self.param_decoder(z_final)
        pred_topo = self.topo_decoder(z_final).squeeze(-1)

        # STE 二值化
        if self.use_ste and self.training:
            pred_topo_hard = ste_binarize(pred_topo, 0.5)
        else:
            pred_topo_hard = (pred_topo > 0.5).float()

        # HSIC 辅助损失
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


# =============================================================================
# 联合损失函数（论文公式 20）
# =============================================================================

class JointLoss(nn.Module):
    """
    L = λ_p·MSE + λ_t·BCE + λ_h·HSIC + λ_c·Coupling

    Coupling: (1-τ_k)·||ŷ_k||² — 断开支路的参数应趋近零
    """

    def __init__(self, param_weight=1.0, topo_weight=1.0,
                 hsic_weight=0.1, coupling_weight=0.1):
        super().__init__()
        self.pw = param_weight
        self.tw = topo_weight
        self.hw = hsic_weight
        self.cw = coupling_weight
        self.bce = nn.BCELoss()

    def forward(self, outputs, y_param, y_topo):
        loss_param = F.mse_loss(outputs['pred_param'], y_param)
        loss_topo = self.bce(outputs['pred_topo'], y_topo)
        hsic = outputs['hsic_loss']

        # 耦合约束
        mask = (1.0 - outputs['pred_topo']).unsqueeze(-1)
        mag = (outputs['pred_param'] ** 2).sum(dim=-1, keepdim=True)
        loss_coupling = (mask * mag).mean()

        total = (self.pw * loss_param + self.tw * loss_topo +
                 self.hw * hsic + self.cw * loss_coupling)

        return {
            'total': total, 'param': loss_param,
            'topo': loss_topo, 'hsic': hsic, 'coupling': loss_coupling,
        }
