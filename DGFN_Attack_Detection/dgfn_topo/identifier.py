"""
=============================================================================
dgfn_topo/identifier.py — DGFN拓扑辨识推理引擎
=============================================================================
核心职责:
    接收篡改后的量测数据 → 转换为DGFN模型输入格式 → 推理输出拓扑判定

关键设计:
    1. 将篡改后的电压/功率数据转换为DGFN的支路特征 [Ui, Pi, Qi, Uj, Pj, Qj]
    2. 使用预训练模型进行拓扑辨识
    3. 输出37维拓扑向量（32条常闭支路 + 5条联络开关）
=============================================================================
"""

import numpy as np
import torch
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from .model import DGFN_Joint


# IEEE 33 节点系统的37条支路定义（与DGFN训练数据一致）
ALL_LINE_NAMES = [f"Line{i}" for i in range(1, 33)] + [f"Tie{i}" for i in range(33, 38)]
N_ALL_LINES = 37
N_BUSES = 33

# 支路端点（1-based节点编号）
LINE_ENDPOINTS = {
    "Line1": (1, 2), "Line2": (2, 3), "Line3": (3, 4), "Line4": (4, 5),
    "Line5": (5, 6), "Line6": (6, 7), "Line7": (7, 8), "Line8": (8, 9),
    "Line9": (9, 10), "Line10": (10, 11), "Line11": (11, 12), "Line12": (12, 13),
    "Line13": (13, 14), "Line14": (14, 15), "Line15": (15, 16), "Line16": (16, 17),
    "Line17": (17, 18), "Line18": (2, 19), "Line19": (19, 20), "Line20": (20, 21),
    "Line21": (21, 22), "Line22": (3, 23), "Line23": (23, 24), "Line24": (24, 25),
    "Line25": (6, 26), "Line26": (26, 27), "Line27": (27, 28), "Line28": (28, 29),
    "Line29": (29, 30), "Line30": (30, 31), "Line31": (31, 32), "Line32": (32, 33),
    "Tie33": (25, 29), "Tie34": (8, 21), "Tie35": (12, 22),
    "Tie36": (9, 15), "Tie37": (18, 33),
}


class DGFNTopologyIdentifier:
    """
    基于DGFN的拓扑辨识器

    使用预训练的DGFN模型，将篡改后的电网数据转换为拓扑判定结果
    """

    def __init__(self, checkpoint_path: str, dataset_dir: str,
                 device: str = 'auto'):
        """
        参数:
            checkpoint_path: 预训练模型权重路径
            dataset_dir: 训练数据集目录（用于获取归一化参数）
            device: 计算设备
        """
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # 加载归一化参数
        self._load_normalization_stats(dataset_dir)

        # 加载模型
        self.model = self._load_model(checkpoint_path)
        self.model.eval()

        print(f"[DGFN辨识器] 模型已加载: {checkpoint_path}")
        print(f"[DGFN辨识器] 设备: {self.device}")

    def _load_normalization_stats(self, dataset_dir: str):
        """从训练数据集加载归一化统计量"""
        root = Path(dataset_dir)

        features = np.load(root / "branch_features.npy").astype(np.float32)
        self.params = np.load(root / "branch_params.npy").astype(np.float32)
        train_idx = np.load(root / "splits" / "train_idx.npy")

        train_features = features[train_idx]
        self.feat_mean = train_features.mean(axis=(0, 1), keepdims=True)
        self.feat_std = train_features.std(axis=(0, 1), keepdims=True)

        self.param_min = self.params.min(axis=0, keepdims=True)
        self.param_max = self.params.max(axis=0, keepdims=True)
        self.param_range = self.param_max - self.param_min

    def _load_model(self, checkpoint_path: str) -> DGFN_Joint:
        """加载预训练DGFN模型"""
        # 从检查点中推断模型维度
        state_dict = torch.load(checkpoint_path, map_location=self.device,
                                weights_only=True)
        # 通过第一层GCN的权重形状推断隐藏维度
        gcn1_dim = state_dict['topo_encoder.gcn1.linear.weight'].shape[0]
        gcn2_dim = state_dict['topo_encoder.gcn2.linear.weight'].shape[0]
        fcn1_dim = state_dict['param_decoder.0.weight'].shape[0]
        fcn2_dim = state_dict['param_decoder.3.weight'].shape[0]

        model = DGFN_Joint(
            feature_dim=6,
            gcn_hidden=[gcn1_dim, gcn2_dim],
            fcn_hidden=[fcn1_dim, fcn2_dim],
            param_output_dim=2,
            init_threshold=0.5,
            temperature=10.0,
            dropout=0.1,
            use_ste=True,
        )

        model.load_state_dict(state_dict)
        model = model.to(self.device)
        return model

    def identify_topology(self, tampered_data: Dict,
                           base_result: Dict,
                           threshold: float = 0.5) -> Dict:
        """
        执行拓扑辨识

        参数:
            tampered_data: 篡改后的量测数据 {Vm, Va, V, P, Q, Sf}
            base_result: 基态潮流结果（用于构建初始邻接矩阵）
            threshold: 拓扑判定阈值

        返回:
            字典:
                topo_vector: (37,) 辨识出的拓扑向量 {0, 1}
                topo_probs: (37,) 连通概率 [0, 1]
                active_lines: 辨识为连通的支路名称列表
                disconnected_lines: 辨识为断开的支路名称列表
                adj_matrix: (33, 33) 辨识出的节点邻接矩阵
        """
        # 步骤1: 将篡改数据转换为DGFN输入特征
        features = self._extract_branch_features(tampered_data)

        # 步骤2: 构建邻接矩阵（使用原始拓扑作为初始输入）
        branch_adj = self._build_default_branch_adjacency()

        # 步骤3: 归一化
        x_norm = (features - self.feat_mean.squeeze(0)) / (self.feat_std.squeeze(0) + 1e-8)

        # 步骤4: 转换为张量
        x_tensor = torch.from_numpy(x_norm).float().unsqueeze(0).to(self.device)
        adj_tensor = torch.from_numpy(branch_adj).float().unsqueeze(0).to(self.device)

        # 步骤5: 模型推理
        with torch.no_grad():
            outputs = self.model(x_tensor, adj_tensor, compute_aux=False)

        topo_probs = outputs['pred_topo'].cpu().numpy().squeeze(0)
        topo_vector = (topo_probs > threshold).astype(np.float32)

        # 步骤6: 分析结果
        active_lines = []
        disconnected_lines = []
        for idx, name in enumerate(ALL_LINE_NAMES):
            if topo_vector[idx] > 0.5:
                active_lines.append(name)
            else:
                disconnected_lines.append(name)

        # 步骤7: 构建节点邻接矩阵
        adj_matrix = self._topo_to_node_adjacency(topo_vector)

        return {
            'topo_vector': topo_vector,
            'topo_probs': topo_probs,
            'active_lines': active_lines,
            'disconnected_lines': disconnected_lines,
            'adj_matrix': adj_matrix,
        }

    def _extract_branch_features(self, tampered_data: Dict) -> np.ndarray:
        """
        从篡改数据中提取DGFN所需的支路特征

        每条支路特征: [Ui, Pi, Qi, Uj, Pj, Qj]
        其中 Ui/Uj 为端点电压幅值, Pi/Qi/Pj/Qj 为端点功率
        """
        Vm = tampered_data['Vm']
        P = tampered_data['P']
        Q = tampered_data['Q']

        features = np.zeros((N_ALL_LINES, 6), dtype=np.float32)

        for idx, line_name in enumerate(ALL_LINE_NAMES):
            i, j = LINE_ENDPOINTS[line_name]
            i_0, j_0 = i - 1, j - 1  # 转为0索引

            if i_0 < len(Vm) and j_0 < len(Vm):
                features[idx] = [
                    Vm[i_0], P[i_0], Q[i_0],
                    Vm[j_0], P[j_0], Q[j_0]
                ]

        return features

    def _build_default_branch_adjacency(self) -> np.ndarray:
        """
        构建默认的支路邻接矩阵（原始IEEE33拓扑: 32条常闭支路闭合, 5条联络断开）
        """
        topo = np.zeros(N_ALL_LINES, dtype=np.float32)
        topo[:32] = 1.0  # 32条常闭支路默认闭合

        adj = np.zeros((N_ALL_LINES, N_ALL_LINES), dtype=np.float32)
        active_lines = []
        for idx in range(N_ALL_LINES):
            if topo[idx] > 0.5:
                active_lines.append((idx, set(LINE_ENDPOINTS[ALL_LINE_NAMES[idx]])))

        for i, (idx_i, ep_i) in enumerate(active_lines):
            for j, (idx_j, ep_j) in enumerate(active_lines):
                if i != j and not ep_i.isdisjoint(ep_j):
                    adj[idx_i, idx_j] = 1.0

        return adj

    def _topo_to_node_adjacency(self, topo_vector: np.ndarray) -> np.ndarray:
        """将拓扑向量转换为节点邻接矩阵"""
        adj = np.zeros((N_BUSES, N_BUSES), dtype=np.float32)
        for idx, name in enumerate(ALL_LINE_NAMES):
            if topo_vector[idx] > 0.5:
                i, j = LINE_ENDPOINTS[name]
                adj[i - 1, j - 1] = 1.0
                adj[j - 1, i - 1] = 1.0
        return adj

    @staticmethod
    def get_line_name_for_branch_idx(branch_idx: int) -> Optional[str]:
        """
        将攻击检测中的32支路索引映射到DGFN的37支路名称

        攻击检测使用0-31索引（对应Line1-Line32）
        DGFN使用0-36索引（Line1-Line32 + Tie33-Tie37）
        """
        if 0 <= branch_idx < 32:
            return f"Line{branch_idx + 1}"
        return None

    @staticmethod
    def get_dgfn_idx_for_branch_idx(branch_idx: int) -> int:
        """32支路索引 → 37支路索引"""
        return branch_idx  # Line1-Line32 在两个系统中的索引相同
