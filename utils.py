"""
=============================================================================
utils.py — 数据加载、归一化与评估工具
=============================================================================
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, Tuple
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class DGFNDataset(Dataset):
    """
    DGFN 攻击场景数据集

    每个样本包含:
        x:           (n_line, 6)      篡改后的支路特征
        y_param:     (n_line, 2)      参数标签 [b, g]（归一化后）
        y_topo:      (n_line,)        拓扑标签 0/1（攻击后的真实拓扑）
        branch_adj:  (n_line, n_line) 正常状态的支路邻接矩阵
    """

    def __init__(self, features: np.ndarray, params: np.ndarray,
                 topo_labels: np.ndarray, branch_adj: np.ndarray,
                 feat_mean: np.ndarray, feat_std: np.ndarray,
                 param_min: np.ndarray, param_range: np.ndarray):
        self.N = features.shape[0]

        # 特征标准化 (Z-score)
        self.x = torch.from_numpy(
            (features - feat_mean) / (feat_std + 1e-8)
        ).float()

        # 参数标签归一化 (Min-Max → [0, 1])
        params_expanded = np.tile(params[np.newaxis, :, :], (self.N, 1, 1))
        self.y_param = torch.from_numpy(
            (params_expanded - param_min) / (param_range + 1e-8)
        ).float()

        # 拓扑标签
        self.y_topo = torch.from_numpy(topo_labels).float()

        # 邻接矩阵
        self.branch_adj = torch.from_numpy(branch_adj).float()

    def __len__(self):
        return self.N

    def __getitem__(self, idx):
        return {
            'x': self.x[idx],
            'y_param': self.y_param[idx],
            'y_topo': self.y_topo[idx],
            'branch_adj': self.branch_adj[idx],
        }


class DataLoaderFactory:
    """
    数据加载器工厂

    归一化统计量仅从训练集计算（防止数据泄露）。
    """

    def __init__(self, dataset_dir: str):
        self.root = Path(dataset_dir)
        self._load_raw_data()
        self._compute_normalization_stats()

    def _load_raw_data(self):
        self.features = np.load(self.root / "branch_features.npy").astype(np.float32)
        self.params = np.load(self.root / "branch_params.npy").astype(np.float32)
        self.topo_labels = np.load(self.root / "topo_labels.npy").astype(np.float32)
        self.branch_adj = np.load(self.root / "branch_adjacency.npy").astype(np.float32)

        splits_dir = self.root / "splits"
        self.train_idx = np.load(splits_dir / "train_idx.npy")
        self.val_idx = np.load(splits_dir / "val_idx.npy")
        self.test_idx = np.load(splits_dir / "test_idx.npy")

        self.n_lines = self.features.shape[1]
        print(f"[数据加载] 总样本={len(self.features)}, 支路={self.n_lines}")
        print(f"  训练/验证/测试: {len(self.train_idx)}/{len(self.val_idx)}/{len(self.test_idx)}")

    def _compute_normalization_stats(self):
        train_feat = self.features[self.train_idx]
        self.feat_mean = train_feat.mean(axis=(0, 1), keepdims=True)
        self.feat_std = train_feat.std(axis=(0, 1), keepdims=True)
        self.param_min = self.params.min(axis=0, keepdims=True)
        self.param_max = self.params.max(axis=0, keepdims=True)
        self.param_range = self.param_max - self.param_min

    def get_loader(self, mode: str, batch_size: int = 32,
                   shuffle: bool = True) -> DataLoader:
        idx_map = {'train': self.train_idx, 'val': self.val_idx, 'test': self.test_idx}
        indices = idx_map[mode]

        dataset = DGFNDataset(
            features=self.features[indices],
            params=self.params,
            topo_labels=self.topo_labels[indices],
            branch_adj=self.branch_adj[indices],
            feat_mean=self.feat_mean, feat_std=self.feat_std,
            param_min=self.param_min, param_range=self.param_range,
        )
        return DataLoader(dataset, batch_size=batch_size,
                          shuffle=(shuffle and mode == 'train'),
                          num_workers=0, pin_memory=True)

    def normalize_features(self, raw_features: np.ndarray) -> np.ndarray:
        """对单个样本的特征进行归一化（推理时使用）"""
        return (raw_features - self.feat_mean.squeeze()) / (self.feat_std.squeeze() + 1e-8)


# =============================================================================
# 评估工具
# =============================================================================

def evaluate_param_rmse(preds: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    rmse_b = np.sqrt(np.mean((preds[:, :, 0] - targets[:, :, 0]) ** 2))
    rmse_g = np.sqrt(np.mean((preds[:, :, 1] - targets[:, :, 1]) ** 2))
    return {'rmse_b': rmse_b, 'rmse_g': rmse_g}


def evaluate_topology(pred_topo: np.ndarray, true_topo: np.ndarray,
                       threshold: float = 0.5) -> Dict[str, float]:
    pred_bin = (pred_topo > threshold).astype(np.int32).flatten()
    true_bin = true_topo.astype(np.int32).flatten()
    return {
        'accuracy': accuracy_score(true_bin, pred_bin),
        'precision': precision_score(true_bin, pred_bin, zero_division=0),
        'recall': recall_score(true_bin, pred_bin, zero_division=0),
        'f1': f1_score(true_bin, pred_bin, zero_division=0),
    }


def find_optimal_threshold(pred_topo: np.ndarray, true_topo: np.ndarray) -> Tuple[float, Dict]:
    best_t, best_f1, best_m = 0.5, -1, {}
    for t in np.arange(0.1, 0.95, 0.05):
        m = evaluate_topology(pred_topo, true_topo, threshold=t)
        if m['f1'] > best_f1:
            best_f1, best_t, best_m = m['f1'], t, m
    return best_t, best_m
