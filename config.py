"""
=============================================================================
config.py — 全局超参数配置
=============================================================================
集中管理所有可调参数，便于系统化调参。
=============================================================================
"""

import torch
from dataclasses import dataclass, field
from typing import List


@dataclass
class DataConfig:
    """数据生成相关配置"""
    # 每种攻击方案下的负荷工况数
    n_operating_points: int = 100
    # 负荷乘数范围
    load_mult_min: float = 0.75
    load_mult_max: float = 1.25
    # 攻击篡改幅度上限 τ（宋学文论文 §3.1.3）
    tamper_ratio: float = 0.25
    # 电压幅值允许范围 (p.u.)
    v_min: float = 0.95
    v_max: float = 1.05
    # 输出目录
    output_dir: str = "dataset_attack"
    # 随机种子
    seed: int = 42


@dataclass
class ModelConfig:
    """DGFN 模型结构配置"""
    # 输入特征维度: [Ui, Pi, Qi, Uj, Pj, Qj]
    feature_dim: int = 6
    # GCN 编码器隐藏层维度（论文设置）
    gcn_hidden: List[int] = field(default_factory=lambda: [128, 64])
    # 解码器 FCN 隐藏层维度
    fcn_hidden: List[int] = field(default_factory=lambda: [256, 128])
    # 参数输出维度 [b, g]
    param_output_dim: int = 2
    # Radius Graph 初始阈值
    radius_threshold: float = 0.5
    # Sigmoid 温度
    temperature: float = 10.0
    # Dropout
    dropout: float = 0.1
    # 是否启用 STE 可微二值化
    use_ste: bool = True
    # 拓扑判定阈值（推理时）
    topo_threshold: float = 0.5


@dataclass
class TrainConfig:
    """训练配置"""
    epochs: int = 300
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    # 损失权重
    param_weight: float = 1.0
    topo_weight: float = 1.0
    hsic_weight: float = 0.1
    coupling_weight: float = 0.1
    # 早停
    patience: int = 40
    grad_clip: float = 1.0
    lr_min: float = 1e-6
    # 设备
    device: str = "auto"
    # 保存路径
    save_dir: str = "checkpoints"

    def get_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


@dataclass
class DetectorConfig:
    """攻击检测器配置"""
    # 归一化残差阈值（宋学文论文 §3.1.4）
    residual_threshold: float = 3.0
    # 区间状态估计 3σ 系数
    interval_sigma_coeff: float = 3.0


@dataclass
class Config:
    """总配置"""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)

    def summary(self) -> str:
        return (
            "=" * 60 + "\n"
            "  考虑拓扑攻击的配电网拓扑识别与参数辨识系统\n"
            "=" * 60 + "\n"
            f"  数据: 工况数={self.data.n_operating_points}, "
            f"篡改率={self.data.tamper_ratio}\n"
            f"  模型: GCN={self.model.gcn_hidden}, FCN={self.model.fcn_hidden}\n"
            f"  训练: LR={self.train.learning_rate}, Epochs={self.train.epochs}\n"
            f"  检测: 残差阈值={self.detector.residual_threshold}\n"
            "=" * 60
        )
