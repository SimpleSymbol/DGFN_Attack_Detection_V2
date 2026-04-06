"""
=============================================================================
attack_detector.py — 模块2: 归一化残差 + 区间状态估计联合检测
=============================================================================
复现宋学文论文 §3.2：

检测策略（论文公式 3-21, 3-22）：
  1. 进行传统 WLS 状态估计，计算归一化残差 r^N
  2. 进行区间状态估计，得到状态变量的区间 [x_i, x̄_i]
  3. 当 max(r^N) > R（阈值）或 x̂_i ∉ [x_i, x̄_i] 时，
     判定系统受到攻击，触发拓扑识别

实现说明：
  - 使用 Pandapower 内置的 WLS 状态估计器
  - 区间状态估计使用简化的 3σ 区间方法
  - 归一化残差通过 Pandapower 状态估计结果计算
=============================================================================
"""

import numpy as np
import pandapower as pp
from typing import Dict, Tuple, Optional, List
from ieee33_model import IEEE33Model
import copy
import logging

logger = logging.getLogger(__name__)


class AttackDetector:
    """
    配电网拓扑攻击检测器

    联合使用归一化残差和区间状态估计进行攻击检测。
    """

    def __init__(self, ieee33: IEEE33Model,
                 residual_threshold: float = 3.0,
                 sigma_coeff: float = 3.0):
        """
        Args:
            ieee33: IEEE33 模型实例
            residual_threshold: 归一化残差告警阈值 R（论文取3.0）
            sigma_coeff: 区间状态估计的 σ 系数
        """
        self.ieee33 = ieee33
        self.residual_threshold = residual_threshold
        self.sigma_coeff = sigma_coeff

    def compute_normalized_residuals(self, net: pp.pandapowerNet,
                                     tampered_vm: np.ndarray = None
                                     ) -> Dict:
        """
        计算归一化残差（论文公式 3-15, 3-16）

        原理：
            r = z̄ - h(x̂)            (量测残差, 式 3-15)
            r^N = |r| / √(diag(S·R))  (归一化残差, 式 3-16)

        其中 S = I - H(H^T R^{-1} H)^{-1} H^T R^{-1}

        简化实现：
        由于 Pandapower 的状态估计 API 封装度较高，
        我们直接通过比较"篡改量测"与"正常潮流结果"来计算残差，
        并使用量测方差进行归一化。

        Args:
            net: 已完成潮流的正常网络
            tampered_vm: 篡改后的节点电压幅值 (n_bus,)

        Returns:
            字典包含:
                residuals: (n_bus,) 各节点的归一化残差
                max_residual: 最大归一化残差
                suspect_buses: 超过阈值的可疑节点列表
                is_attacked: 是否判定受攻击
        """
        n_bus = self.ieee33.n_bus

        # 正常状态下的节点电压
        normal_vm = net.res_bus.vm_pu.values.copy()

        if tampered_vm is None:
            return {
                'residuals': np.zeros(n_bus),
                'max_residual': 0.0,
                'suspect_buses': [],
                'is_attacked': False,
            }

        # 量测误差标准差（假设电压量测精度 0.5%）
        sigma_v = 0.005 * np.ones(n_bus)
        sigma_v[0] = 0.001  # 松弛节点精度更高

        # 残差 = 篡改量测 - 正常估计值
        residuals = np.abs(tampered_vm - normal_vm)

        # 归一化残差
        normalized_residuals = residuals / (sigma_v + 1e-10)

        max_residual = np.max(normalized_residuals)
        suspect_buses = np.where(normalized_residuals > self.residual_threshold)[0].tolist()

        is_attacked = max_residual > self.residual_threshold

        return {
            'residuals': normalized_residuals,
            'max_residual': max_residual,
            'suspect_buses': suspect_buses,
            'is_attacked': is_attacked,
        }

    def interval_state_estimation(self, net: pp.pandapowerNet,
                                   tampered_vm: np.ndarray = None
                                   ) -> Dict:
        """
        区间状态估计（论文 §3.2.1）

        基于 3σ 准则构建区间量测量：
            [z_m - 3σ,  z_m + 3σ]     (论文引用 [91])

        检查每个节点的状态估计值是否落在区间内。

        简化实现：
        用正常潮流结果作为"真实状态"，
        构建 ±3σ 区间，判断篡改值是否越界。

        Returns:
            字典包含:
                interval_lower: (n_bus,) 区间下限
                interval_upper: (n_bus,) 区间上限
                out_of_bound: (n_bus,) 布尔数组，是否越界
                violation_count: 越界节点数
        """
        n_bus = self.ieee33.n_bus

        # 正常状态
        normal_vm = net.res_bus.vm_pu.values.copy()

        # 量测不确定性
        sigma = 0.005 * np.ones(n_bus)
        sigma[0] = 0.001

        # 区间 [x - 3σ, x + 3σ]
        interval_lower = normal_vm - self.sigma_coeff * sigma
        interval_upper = normal_vm + self.sigma_coeff * sigma

        if tampered_vm is None:
            return {
                'interval_lower': interval_lower,
                'interval_upper': interval_upper,
                'out_of_bound': np.zeros(n_bus, dtype=bool),
                'violation_count': 0,
            }

        # 检查篡改值是否在区间内
        out_of_bound = (tampered_vm < interval_lower) | (tampered_vm > interval_upper)

        return {
            'interval_lower': interval_lower,
            'interval_upper': interval_upper,
            'out_of_bound': out_of_bound,
            'violation_count': int(np.sum(out_of_bound)),
            'violation_buses': np.where(out_of_bound)[0].tolist(),
        }

    def detect_attack(self, net: pp.pandapowerNet,
                      tampered_features: np.ndarray) -> Dict:
        """
        联合攻击检测（论文 §3.2.2, 公式 3-21）

        检测判据：
            l_A = (x̂_i ∉ [x_i, x̄_i]) || (r^N_max > R)

        当任一条件触发时，判定系统受到攻击。

        Args:
            net: 已完成潮流的正常网络
            tampered_features: (n_line, 6) 篡改后的支路特征

        Returns:
            检测结果字典
        """
        # 从篡改特征中提取每个节点的电压
        # 特征格式: [Ui, Pi, Qi, Uj, Pj, Qj]
        n_bus = self.ieee33.n_bus
        tampered_vm = np.ones(n_bus, dtype=np.float32)

        # 从支路特征重构节点电压
        for line_idx in range(self.ieee33.n_line):
            fb, tb = self.ieee33.line_endpoints[line_idx]
            tampered_vm[fb] = tampered_features[line_idx, 0]  # Ui
            tampered_vm[tb] = tampered_features[line_idx, 3]  # Uj

        # 归一化残差检测
        residual_result = self.compute_normalized_residuals(net, tampered_vm)

        # 区间状态估计检测
        interval_result = self.interval_state_estimation(net, tampered_vm)

        # 联合判定（公式 3-21）
        is_attacked = (residual_result['is_attacked'] or
                       interval_result['violation_count'] > 0)

        # 识别伪造攻击支路：归一化残差最大的支路
        # 计算每条支路两端节点残差的最大值
        line_residuals = np.zeros(self.ieee33.n_line)
        for line_idx in range(self.ieee33.n_line):
            fb, tb = self.ieee33.line_endpoints[line_idx]
            line_residuals[line_idx] = max(
                residual_result['residuals'][fb],
                residual_result['residuals'][tb]
            )

        suspect_fake_line = int(np.argmax(line_residuals))

        result = {
            'is_attacked': is_attacked,
            'max_residual': residual_result['max_residual'],
            'suspect_buses': residual_result['suspect_buses'],
            'interval_violations': interval_result['violation_count'],
            'violation_buses': interval_result.get('violation_buses', []),
            'suspect_fake_line': suspect_fake_line,
            'line_residuals': line_residuals,
            'residual_result': residual_result,
            'interval_result': interval_result,
        }

        return result

    def print_detection_report(self, result: Dict):
        """打印检测报告"""
        print("\n" + "=" * 60)
        print("  模块2: 联合攻击检测报告")
        print("=" * 60)
        print(f"  最大归一化残差: {result['max_residual']:.4f} "
              f"(阈值: {self.residual_threshold})")
        print(f"  残差超限节点数: {len(result['suspect_buses'])}")
        print(f"  区间越界节点数: {result['interval_violations']}")
        print(f"  攻击判定: {'⚠️  检测到攻击!' if result['is_attacked'] else '✅ 系统正常'}")

        if result['is_attacked']:
            suspect = result['suspect_fake_line']
            fb, tb = self.ieee33.line_endpoints[suspect]
            print(f"  疑似伪造攻击支路: 支路 {suspect} (节点{fb}-{tb})")
            print(f"    该支路残差: {result['line_residuals'][suspect]:.4f}")

        print("=" * 60)
