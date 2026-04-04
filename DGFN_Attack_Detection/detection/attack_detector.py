"""
=============================================================================
detection/attack_detector.py — 拓扑攻击联合检测模型（论文3.2节）
=============================================================================
实现:
    1. 量测雅可比矩阵构建
    2. 加权最小二乘状态估计
    3. 归一化残差检测（公式3-15, 3-16）
    4. 区间状态估计检测（公式3-17~3-20）
    5. 联合判定逻辑（公式3-21, 3-22）

检测模型:
    l_A = (x̂_i ∉ [x_i, x̄_i]) || (r^N_max > R)

当任一条件触发时，启动拓扑识别算法寻找被攻击支路
=============================================================================
"""

import numpy as np
from typing import Dict, List, Tuple, Optional

from attack.ieee33_network import IEEE33Network


class AttackDetector:
    """
    配电网拓扑攻击检测器

    联合使用归一化残差和区间状态估计两种方法:
    - 归一化残差: 检测伪造攻击产生的显著异常
    - 区间状态估计: 检测隐藏的真实攻击
    """

    def __init__(self, network: IEEE33Network, threshold_rN: float = 2.0):
        """
        参数:
            network: IEEE33节点网络对象
            threshold_rN: 归一化残差阈值（论文中设为3，此处适当降低以提高灵敏度）
        """
        self.net = network
        self.threshold_rN = threshold_rN

    def detect(self, base_result: Dict, attack_info: Dict,
               verbose: bool = True) -> Dict:
        """
        执行完整攻击检测流程

        参数:
            base_result: 攻击前的基态潮流结果
            attack_info: 攻击信息（来自TopologyAttacker.execute()）
            verbose: 是否打印详细信息

        返回:
            detection: 检测结果字典
        """
        tampered = attack_info['tampered']

        if verbose:
            print("  [检测] 步骤1: 构建量测模型...")

        # 步骤1: 构建量测雅可比矩阵
        H, z_calc, R, meas_info = self._build_measurement_jacobian(
            base_result['Vm'], base_result['Va'])
        sigma = np.sqrt(np.diag(R))

        # 构造篡改后的量测向量
        z_tampered = self._construct_tampered_measurements(tampered, meas_info)

        if verbose:
            print(f"    量测数: {len(z_calc)}, 状态变量数: {H.shape[1]}")

        # 步骤2: 使用篡改数据进行状态估计
        if verbose:
            print("  [检测] 步骤2: 基于篡改量测的状态估计...")
        x_est = self._weighted_least_squares(H, z_tampered, R)
        n_bus = self.net.n_bus
        Vm_est = x_est[n_bus - 1:]
        Va_est = np.zeros(n_bus)
        Va_est[1:] = x_est[:n_bus - 1]

        # 步骤3: 归一化残差检测
        if verbose:
            print(f"  [检测] 步骤3: 归一化残差检测 (阈值={self.threshold_rN})...")
        z_from_est = H @ x_est
        r_N, r_raw = self._compute_normalized_residuals(H, z_from_est, z_tampered, R)
        rN_max = np.max(r_N)
        rN_max_idx = int(np.argmax(r_N))
        rN_trigger = rN_max > self.threshold_rN

        if verbose:
            print(f"    最大归一化残差: {rN_max:.4f} (量测 {rN_max_idx})")
            print(f"    超过阈值: {rN_trigger}")

        # 步骤4: 区间状态估计
        if verbose:
            print("  [检测] 步骤4: 区间状态估计...")
        ise_result = self._interval_state_estimation(H, z_calc, sigma)
        violations = self._check_state_in_interval(x_est, ise_result)
        ise_trigger = violations['any_violation']

        if verbose:
            print(f"    电压幅值越界节点数: {len(violations['Vm_violations'])}")
            print(f"    区间触发: {ise_trigger}")

        # 步骤5: 联合判定
        attack_detected = rN_trigger or ise_trigger
        if verbose:
            print(f"  [检测] 步骤5: 联合判定 → 检测到攻击: {attack_detected}")

        # 步骤6: 识别伪造线路
        decoy_identified = None
        if attack_detected:
            if verbose:
                print("  [检测] 步骤6: 通过坏数据检测识别伪造线路...")
            decoy_identified = self._identify_decoy(H, z_from_est, z_tampered, R,
                                                      r_N, meas_info, verbose)
            if verbose and decoy_identified is not None:
                print(f"    识别的伪造线路: {decoy_identified} "
                      f"({self.net.branch_label(decoy_identified)})")

        return {
            'attack_detected': attack_detected,
            'rN_trigger': rN_trigger,
            'ise_trigger': ise_trigger,
            'rN_max': rN_max,
            'rN_max_idx': rN_max_idx,
            'r_N': r_N,
            'Vm_est': Vm_est,
            'Va_est': Va_est,
            'interval_lo': ise_result['x_lo'],
            'interval_hi': ise_result['x_hi'],
            'violations': violations,
            'decoy_identified': decoy_identified,
            'meas_info': meas_info,
        }

    # =========================================================================
    # 量测雅可比矩阵
    # =========================================================================

    def _build_measurement_jacobian(self, Vm, Va):
        """
        构建量测雅可比矩阵 H

        量测包含: 节点注入功率 (Pi, Qi), 电压幅值 (Vm)
        状态向量: [θ_2,...,θ_n, Vm_1,...,Vm_n]
        """
        n_bus = self.net.n_bus
        Y = self.net.build_admittance_matrix()
        G, B = Y.real, Y.imag

        n_state = 2 * n_bus - 1
        H_rows = []
        z_vals = []
        sigma_vals = []
        meas_info = []

        # --- 节点功率注入量测 ---
        for i in range(n_bus):
            # P_i 量测
            P_i = 0.0
            dP_dtheta = np.zeros(n_bus - 1)
            dP_dVm = np.zeros(n_bus)

            for j in range(n_bus):
                theta_ij = Va[i] - Va[j]
                P_i += Vm[i] * Vm[j] * (G[i, j] * np.cos(theta_ij)
                                          + B[i, j] * np.sin(theta_ij))
                if j != 0:
                    j_idx = j - 1
                    if i == j:
                        for k in range(n_bus):
                            if k != i:
                                dP_dtheta[j_idx] += Vm[i] * Vm[k] * (
                                    -G[i, k] * np.sin(Va[i] - Va[k])
                                    + B[i, k] * np.cos(Va[i] - Va[k]))
                    else:
                        dP_dtheta[j_idx] = Vm[i] * Vm[j] * (
                            G[i, j] * np.sin(theta_ij) - B[i, j] * np.cos(theta_ij))

                if i == j:
                    dP_dVm[j] = 2 * Vm[i] * G[i, i]
                    for k in range(n_bus):
                        if k != i:
                            dP_dVm[j] += Vm[k] * (G[i, k] * np.cos(Va[i] - Va[k])
                                                    + B[i, k] * np.sin(Va[i] - Va[k]))
                else:
                    dP_dVm[j] = Vm[i] * (G[i, j] * np.cos(Va[i] - Va[j])
                                           + B[i, j] * np.sin(Va[i] - Va[j]))

            H_rows.append(np.concatenate([dP_dtheta, dP_dVm]))
            z_vals.append(P_i)
            sigma_vals.append(0.02)
            meas_info.append(('Pi', i))

            # Q_i 量测
            Q_i = 0.0
            dQ_dtheta = np.zeros(n_bus - 1)
            dQ_dVm = np.zeros(n_bus)

            for j in range(n_bus):
                theta_ij = Va[i] - Va[j]
                Q_i += Vm[i] * Vm[j] * (G[i, j] * np.sin(theta_ij)
                                          - B[i, j] * np.cos(theta_ij))
                if j != 0:
                    j_idx = j - 1
                    if i == j:
                        for k in range(n_bus):
                            if k != i:
                                dQ_dtheta[j_idx] += Vm[i] * Vm[k] * (
                                    G[i, k] * np.cos(Va[i] - Va[k])
                                    + B[i, k] * np.sin(Va[i] - Va[k]))
                    else:
                        dQ_dtheta[j_idx] = Vm[i] * Vm[j] * (
                            -G[i, j] * np.cos(theta_ij) - B[i, j] * np.sin(theta_ij))

                if i == j:
                    dQ_dVm[j] = -2 * Vm[i] * B[i, i]
                    for k in range(n_bus):
                        if k != i:
                            dQ_dVm[j] += Vm[k] * (G[i, k] * np.sin(Va[i] - Va[k])
                                                    - B[i, k] * np.cos(Va[i] - Va[k]))
                else:
                    dQ_dVm[j] = Vm[i] * (G[i, j] * np.sin(Va[i] - Va[j])
                                           - B[i, j] * np.cos(Va[i] - Va[j]))

            H_rows.append(np.concatenate([dQ_dtheta, dQ_dVm]))
            z_vals.append(Q_i)
            sigma_vals.append(0.02)
            meas_info.append(('Qi', i))

        # --- 电压幅值量测 ---
        for i in range(n_bus):
            h_row = np.zeros(n_state)
            h_row[n_bus - 1 + i] = 1.0
            H_rows.append(h_row)
            z_vals.append(Vm[i])
            sigma_vals.append(0.0001)
            meas_info.append(('Vm', i))

        H = np.array(H_rows)
        z = np.array(z_vals)
        sigma = np.array(sigma_vals)
        R = np.diag(sigma ** 2)

        return H, z, R, meas_info

    def _construct_tampered_measurements(self, tampered: Dict,
                                          meas_info: List) -> np.ndarray:
        """从篡改状态构造量测向量"""
        n_bus = self.net.n_bus
        Y = self.net.build_admittance_matrix()
        G, B = Y.real, Y.imag
        Vm, Va = tampered['Vm'], tampered['Va']

        z_tampered = np.zeros(len(meas_info))
        for idx, (mtype, midx) in enumerate(meas_info):
            if mtype == 'Pi':
                i = midx
                P = sum(Vm[i] * Vm[j] * (G[i, j] * np.cos(Va[i] - Va[j])
                        + B[i, j] * np.sin(Va[i] - Va[j])) for j in range(n_bus))
                z_tampered[idx] = P
            elif mtype == 'Qi':
                i = midx
                Q = sum(Vm[i] * Vm[j] * (G[i, j] * np.sin(Va[i] - Va[j])
                        - B[i, j] * np.cos(Va[i] - Va[j])) for j in range(n_bus))
                z_tampered[idx] = Q
            elif mtype == 'Vm':
                z_tampered[idx] = Vm[midx]
        return z_tampered

    # =========================================================================
    # 状态估计与残差计算
    # =========================================================================

    def _weighted_least_squares(self, H, z, R):
        """加权最小二乘: x = (H^T R^{-1} H)^{-1} H^T R^{-1} z"""
        R_inv = np.diag(1.0 / np.diag(R))
        G_mat = H.T @ R_inv @ H
        try:
            x = np.linalg.solve(G_mat, H.T @ R_inv @ z)
        except np.linalg.LinAlgError:
            x = np.linalg.lstsq(H, z, rcond=None)[0]
        return x

    def _compute_normalized_residuals(self, H, z_calc, z_meas, R):
        """
        归一化残差计算（公式3-15, 3-16）
        r = z̄ - h(x)
        r^N = |r| / √diag(S·R)
        S = I - H(H^T R^{-1} H)^{-1} H^T R^{-1}
        """
        r = z_meas - z_calc
        R_inv = np.diag(1.0 / np.diag(R))
        try:
            G_inv = np.linalg.inv(H.T @ R_inv @ H)
            S = np.eye(len(r)) - H @ G_inv @ H.T @ R_inv
        except np.linalg.LinAlgError:
            G_inv = np.linalg.pinv(H.T @ R_inv @ H)
            S = np.eye(len(r)) - H @ G_inv @ H.T @ R_inv

        SR = S @ R
        diag_SR = np.abs(np.diag(SR))
        diag_SR[diag_SR < 1e-15] = 1e-15

        r_N = np.abs(r) / np.sqrt(diag_SR)
        return r_N, r

    # =========================================================================
    # 区间状态估计（3.2.1节）
    # =========================================================================

    def _interval_state_estimation(self, H, z, sigma, n_sigma=3):
        """
        区间状态估计 (公式3-17~3-20)
        1. IGE法获取初始区间
        2. Krawczyk迭代精化
        """
        n_state = H.shape[1]

        # 构建区间量测 [z_m - 3σ, z_m + 3σ]
        z_lo = z - n_sigma * sigma
        z_hi = z + n_sigma * sigma

        # IGE法: 求解初始区间
        H_T_H = H.T @ H
        try:
            x_center = np.linalg.solve(H_T_H, H.T @ ((z_lo + z_hi) / 2))
        except np.linalg.LinAlgError:
            x_center = np.linalg.lstsq(H, (z_lo + z_hi) / 2, rcond=None)[0]

        try:
            cov = np.linalg.inv(H_T_H)
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(H_T_H)

        z_rad = (z_hi - z_lo) / 2
        x_rad = np.abs(cov @ H.T) @ z_rad

        # 物理约束裁剪
        half = n_state // 2
        x_rad[:half] = np.minimum(x_rad[:half], 0.15)   # 角度上限
        x_rad[half:] = np.minimum(x_rad[half:], 0.05)   # 幅值上限

        x_lo_state = x_center - x_rad
        x_hi_state = x_center + x_rad

        # Krawczyk迭代精化
        A = H_T_H
        try:
            C = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            C = np.linalg.pinv(A)

        z_mid = (z_lo + z_hi) / 2
        b_mid = H.T @ z_mid
        b_rad = np.abs(H.T) @ z_rad
        CA_I = C @ A - np.eye(n_state)

        for _ in range(50):
            old_lo = x_lo_state.copy()
            old_hi = x_hi_state.copy()

            Cb_lo = np.minimum(C @ (b_mid - b_rad), C @ (b_mid + b_rad))
            Cb_hi = np.maximum(C @ (b_mid - b_rad), C @ (b_mid + b_rad))

            CAI_x_lo = np.zeros(n_state)
            CAI_x_hi = np.zeros(n_state)
            for i in range(n_state):
                prods = np.array([CA_I[i, :] * x_lo_state, CA_I[i, :] * x_hi_state])
                CAI_x_lo[i] = np.sum(np.minimum(prods[0], prods[1]))
                CAI_x_hi[i] = np.sum(np.maximum(prods[0], prods[1]))

            new_lo = Cb_lo - CAI_x_hi
            new_hi = Cb_hi - CAI_x_lo

            # 交集
            x_lo_state = np.maximum(x_lo_state, new_lo)
            x_hi_state = np.minimum(x_hi_state, new_hi)

            if np.max(np.abs(x_hi_state - old_hi) + np.abs(x_lo_state - old_lo)) < 1e-10:
                break

        # 电压幅值物理约束
        x_lo_state[half:] = np.maximum(x_lo_state[half:], 0.85)
        x_hi_state[half:] = np.minimum(x_hi_state[half:], 1.10)

        return {'x_lo': x_lo_state, 'x_hi': x_hi_state}

    def _check_state_in_interval(self, x_est, ise_result):
        """检查状态估计结果是否在区间内"""
        x_lo = ise_result['x_lo']
        x_hi = ise_result['x_hi']
        n_bus = self.net.n_bus
        n_angles = n_bus - 1

        Vm_lo = x_lo[n_angles:]
        Vm_hi = x_hi[n_angles:]
        Vm_est = x_est[n_angles:]

        Vm_violations = []
        for i in range(n_bus):
            if Vm_est[i] < Vm_lo[i] or Vm_est[i] > Vm_hi[i]:
                Vm_violations.append((i, Vm_est[i], Vm_lo[i], Vm_hi[i]))

        return {
            'any_violation': len(Vm_violations) > 0,
            'Vm_violations': Vm_violations,
        }

    # =========================================================================
    # 伪造线路识别
    # =========================================================================

    def _identify_decoy(self, H, z_from_est, z_tampered, R,
                         r_N, meas_info, verbose):
        """
        通过坏数据检测识别伪造攻击线路

        论文3.1.4节: 伪造线路会产生最显著的归一化残差
        """
        branch = self.net.branch
        n_branch = self.net.n_branch

        # 找出超过阈值的量测
        flagged = [(idx, meas_info[idx]) for idx in range(len(r_N))
                    if r_N[idx] > self.threshold_rN]

        if not flagged:
            return None

        # 映射到支路，计算每条支路的累计得分
        branch_scores = {}
        for idx, (mtype, midx) in flagged:
            if mtype in ('Pi', 'Qi'):
                for k in range(n_branch):
                    i_k = int(branch[k, 0]) - 1
                    j_k = int(branch[k, 1]) - 1
                    if midx in (i_k, j_k):
                        branch_scores[k] = branch_scores.get(k, 0) + r_N[idx]
            elif mtype == 'Vm':
                for k in range(n_branch):
                    i_k = int(branch[k, 0]) - 1
                    j_k = int(branch[k, 1]) - 1
                    if midx in (i_k, j_k):
                        branch_scores[k] = branch_scores.get(k, 0) + r_N[idx]

        if not branch_scores:
            return None

        ranked = sorted(branch_scores.items(), key=lambda x: -x[1])
        return ranked[0][0]
