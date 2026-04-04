"""
=============================================================================
analysis/comprehensive_analyzer.py — 综合分析模块（模块4）
=============================================================================
核心职责:
    综合利用攻击检测结果和DGFN拓扑辨识结果，精确定位被攻击的支路。

分析逻辑（对应论文图3-7的综合判断过程）:

    1. 伪造攻击线路排除（由检测模块完成）
    2. DGFN拓扑辨识得到篡改数据对应的"错误拓扑"
    3. 差异分析: 将辨识出的错误拓扑与标准IEEE33拓扑对比
    4. 边界支路定位: 在标准拓扑中，所有差异支路构成一个"异常区域"，
       连接"正常区域"和"异常区域"的分界支路即为攻击支路
    5. 状态估计辅助验证: 用ISE越界信息确认攻击区域范围
=============================================================================
"""

import numpy as np
from collections import deque
from typing import Dict, List, Set, Tuple, Optional

from attack.ieee33_network import IEEE33Network
from dgfn_topo.identifier import ALL_LINE_NAMES, LINE_ENDPOINTS, N_ALL_LINES, N_BUSES


class ComprehensiveAnalyzer:
    """综合分析器: 融合检测结果和DGFN辨识结果，定位被攻击支路"""

    def __init__(self, network: IEEE33Network):
        self.net = network
        self.standard_topo = np.zeros(N_ALL_LINES, dtype=np.float32)
        self.standard_topo[:32] = 1.0  # 32条常闭支路默认闭合

    def analyze(self, detection_result, dgfn_result, attack_info, verbose=True):
        if verbose:
            print("\n" + "=" * 60)
            print("综合分析模块 — 攻击支路定位")
            print("=" * 60)

        identified_topo = dgfn_result['topo_vector']

        # 步骤1: 差异分析
        diff = self._find_topo_differences(identified_topo)
        if verbose:
            n_diff = len(diff['should_be_on_but_off'])
            print(f"\n[步骤1] 拓扑差异: 标准闭合但辨识断开的支路 {n_diff} 条")
            for idx in diff['should_be_on_but_off']:
                print(f"    {ALL_LINE_NAMES[idx]} {LINE_ENDPOINTS[ALL_LINE_NAMES[idx]]}")

        # 步骤2: 排除伪造线路
        decoy = detection_result.get('decoy_identified', None)
        if verbose and decoy is not None:
            print(f"\n[步骤2] 排除伪造线路: 支路{decoy} ({self.net.branch_label(decoy)})")

        # 步骤3: 边界支路定位
        if verbose:
            print(f"\n[步骤3] 边界支路定位...")
        candidates = self._locate_boundary(diff, decoy)
        if verbose:
            for c in candidates[:5]:
                print(f"    支路{c['branch_idx']} ({c['label']}) "
                      f"得分={c['score']:.4f} — {c['reason']}")

        # 步骤4: ISE辅助验证
        candidates = self._ise_refinement(candidates, detection_result)

        # 步骤5: 最终判定
        candidates.sort(key=lambda x: -x['score'])
        final = candidates[0] if candidates else None
        true_l_A = attack_info.get('l_A', -1)

        if verbose:
            print(f"\n[步骤5] 最终判定:")
            print("-" * 40)
            if final:
                ok = final['branch_idx'] == true_l_A
                print(f"  ★ 辨识攻击支路: {final['branch_idx']} ({final['label']})")
                print(f"    置信度: {final['score']:.4f}")
                print(f"    理由: {final['reason']}")
                print(f"    真实攻击支路: {true_l_A} ({self.net.branch_label(true_l_A)})")
                print(f"    正确: {'✓' if ok else '✗'}")
            else:
                print("  未能定位攻击支路")
            print("-" * 40)

        return {
            'identified_attack_branch': final['branch_idx'] if final else -1,
            'identified_label': final['label'] if final else '',
            'confidence_score': final['score'] if final else 0.0,
            'reason': final['reason'] if final else '',
            'all_candidates': candidates,
            'topo_differences': diff,
            'true_attack_branch': true_l_A,
            'is_correct': (final['branch_idx'] == true_l_A) if final else False,
            'decoy_identified': decoy,
            'identified_topo': identified_topo,
            'standard_topo': self.standard_topo,
        }

    def _find_topo_differences(self, identified_topo):
        on_but_off, off_but_on = [], []
        for idx in range(N_ALL_LINES):
            if self.standard_topo[idx] > 0.5 and identified_topo[idx] < 0.5:
                on_but_off.append(idx)
            elif self.standard_topo[idx] < 0.5 and identified_topo[idx] > 0.5:
                off_but_on.append(idx)
        return {'should_be_on_but_off': on_but_off,
                'should_be_off_but_on': off_but_on,
                'all_diff': on_but_off + off_but_on}

    def _locate_boundary(self, diff, decoy):
        """
        核心算法: 定位正常区域与异常区域的边界支路

        逻辑:
        1. 收集差异支路端点 → 异常节点集
        2. 找到标准拓扑中 一端正常一端异常 的支路 → 边界支路
        3. 对边界支路按"断开后下游节点覆盖异常区域"的比例打分
        """
        diff_32 = [idx for idx in diff['should_be_on_but_off'] if idx < 32]
        if not diff_32:
            return []

        # 异常节点: 差异支路端点中距松弛节点更远的一侧
        distances = self._distances_to_slack()
        abnormal = self._extract_abnormal_nodes(diff_32, distances)
        normal = set(range(self.net.n_bus)) - abnormal
        normal.add(0)
        abnormal.discard(0)

        # 寻找边界支路
        boundary = []
        for k in range(self.net.n_branch):
            if decoy is not None and k == decoy:
                continue
            i = int(self.net.branch[k, 0]) - 1
            j = int(self.net.branch[k, 1]) - 1
            if (i in normal and j in abnormal) or (j in normal and i in abnormal):
                downstream = self._downstream_of(k)
                overlap = downstream & abnormal
                coverage = len(overlap) / max(len(abnormal), 1)
                boundary.append({
                    'branch_idx': k,
                    'label': self.net.branch_label(k),
                    'score': 0.8 + coverage,
                    'reason': (f'边界支路: 下游覆盖 '
                               f'{len(overlap)}/{len(abnormal)} 个异常节点'),
                })

        if boundary:
            return boundary

        # 降级: 距离排序
        cands = []
        for idx in diff_32:
            if decoy is not None and idx == decoy:
                continue
            i = int(self.net.branch[idx, 0]) - 1
            j = int(self.net.branch[idx, 1]) - 1
            d = min(distances.get(i, 999), distances.get(j, 999))
            cands.append({
                'branch_idx': idx,
                'label': self.net.branch_label(idx),
                'score': 1.0 / (d + 1),
                'reason': f'距离排序: 到电源距离={d}',
            })
        return cands

    def _extract_abnormal_nodes(self, diff_32, distances):
        """从差异支路中提取异常节点（离松弛节点较远侧）"""
        all_nodes = set()
        for idx in diff_32:
            i = int(self.net.branch[idx, 0]) - 1
            j = int(self.net.branch[idx, 1]) - 1
            all_nodes.add(i)
            all_nodes.add(j)
        if not all_nodes:
            return set()

        closest = min(all_nodes, key=lambda n: distances.get(n, 999))
        closest_d = distances.get(closest, 999)
        abnormal = set()
        for n in all_nodes:
            if distances.get(n, 999) > closest_d:
                abnormal.add(n)
        if not abnormal:
            for n in all_nodes:
                if n != 0 and distances.get(n, 999) >= closest_d:
                    abnormal.add(n)
        return abnormal

    def _ise_refinement(self, candidates, detection_result):
        """ISE越界信息辅助加分"""
        viol = detection_result.get('violations', {}).get('Vm_violations', [])
        if not viol or not candidates:
            return candidates
        violated = set(v[0] for v in viol)
        for c in candidates:
            ds = self._downstream_of(c['branch_idx'])
            overlap = ds & violated
            if overlap:
                c['score'] += len(overlap) / max(len(violated), 1) * 0.5
                c['reason'] += f'; ISE验证+{len(overlap)}节点越界'
        return candidates

    # ── 工具 ──
    def _distances_to_slack(self):
        adj = {i: [] for i in range(self.net.n_bus)}
        for k in range(self.net.n_branch):
            if self.net.branch[k, 10] == 1:
                i = int(self.net.branch[k, 0]) - 1
                j = int(self.net.branch[k, 1]) - 1
                adj[i].append(j)
                adj[j].append(i)
        dist = {0: 0}
        q = deque([(0, 0)])
        while q:
            n, d = q.popleft()
            for nb in adj[n]:
                if nb not in dist:
                    dist[nb] = d + 1
                    q.append((nb, d + 1))
        return dist

    def _downstream_of(self, branch_idx):
        adj = {i: [] for i in range(self.net.n_bus)}
        for k in range(self.net.n_branch):
            if k == branch_idx or self.net.branch[k, 10] == 0:
                continue
            i = int(self.net.branch[k, 0]) - 1
            j = int(self.net.branch[k, 1]) - 1
            adj[i].append(j)
            adj[j].append(i)
        conn = set()
        q = deque([0])
        conn.add(0)
        while q:
            n = q.popleft()
            for nb in adj[n]:
                if nb not in conn:
                    conn.add(nb)
                    q.append(nb)
        return set(range(self.net.n_bus)) - conn
