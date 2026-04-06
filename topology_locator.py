"""
=============================================================================
topology_locator.py — 模块4: 攻击支路精确定位
=============================================================================
本模块是系统的核心创新点。

问题描述:
  DGFN 在面对被篡改的量测数据时，输出的"表观拓扑"往往呈现大面积畸变——
  例如攻击支路 6-7 时，节点 7~18 的整个子树都会被错误判定为断开（如宋学文
  论文图 3-7 所示）。我们需要从这片大面积畸变中精确逆推出真正的物理攻击支路。

核心算法: 辐射状配电网边界搜索定位法
  
  关键物理洞察:
  在辐射状配电网中，攻击一条支路 l_A 会导致其下游整个子树与主网断开。
  因此 DGFN 输出的错误区域是一个连通子树，而子树的"根边"就是 l_A。

  算法步骤:
  1. 差异集提取: 对比标准拓扑 T_ref 与 DGFN 输出 T_dgfn
  2. 异常区域识别: 在 T_ref 上找到所有被 DGFN 错误标记为断开的支路
  3. 边界搜索: 从松弛节点 (Bus 0) 出发做 BFS，找到第一条"断裂边"
     (在 T_ref 中存在但在 T_dgfn 中消失的边)
  4. 多源验证: 结合 LODF 影响因子、归一化残差等信息交叉验证
  5. 置信度评分: 对候选支路进行综合打分排序

  准确率保障:
  - 辐射状网络的树形结构保证了"根边唯一性"
  - BFS 从松弛节点出发保证搜索方向正确
  - 多源信息交叉验证消除歧义
=============================================================================
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional
from ieee33_model import IEEE33Model
import logging

logger = logging.getLogger(__name__)


class TopologyLocator:
    """
    攻击支路精确定位器

    通过对比"标准 IEEE33 拓扑"与"DGFN 识别的畸变拓扑"，
    利用辐射状配电网的树形结构特性，精确定位真正的物理攻击支路。
    """

    def __init__(self, ieee33: IEEE33Model):
        self.ieee33 = ieee33
        self.n_line = ieee33.n_line
        self.n_bus = ieee33.n_bus

    def build_graph_from_topo(self, topo_vector: np.ndarray) -> nx.Graph:
        """
        根据拓扑向量构建 NetworkX 图

        Args:
            topo_vector: (n_line,) 拓扑向量，1=闭合 0=断开

        Returns:
            NetworkX 无向图
        """
        G = nx.Graph()
        G.add_nodes_from(range(self.n_bus))
        for idx in range(self.n_line):
            if topo_vector[idx] > 0.5:
                fb, tb = self.ieee33.line_endpoints[idx]
                G.add_edge(fb, tb, line_idx=idx)
        return G

    def extract_difference_set(self, topo_ref: np.ndarray,
                                topo_dgfn: np.ndarray) -> Dict:
        """
        步骤1: 差异集提取

        找出标准拓扑与 DGFN 输出之间的所有差异支路。

        Args:
            topo_ref:  (n_line,) 标准拓扑（全1）
            topo_dgfn: (n_line,) DGFN 识别的拓扑

        Returns:
            字典包含:
                missing_lines: 在标准拓扑中存在但被 DGFN 标记为断开的支路
                extra_lines: 在标准拓扑中不存在但被 DGFN 标记为存在的支路
                n_diff: 总差异数
        """
        # 标准拓扑中存在(=1)但 DGFN 标记为断开(=0)的支路
        missing_lines = []
        for idx in range(self.n_line):
            if topo_ref[idx] > 0.5 and topo_dgfn[idx] < 0.5:
                missing_lines.append(idx)

        # DGFN 额外标记为存在的支路（对于 IEEE33 标准辐射状基本不会出现）
        extra_lines = []
        for idx in range(self.n_line):
            if topo_ref[idx] < 0.5 and topo_dgfn[idx] > 0.5:
                extra_lines.append(idx)

        return {
            'missing_lines': missing_lines,
            'extra_lines': extra_lines,
            'n_diff': len(missing_lines) + len(extra_lines),
        }

    def find_boundary_line_bfs(self, topo_ref: np.ndarray,
                                missing_lines: List[int]) -> List[int]:
        """
        步骤2-3: BFS 边界搜索

        从松弛节点 (Bus 0) 出发，在标准拓扑图上做 BFS。
        当遇到一条边属于 missing_lines 时，该边就是"断裂边界"。

        关键物理洞察:
        在辐射状（树形）配电网中，从根节点到任何叶节点只有唯一路径。
        因此，被攻击的支路一定是 BFS 树上第一条"断裂"的边——
        后续的所有"断裂"边都是这条边断开后的连锁效应。

        Args:
            topo_ref: 标准拓扑
            missing_lines: 缺失的支路列表

        Returns:
            boundary_lines: 边界支路列表（按 BFS 深度排序，第一个最可能是攻击支路）
        """
        if not missing_lines:
            return []

        missing_set = set(missing_lines)

        # 构建标准拓扑图
        G_ref = self.build_graph_from_topo(topo_ref)

        # 构建支路索引查找表
        edge_to_line = {}
        for idx in range(self.n_line):
            fb, tb = self.ieee33.line_endpoints[idx]
            edge_to_line[(fb, tb)] = idx
            edge_to_line[(tb, fb)] = idx

        # BFS 从松弛节点出发
        visited = {0}
        queue = [0]
        boundary_lines = []
        boundary_depth = {}  # 记录每条边界支路的 BFS 深度

        depth = 0
        while queue:
            next_queue = []
            for node in queue:
                for neighbor in G_ref.neighbors(node):
                    if neighbor in visited:
                        continue

                    edge_key = (node, neighbor)
                    line_idx = edge_to_line.get(edge_key, -1)

                    if line_idx in missing_set:
                        # 找到断裂边界！
                        if line_idx not in boundary_depth:
                            boundary_lines.append(line_idx)
                            boundary_depth[line_idx] = depth
                        # 不继续往下搜索（下游全是连锁断裂）
                        continue

                    visited.add(neighbor)
                    next_queue.append(neighbor)

            queue = next_queue
            depth += 1

        return boundary_lines

    def compute_candidate_scores(self, boundary_lines: List[int],
                                  missing_lines: List[int],
                                  impact_factors: np.ndarray = None,
                                  line_residuals: np.ndarray = None
                                  ) -> List[Tuple[int, float, Dict]]:
        """
        步骤4-5: 候选支路评分

        对每条边界支路进行综合打分:
          - BFS 深度分 (越浅越可能是真实攻击)
          - 下游覆盖分 (断开后能解释越多 missing_lines 得分越高)
          - LODF 影响因子分 (可选)
          - 残差分 (可选，但注意伪造支路的残差会更高)

        Args:
            boundary_lines: BFS 搜索到的边界支路
            missing_lines: 所有缺失的支路
            impact_factors: LODF 影响因子（可选）
            line_residuals: 支路归一化残差（可选）

        Returns:
            候选列表: [(line_idx, total_score, detail_dict), ...]
            按总分从高到低排序
        """
        if not boundary_lines:
            return []

        missing_set = set(missing_lines)
        candidates = []

        # 标准拓扑
        topo_ref = self.ieee33.build_topo_vector()
        G_ref = self.build_graph_from_topo(topo_ref)

        # 支路索引查找表
        edge_to_line = {}
        for idx in range(self.n_line):
            fb, tb = self.ieee33.line_endpoints[idx]
            edge_to_line[(fb, tb)] = idx
            edge_to_line[(tb, fb)] = idx

        for rank, line_idx in enumerate(boundary_lines):
            fb, tb = self.ieee33.line_endpoints[line_idx]
            detail = {}

            # ── 评分项1: BFS 深度分（越靠前分越高）──
            depth_score = 1.0 / (1.0 + rank)
            detail['depth_rank'] = rank
            detail['depth_score'] = depth_score

            # ── 评分项2: 下游覆盖分 ──
            # 模拟断开该支路后，计算有多少 missing_lines 在其下游
            G_test = G_ref.copy()
            G_test.remove_edge(fb, tb)

            # 找到与松弛节点断开的节点
            if nx.has_path(G_test, 0, fb):
                downstream_root = tb
            else:
                downstream_root = fb

            # 下游节点集合
            downstream_component = nx.node_connected_component(G_test, downstream_root)
            downstream_nodes = set(downstream_component)

            # 统计下游的 missing_lines 数量
            covered = 0
            for ml in missing_lines:
                ml_fb, ml_tb = self.ieee33.line_endpoints[ml]
                if ml_fb in downstream_nodes or ml_tb in downstream_nodes:
                    covered += 1

            coverage_ratio = covered / max(len(missing_lines), 1)
            detail['downstream_nodes'] = len(downstream_nodes)
            detail['covered_missing'] = covered
            detail['coverage_ratio'] = coverage_ratio

            # ── 评分项3: LODF 影响因子分（可选）──
            lodf_score = 0.0
            if impact_factors is not None and not np.isnan(impact_factors[line_idx]):
                # 归一化到 [0, 1]
                valid_impacts = impact_factors[~np.isnan(impact_factors)]
                if len(valid_impacts) > 0:
                    max_impact = np.max(valid_impacts) + 1e-10
                    lodf_score = impact_factors[line_idx] / max_impact
            detail['lodf_score'] = lodf_score

            # ── 评分项4: 残差分（注意：伪造支路残差高，真实攻击支路残差可能不高）──
            residual_score = 0.0
            if line_residuals is not None:
                # 真实攻击支路的残差不应该是最高的（最高的是伪造支路）
                # 因此我们给"残差适中"的支路更高分
                max_res = np.max(line_residuals) + 1e-10
                normalized_res = line_residuals[line_idx] / max_res
                # 钟形评分：残差过高（伪造）或过低（无关）都扣分
                residual_score = np.exp(-2.0 * (normalized_res - 0.3) ** 2)
            detail['residual_score'] = residual_score

            # ── 综合评分 ──
            total_score = (
                0.35 * depth_score +      # BFS 深度最重要
                0.35 * coverage_ratio +    # 下游覆盖同样重要
                0.15 * lodf_score +        # LODF 辅助
                0.15 * residual_score      # 残差辅助
            )

            detail['total_score'] = total_score
            candidates.append((line_idx, total_score, detail))

        # 按总分从高到低排序
        candidates.sort(key=lambda x: -x[1])
        return candidates

    def locate_attack_line(self, topo_ref: np.ndarray,
                            topo_dgfn: np.ndarray,
                            impact_factors: np.ndarray = None,
                            line_residuals: np.ndarray = None
                            ) -> Dict:
        """
        完整的攻击支路定位流程

        Args:
            topo_ref:  标准拓扑向量
            topo_dgfn: DGFN 识别的拓扑向量
            impact_factors: LODF 影响因子（可选）
            line_residuals: 支路归一化残差（可选）

        Returns:
            定位结果字典
        """
        # 步骤1: 差异集提取
        diff = self.extract_difference_set(topo_ref, topo_dgfn)

        if diff['n_diff'] == 0:
            return {
                'located': False,
                'reason': '拓扑无差异，未检测到攻击',
                'predicted_line': -1,
                'candidates': [],
                'diff': diff,
            }

        # 步骤2-3: BFS 边界搜索
        boundary_lines = self.find_boundary_line_bfs(topo_ref, diff['missing_lines'])

        if not boundary_lines:
            return {
                'located': False,
                'reason': 'BFS 未找到边界支路',
                'predicted_line': -1,
                'candidates': [],
                'diff': diff,
            }

        # 步骤4-5: 候选评分
        candidates = self.compute_candidate_scores(
            boundary_lines, diff['missing_lines'],
            impact_factors, line_residuals
        )

        # 最终定位结果
        best_line = candidates[0][0]
        best_score = candidates[0][1]

        return {
            'located': True,
            'predicted_line': best_line,
            'predicted_score': best_score,
            'candidates': candidates,
            'diff': diff,
            'boundary_lines': boundary_lines,
        }

    def print_localization_report(self, result: Dict, true_l_A: int = None):
        """打印定位报告"""
        print("\n" + "=" * 60)
        print("  模块4: 攻击支路精确定位报告")
        print("=" * 60)

        diff = result['diff']
        print(f"  拓扑差异支路数: {diff['n_diff']}")
        if diff['missing_lines']:
            descs = [self.ieee33.get_line_description(l) for l in diff['missing_lines'][:10]]
            print(f"  DGFN 标记断开的支路 (前10):")
            for d in descs:
                print(f"    - {d}")

        if not result['located']:
            print(f"  定位失败: {result['reason']}")
            print("=" * 60)
            return

        print(f"\n  候选攻击支路排名:")
        for rank, (line_idx, score, detail) in enumerate(result['candidates'][:5]):
            fb, tb = self.ieee33.line_endpoints[line_idx]
            marker = ""
            if true_l_A is not None and line_idx == true_l_A:
                marker = " ✅ [真实攻击支路]"
            print(f"    #{rank+1}: 支路 {line_idx} (节点{fb}-{tb}) "
                  f"| 总分={score:.4f}"
                  f" | 深度={detail['depth_rank']}"
                  f" | 覆盖={detail['coverage_ratio']:.2f}"
                  f" | LODF={detail['lodf_score']:.3f}"
                  f"{marker}")

        best = result['predicted_line']
        fb, tb = self.ieee33.line_endpoints[best]
        print(f"\n  🎯 最终定位: 支路 {best} (节点{fb}-{tb})")
        print(f"     置信度得分: {result['predicted_score']:.4f}")

        if true_l_A is not None:
            if best == true_l_A:
                print(f"     ✅ 定位正确! 与真实攻击支路一致")
            else:
                fb_t, tb_t = self.ieee33.line_endpoints[true_l_A]
                print(f"     ❌ 定位不一致。真实攻击支路: {true_l_A} (节点{fb_t}-{tb_t})")
                # 检查真实支路是否在候选列表中
                for rank, (l, s, d) in enumerate(result['candidates']):
                    if l == true_l_A:
                        print(f"     (真实支路在候选列表第 {rank+1} 位，得分 {s:.4f})")
                        break

        print("=" * 60)
