"""
=============================================================================
visualization.py — 模块5: IEEE33 配电网可视化
=============================================================================
功能:
  1. 绘制标准 IEEE33 单线图（带节点坐标布局）
  2. 绘制攻击后 DGFN 识别的畸变拓扑（高亮异常区域）
  3. 对比图: 标准拓扑 vs 畸变拓扑
  4. 高亮攻击支路、伪造支路与定位结果
=============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from typing import Dict, List, Optional, Tuple
from ieee33_model import IEEE33Model

# 中文字体支持（降级到英文避免字体问题）
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


# IEEE33 标准节点坐标布局
IEEE33_POS = {
    0: (0, 0),
    1: (1.5, 0), 2: (3, 0), 3: (4.5, 0), 4: (6, 0), 5: (7.5, 0),
    6: (9, 0), 7: (10.5, 0), 8: (12, 0), 9: (13.5, 0), 10: (15, 0),
    11: (16.5, 0), 12: (18, 0), 13: (19.5, 0), 14: (21, 0), 15: (22.5, 0),
    16: (24, 0), 17: (25.5, 0),
    18: (3, 2), 19: (4.5, 2), 20: (6, 2), 21: (7.5, 2),
    22: (4.5, -2), 23: (6, -2), 24: (7.5, -2),
    25: (9, -2), 26: (10.5, -2), 27: (12, -2), 28: (13.5, -2),
    29: (15, -2), 30: (16.5, -2), 31: (18, -2), 32: (19.5, -2),
}


class NetworkVisualizer:
    """IEEE33 配电网可视化工具"""

    def __init__(self, ieee33: IEEE33Model):
        self.ieee33 = ieee33
        self.pos = IEEE33_POS

    def _build_edge_list(self, topo_vector: np.ndarray) -> List[Tuple[int, int]]:
        """根据拓扑向量构建边列表"""
        edges = []
        for idx in range(self.ieee33.n_line):
            if topo_vector[idx] > 0.5:
                fb, tb = self.ieee33.line_endpoints[idx]
                edges.append((fb, tb))
        return edges

    def _get_line_from_edge(self, u: int, v: int) -> int:
        """从节点对找到支路索引"""
        for idx in range(self.ieee33.n_line):
            fb, tb = self.ieee33.line_endpoints[idx]
            if (fb == u and tb == v) or (fb == v and tb == u):
                return idx
        return -1

    def draw_network(self, ax: plt.Axes, topo_vector: np.ndarray,
                     title: str = "IEEE 33-Bus",
                     highlight_lines: Dict[int, str] = None,
                     highlight_nodes: Dict[int, str] = None,
                     disconnected_lines: List[int] = None):
        """
        绘制配电网单线图

        Args:
            ax: Matplotlib Axes
            topo_vector: 拓扑向量
            title: 图标题
            highlight_lines: {line_idx: color} 高亮的支路
            highlight_nodes: {node_idx: color} 高亮的节点
            disconnected_lines: 被标记为断开的支路（虚线绘制）
        """
        if highlight_lines is None:
            highlight_lines = {}
        if highlight_nodes is None:
            highlight_nodes = {}
        if disconnected_lines is None:
            disconnected_lines = []

        G = nx.Graph()
        G.add_nodes_from(range(self.ieee33.n_bus))

        # 活跃边
        active_edges = []
        active_colors = []
        active_widths = []

        for idx in range(self.ieee33.n_line):
            fb, tb = self.ieee33.line_endpoints[idx]
            if topo_vector[idx] > 0.5:
                G.add_edge(fb, tb)
                active_edges.append((fb, tb))
                if idx in highlight_lines:
                    active_colors.append(highlight_lines[idx])
                    active_widths.append(3.5)
                else:
                    active_colors.append('#4a90d9')
                    active_widths.append(1.5)

        # 绘制活跃边
        for i, (u, v) in enumerate(active_edges):
            ax.plot([self.pos[u][0], self.pos[v][0]],
                    [self.pos[u][1], self.pos[v][1]],
                    color=active_colors[i], linewidth=active_widths[i],
                    solid_capstyle='round', zorder=1)

        # 绘制断开的边（虚线）
        for idx in disconnected_lines:
            fb, tb = self.ieee33.line_endpoints[idx]
            color = highlight_lines.get(idx, '#cccccc')
            ax.plot([self.pos[fb][0], self.pos[tb][0]],
                    [self.pos[fb][1], self.pos[tb][1]],
                    color=color, linewidth=2.0, linestyle='--',
                    alpha=0.7, zorder=1)

        # 绘制节点
        for node in range(self.ieee33.n_bus):
            x, y = self.pos[node]
            color = highlight_nodes.get(node, '#ffffff')
            edge_color = '#333333'
            size = 18

            if node == 0:
                # 松弛节点用方形
                rect = plt.Rectangle((x - 0.3, y - 0.3), 0.6, 0.6,
                                     facecolor='#ffd700', edgecolor='#333333',
                                     linewidth=1.5, zorder=3)
                ax.add_patch(rect)
                ax.text(x, y, str(node), ha='center', va='center',
                        fontsize=6, fontweight='bold', zorder=4)
            else:
                circle = plt.Circle((x, y), 0.25, facecolor=color,
                                    edgecolor=edge_color, linewidth=1.0, zorder=3)
                ax.add_patch(circle)
                ax.text(x, y, str(node), ha='center', va='center',
                        fontsize=5, zorder=4)

        ax.set_xlim(-1, 27)
        ax.set_ylim(-3.5, 3.5)
        ax.set_aspect('equal')
        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
        ax.axis('off')

    def plot_comparison(self, topo_ref: np.ndarray, topo_dgfn: np.ndarray,
                        l_A: int, l_m: int, predicted_line: int,
                        diff_result: Dict,
                        save_path: str = "figures/comparison.png"):
        """
        绘制对比图: (a) 标准拓扑 (b) DGFN 识别的畸变拓扑

        Args:
            topo_ref: 标准拓扑
            topo_dgfn: DGFN 识别结果
            l_A: 真实攻击支路
            l_m: 伪造攻击支路
            predicted_line: 模块4定位的攻击支路
            diff_result: 差异分析结果
            save_path: 保存路径
        """
        fig, axes = plt.subplots(1, 2, figsize=(28, 7))

        # ── (a) 标准拓扑 + 标记攻击/伪造支路 ──
        highlight_a = {
            l_A: '#ff4444',  # 红色: 真实攻击支路
            l_m: '#ff8800',  # 橙色: 伪造攻击支路
        }
        self.draw_network(
            axes[0], topo_ref,
            title="(a) Standard Topology (with attack/fake lines marked)",
            highlight_lines=highlight_a,
        )

        # 图例
        legend_a = [
            mpatches.Patch(color='#ff4444', label=f'Attack line l_A={l_A}'),
            mpatches.Patch(color='#ff8800', label=f'Fake line l_m={l_m}'),
        ]
        axes[0].legend(handles=legend_a, loc='upper right', fontsize=8,
                       framealpha=0.9)

        # ── (b) DGFN 识别的拓扑 + 高亮异常区域 ──
        missing = diff_result.get('missing_lines', [])

        # 异常区域节点（下游节点标红）
        highlight_nodes = {}
        for ml in missing:
            fb, tb = self.ieee33.line_endpoints[ml]
            highlight_nodes[fb] = '#ffcccc'
            highlight_nodes[tb] = '#ffcccc'

        # 高亮支路
        highlight_b = {}
        disconnected_b = []
        for ml in missing:
            highlight_b[ml] = '#ff4444'
            disconnected_b.append(ml)

        if predicted_line >= 0:
            highlight_b[predicted_line] = '#00cc44'  # 绿色: 定位结果

        self.draw_network(
            axes[1], topo_dgfn,
            title="(b) DGFN Identified Topology (anomalous region highlighted)",
            highlight_lines=highlight_b,
            highlight_nodes=highlight_nodes,
            disconnected_lines=disconnected_b,
        )

        legend_b = [
            mpatches.Patch(color='#ff4444', label=f'Missing lines ({len(missing)})'),
        ]
        if predicted_line >= 0:
            fb_p, tb_p = self.ieee33.line_endpoints[predicted_line]
            legend_b.append(
                mpatches.Patch(color='#00cc44',
                               label=f'Located attack: line {predicted_line} ({fb_p}-{tb_p})')
            )
        axes[1].legend(handles=legend_b, loc='upper right', fontsize=8,
                       framealpha=0.9)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[可视化] 对比图已保存: {save_path}")

    def plot_residuals(self, line_residuals: np.ndarray,
                       l_A: int, l_m: int, threshold: float = 3.0,
                       save_path: str = "figures/residuals.png"):
        """
        绘制各支路归一化残差柱状图

        复现宋学文论文图 3-3 的效果。
        """
        fig, ax = plt.subplots(figsize=(14, 5))

        n_line = len(line_residuals)
        x = np.arange(n_line)
        colors = ['#4a90d9'] * n_line

        if l_A < n_line:
            colors[l_A] = '#ff4444'
        if l_m < n_line:
            colors[l_m] = '#ff8800'

        bars = ax.bar(x, line_residuals, color=colors, width=0.7, edgecolor='none')
        ax.axhline(y=threshold, color='red', linestyle='--', linewidth=1.5,
                   label=f'Threshold R={threshold}')

        ax.set_xlabel('Line Index', fontsize=11)
        ax.set_ylabel('Normalized Residual', fontsize=11)
        ax.set_title('Normalized Residuals by Line (after attack)', fontsize=12)
        ax.set_xticks(x[::2])

        legend_items = [
            mpatches.Patch(color='#ff4444', label=f'Attack l_A={l_A}'),
            mpatches.Patch(color='#ff8800', label=f'Fake l_m={l_m}'),
        ]
        ax.legend(handles=legend_items, loc='upper right', fontsize=9)
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[可视化] 残差图已保存: {save_path}")
