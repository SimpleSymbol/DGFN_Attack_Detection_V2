"""
=============================================================================
main.py — 主推理入口: 完整检测与辨识流水线
=============================================================================
依次执行:
  模块1: 生成一次具体的拓扑攻击
  模块2: WLS 状态估计 + 归一化残差攻击检测
  模块3: DGFN 拓扑辨识
  模块4: 攻击支路精确定位
  模块5: 可视化输出

用法:
    python main.py
    python main.py --checkpoint checkpoints/best_model.pth
    python main.py --no_dgfn    # 跳过 DGFN，仅运行模块1/2/4
=============================================================================
"""

import os
import sys
import argparse
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from ieee33_model import IEEE33Model
from attack_generator import TopologyAttackGenerator
from attack_detector import AttackDetector
from topology_locator import TopologyLocator
from visualization import NetworkVisualizer

import logging
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_dgfn_inference(tampered_features: np.ndarray,
                        branch_adj: np.ndarray,
                        checkpoint_path: str,
                        dataset_dir: str,
                        cfg: Config) -> np.ndarray:
    """
    运行 DGFN 拓扑辨识（模块3）

    Args:
        tampered_features: (n_line, 6) 篡改后的支路特征
        branch_adj: (n_line, n_line) 支路邻接矩阵
        checkpoint_path: 模型权重路径
        dataset_dir: 数据集目录（用于获取归一化参数）
        cfg: 配置

    Returns:
        topo_pred: (n_line,) 预测的拓扑向量
    """
    from model import DGFN_Joint
    from utils import DataLoaderFactory

    device = cfg.train.get_device()

    # 加载归一化参数
    factory = DataLoaderFactory(dataset_dir)

    # 归一化
    feat_norm = factory.normalize_features(tampered_features)

    # 转为张量
    x = torch.from_numpy(feat_norm).float().unsqueeze(0).to(device)  # (1, L, 6)
    adj = torch.from_numpy(branch_adj).float().unsqueeze(0).to(device)  # (1, L, L)

    # 构建模型
    model = DGFN_Joint(
        feature_dim=cfg.model.feature_dim,
        gcn_hidden=cfg.model.gcn_hidden,
        fcn_hidden=cfg.model.fcn_hidden,
        param_output_dim=cfg.model.param_output_dim,
        init_threshold=cfg.model.radius_threshold,
        temperature=cfg.model.temperature,
        dropout=cfg.model.dropout,
        use_ste=False,  # 推理时不用 STE
    ).to(device)

    # 加载权重
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    # 前向推理
    with torch.no_grad():
        outputs = model(x, adj, compute_aux=False)

    topo_pred = outputs['pred_topo'].cpu().numpy().squeeze()  # (L,)

    # 二值化
    threshold = cfg.model.topo_threshold
    topo_binary = (topo_pred > threshold).astype(np.float32)

    return topo_binary, topo_pred


def simulate_dgfn_output(ieee33: IEEE33Model, l_A: int,
                          tampered_features: np.ndarray) -> np.ndarray:
    """
    模拟 DGFN 输出（当模型权重不可用时的降级方案）

    基于物理直觉：攻击支路的下游区域量测数据严重畸变，
    DGFN 会将这些区域的支路标记为断开。

    这个模拟器可以替代未训练的 DGFN，用于验证模块4的定位算法。
    """
    import networkx as nx

    n_line = ieee33.n_line
    topo_pred = np.ones(n_line, dtype=np.float32)

    # 找到攻击支路下游的所有节点
    fb, tb = ieee33.line_endpoints[l_A]
    G = nx.Graph()
    for idx in range(n_line):
        if idx != l_A:
            f, t = ieee33.line_endpoints[idx]
            G.add_edge(f, t)

    main_comp = nx.node_connected_component(G, 0)
    downstream_nodes = set(range(ieee33.n_bus)) - main_comp

    # 将下游支路标记为断开
    topo_pred[l_A] = 0.0
    for idx in range(n_line):
        f, t = ieee33.line_endpoints[idx]
        if f in downstream_nodes or t in downstream_nodes:
            topo_pred[idx] = 0.0

    return topo_pred


def main():
    parser = argparse.ArgumentParser(description="攻击检测与拓扑辨识流水线")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth")
    parser.add_argument("--dataset", type=str, default="dataset_attack")
    parser.add_argument("--no_dgfn", action="store_true",
                        help="跳过 DGFN，使用物理模拟器")
    parser.add_argument("--load_mult", type=float, default=1.0,
                        help="负荷乘数")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = Config()
    rng = np.random.RandomState(args.seed)

    print("\n" + "=" * 70)
    print("  考虑拓扑攻击的配电网拓扑识别与参数辨识系统")
    print("  完整检测与辨识流水线")
    print("=" * 70)

    # ================================================================
    # 初始化
    # ================================================================
    ieee33 = IEEE33Model()
    print(f"\n[初始化] IEEE 33-Bus 配电网模型")
    print(f"  节点数: {ieee33.n_bus}, 支路数: {ieee33.n_line}")

    # ================================================================
    # 模块1: 攻击数据生成
    # ================================================================
    print("\n" + "=" * 60)
    print("  模块1: 拓扑攻击数据生成")
    print("=" * 60)

    attacker = TopologyAttackGenerator(ieee33, tamper_ratio=cfg.data.tamper_ratio)

    # 执行潮流计算
    net = ieee33.get_fresh_net()
    ieee33.run_powerflow(net, load_mult=args.load_mult)
    print(f"  潮流计算完成 (负荷乘数={args.load_mult})")

    # 选择攻击支路
    l_A, l_m = attacker.select_attack_line(net)

    # 获取攻击区域
    boundary, interior = attacker.get_attack_region(net, l_A)
    print(f"  攻击区域: 边界节点={boundary}, 内部节点数={len(interior)}")

    # 生成篡改量测
    sample = attacker.generate_attack_sample(
        load_mult=args.load_mult, l_A=l_A, l_m=l_m, rng=rng
    )
    print(f"  篡改量测生成完成")

    # ================================================================
    # 模块2: 联合攻击检测
    # ================================================================
    detector = AttackDetector(ieee33,
                              residual_threshold=cfg.detector.residual_threshold)

    detection_result = detector.detect_attack(net, sample['tampered_features'])
    detector.print_detection_report(detection_result)

    # ================================================================
    # 模块3: DGFN 拓扑辨识
    # ================================================================
    print("\n" + "=" * 60)
    print("  模块3: DGFN 拓扑辨识")
    print("=" * 60)

    use_dgfn = not args.no_dgfn and Path(args.checkpoint).exists() and Path(args.dataset).exists()

    if use_dgfn:
        try:
            topo_dgfn, topo_probs = run_dgfn_inference(
                sample['tampered_features'],
                sample['branch_adj'],
                args.checkpoint,
                args.dataset,
                cfg
            )
            print("  DGFN 推理完成 (使用训练好的模型)")
        except Exception as e:
            print(f"  DGFN 推理失败: {e}")
            print("  切换到物理模拟器...")
            topo_dgfn = simulate_dgfn_output(ieee33, l_A, sample['tampered_features'])
            topo_probs = topo_dgfn.copy()
    else:
        if args.no_dgfn:
            print("  [已指定 --no_dgfn] 使用物理模拟器替代 DGFN")
        else:
            print("  [模型或数据集不存在] 使用物理模拟器替代 DGFN")
            print(f"  提示: 请先运行 generate_attack_dataset.py 和 train.py")
        topo_dgfn = simulate_dgfn_output(ieee33, l_A, sample['tampered_features'])
        topo_probs = topo_dgfn.copy()

    # 统计
    n_connected = int(np.sum(topo_dgfn > 0.5))
    n_disconnected = ieee33.n_line - n_connected
    print(f"  DGFN 识别结果: {n_connected} 条闭合, {n_disconnected} 条断开")

    disconnected_list = [i for i in range(ieee33.n_line) if topo_dgfn[i] < 0.5]
    if disconnected_list:
        descs = [ieee33.get_line_description(l) for l in disconnected_list[:10]]
        print(f"  断开的支路 (前10):")
        for d in descs:
            print(f"    - {d}")

    # ================================================================
    # 模块4: 攻击支路精确定位
    # ================================================================
    locator = TopologyLocator(ieee33)

    # 计算 LODF 影响因子
    impact_factors = ieee33.compute_impact_factor(net)

    # 执行定位
    topo_ref = ieee33.build_topo_vector()
    loc_result = locator.locate_attack_line(
        topo_ref, topo_dgfn,
        impact_factors=impact_factors,
        line_residuals=detection_result['line_residuals'],
    )

    locator.print_localization_report(loc_result, true_l_A=l_A)

    # ================================================================
    # 模块5: 可视化
    # ================================================================
    print("\n" + "=" * 60)
    print("  模块5: 可视化输出")
    print("=" * 60)

    figures_dir = Path("figures")
    figures_dir.mkdir(exist_ok=True)

    viz = NetworkVisualizer(ieee33)

    # 对比图
    viz.plot_comparison(
        topo_ref, topo_dgfn,
        l_A, l_m,
        loc_result.get('predicted_line', -1),
        loc_result.get('diff', {}),
        save_path=str(figures_dir / "topology_comparison.png"),
    )

    # 残差图
    viz.plot_residuals(
        detection_result['line_residuals'],
        l_A, l_m,
        threshold=cfg.detector.residual_threshold,
        save_path=str(figures_dir / "residuals.png"),
    )

    # ================================================================
    # 最终总结
    # ================================================================
    print("\n" + "=" * 70)
    print("  最终结果总结")
    print("=" * 70)
    fb_A, tb_A = ieee33.line_endpoints[l_A]
    fb_m, tb_m = ieee33.line_endpoints[l_m]
    print(f"  真实攻击支路 l_A: 支路 {l_A} (节点{fb_A}-{tb_A})")
    print(f"  伪造攻击支路 l_m: 支路 {l_m} (节点{fb_m}-{tb_m})")
    print(f"  最大归一化残差: {detection_result['max_residual']:.4f}")
    print(f"  攻击判定: {'YES' if detection_result['is_attacked'] else 'NO'}")

    if detection_result['is_attacked']:
        suspect = detection_result['suspect_fake_line']
        fb_s, tb_s = ieee33.line_endpoints[suspect]
        print(f"  疑似伪造支路 (残差最大): 支路 {suspect} (节点{fb_s}-{tb_s})")
        is_fake_correct = (suspect == l_m)
        print(f"  伪造支路识别: {'正确 ✅' if is_fake_correct else '不正确 ❌'}")

    if loc_result['located']:
        pred = loc_result['predicted_line']
        fb_p, tb_p = ieee33.line_endpoints[pred]
        print(f"  模块4定位结果: 支路 {pred} (节点{fb_p}-{tb_p})")
        is_correct = (pred == l_A)
        print(f"  攻击支路定位: {'正确 ✅' if is_correct else '不正确 ❌'}")
        print(f"  定位置信度: {loc_result['predicted_score']:.4f}")
    else:
        print(f"  模块4定位: 失败 ({loc_result.get('reason', '未知')})")

    print("=" * 70)
    print("  可视化文件:")
    print(f"    - figures/topology_comparison.png")
    print(f"    - figures/residuals.png")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
