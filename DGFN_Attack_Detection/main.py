"""
=============================================================================
main.py — 配电网拓扑攻击检测与辨识 完整流水线
=============================================================================

四大模块:
    模块1: 攻击数据生成（论文3.1节 → attack/topology_attack.py）
    模块2: 攻击检测（论文3.2节 → detection/attack_detector.py）
    模块3: DGFN拓扑辨识（替代论文第2章 → dgfn_topo/identifier.py）
    模块4: 综合分析定位被攻击支路（新增 → analysis/comprehensive_analyzer.py）

运行方式:
    python main.py
    python main.py --verbose
    python main.py --checkpoint checkpoints/best_model.pth

前提条件:
    1. checkpoints/best_model.pth 存在（预训练DGFN模型）
    2. data/dataset_ieee33/ 目录存在（DGFN归一化参数）
    3. 已安装 torch, numpy, scikit-learn

=============================================================================
"""

import os
import sys
import time
import argparse
import numpy as np

# 确保项目根目录在路径中
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from attack.ieee33_network import IEEE33Network
from attack.topology_attack import TopologyAttacker
from detection.attack_detector import AttackDetector
from dgfn_topo.identifier import DGFNTopologyIdentifier, ALL_LINE_NAMES, LINE_ENDPOINTS
from analysis.comprehensive_analyzer import ComprehensiveAnalyzer


def main():
    parser = argparse.ArgumentParser(description="配电网拓扑攻击检测与辨识系统")
    parser.add_argument("--checkpoint", type=str,
                        default=os.path.join(PROJECT_ROOT, "checkpoints", "best_model.pth"),
                        help="DGFN预训练模型路径")
    parser.add_argument("--dataset", type=str,
                        default=os.path.join(PROJECT_ROOT, "data", "dataset_ieee33"),
                        help="DGFN训练数据集目录")
    parser.add_argument("--threshold_rN", type=float, default=2.0,
                        help="归一化残差检测阈值")
    parser.add_argument("--topo_threshold", type=float, default=0.5,
                        help="DGFN拓扑判定阈值")
    parser.add_argument("--verbose", action="store_true", default=True,
                        help="打印详细信息")
    args = parser.parse_args()

    start_time = time.time()

    print("=" * 70)
    print("  配电网拓扑攻击检测与辨识系统")
    print("  基于: DGFN动态图融合网络 + 归一化残差/区间状态估计联合检测")
    print("  系统: IEEE 33节点辐射状配电网")
    print("=" * 70)

    # =========================================================================
    # 初始化: 加载网络数据
    # =========================================================================
    print("\n" + "─" * 50)
    print("初始化: 加载IEEE 33节点配电网数据")
    print("─" * 50)

    network = IEEE33Network()
    print(f"  节点数: {network.n_bus}, 支路数: {network.n_branch}")
    print(f"  基准: {network.baseMVA} MVA, {network.baseKV} kV")

    # 基态潮流计算
    print("\n  运行基态潮流计算...")
    base_result = network.run_power_flow(verbose=False)
    if not base_result['success']:
        print("  [错误] 基态潮流不收敛！")
        return
    print(f"  潮流收敛: {base_result['iterations']} 次迭代")
    print(f"  电压范围: [{base_result['Vm'].min():.4f}, {base_result['Vm'].max():.4f}] p.u.")

    # =========================================================================
    # 模块1: 攻击数据生成
    # =========================================================================
    print("\n" + "─" * 50)
    print("模块1: 攻击数据生成（论文3.1节）")
    print("─" * 50)

    attacker = TopologyAttacker(network, tau=0.25)
    attack_info = attacker.execute(base_result, verbose=args.verbose)

    l_A = attack_info['l_A']
    l_m = attack_info['l_m']
    print(f"\n  攻击结果:")
    print(f"    真实攻击支路: {l_A} ({network.branch_label(l_A)})")
    print(f"    伪造攻击支路: {l_m} ({network.branch_label(l_m)})")

    # =========================================================================
    # 模块2: 攻击检测
    # =========================================================================
    print("\n" + "─" * 50)
    print("模块2: 攻击检测（论文3.2节）")
    print("─" * 50)

    detector = AttackDetector(network, threshold_rN=args.threshold_rN)
    detection_result = detector.detect(base_result, attack_info, verbose=args.verbose)

    print(f"\n  检测结果:")
    print(f"    归一化残差触发: {detection_result['rN_trigger']} "
          f"(最大值={detection_result['rN_max']:.4f})")
    print(f"    区间估计触发: {detection_result['ise_trigger']}")
    print(f"    检测到攻击: {detection_result['attack_detected']}")

    if not detection_result['attack_detected']:
        print("\n  [结论] 未检测到攻击，流程终止")
        return

    # =========================================================================
    # 模块3: DGFN拓扑辨识
    # =========================================================================
    print("\n" + "─" * 50)
    print("模块3: DGFN拓扑辨识（替代论文第2章方法）")
    print("─" * 50)

    # 检查模型文件
    if not os.path.exists(args.checkpoint):
        print(f"  [错误] 模型文件不存在: {args.checkpoint}")
        print("  请先运行DGFN训练（参见README）")
        return

    if not os.path.exists(args.dataset):
        print(f"  [错误] 数据集目录不存在: {args.dataset}")
        return

    identifier = DGFNTopologyIdentifier(
        checkpoint_path=args.checkpoint,
        dataset_dir=args.dataset,
        device='auto',
    )

    # 使用篡改后的数据进行拓扑辨识
    tampered = attack_info['tampered']
    dgfn_result = identifier.identify_topology(
        tampered_data=tampered,
        base_result=base_result,
        threshold=args.topo_threshold,
    )

    if args.verbose:
        print(f"\n  DGFN辨识结果:")
        print(f"    辨识为连通的支路数: {len(dgfn_result['active_lines'])}")
        print(f"    辨识为断开的支路数: {len(dgfn_result['disconnected_lines'])}")
        if dgfn_result['disconnected_lines']:
            print(f"    断开的支路: {dgfn_result['disconnected_lines']}")

    # =========================================================================
    # 模块4: 综合分析
    # =========================================================================
    print("\n" + "─" * 50)
    print("模块4: 综合分析 — 定位被攻击支路")
    print("─" * 50)

    analyzer = ComprehensiveAnalyzer(network)
    analysis_result = analyzer.analyze(
        detection_result=detection_result,
        dgfn_result=dgfn_result,
        attack_info=attack_info,
        verbose=args.verbose,
    )

    # =========================================================================
    # 最终总结
    # =========================================================================
    elapsed = time.time() - start_time

    print("\n" + "=" * 70)
    print("  最终总结")
    print("=" * 70)
    print(f"  真实攻击支路:     {l_A} ({network.branch_label(l_A)})")
    print(f"  伪造攻击支路:     {l_m} ({network.branch_label(l_m)})")
    print(f"  检测到攻击:       {detection_result['attack_detected']}")
    print(f"  识别的伪造线路:   {detection_result.get('decoy_identified', '无')}")
    print(f"  辨识的被攻击支路: {analysis_result['identified_attack_branch']} "
          f"({analysis_result['identified_label']})")
    print(f"  判定正确:         {'✓' if analysis_result['is_correct'] else '✗'}")
    print(f"  置信度:           {analysis_result['confidence_score']:.4f}")
    print(f"  总耗时:           {elapsed:.2f} 秒")

    # =========================================================================
    # 输出篡改数据对应的拓扑结构
    # =========================================================================
    print("\n" + "─" * 50)
    print("篡改后数据对应的辨识拓扑结构")
    print("─" * 50)

    standard_topo = analysis_result['standard_topo']
    identified_topo = analysis_result['identified_topo']

    print(f"{'支路名':<10} {'端点':<10} {'标准状态':<10} {'辨识状态':<10} {'差异':<6}")
    print("-" * 46)
    for idx in range(len(ALL_LINE_NAMES)):
        name = ALL_LINE_NAMES[idx]
        ep = LINE_ENDPOINTS[name]
        std_state = '连通' if standard_topo[idx] > 0.5 else '断开'
        idn_state = '连通' if identified_topo[idx] > 0.5 else '断开'
        diff = '★' if std_state != idn_state else ''
        if diff:  # 仅打印有差异的
            print(f"{name:<10} {str(ep):<10} {std_state:<10} {idn_state:<10} {diff}")

    # 保存结果
    results_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    np.savez(os.path.join(results_dir, "analysis_result.npz"),
             identified_topo=identified_topo,
             standard_topo=standard_topo,
             true_attack_branch=l_A,
             identified_attack_branch=analysis_result['identified_attack_branch'],
             is_correct=analysis_result['is_correct'],
             confidence_score=analysis_result['confidence_score'])
    print(f"\n  结果已保存到: {results_dir}/")
    print("=" * 70)


if __name__ == '__main__':
    main()
