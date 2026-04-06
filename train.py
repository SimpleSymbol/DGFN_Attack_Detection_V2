"""
=============================================================================
train.py — DGFN 模型训练脚本
=============================================================================
使用 generate_attack_dataset.py 生成的攻击数据集训练 DGFN。

训练目标:
  - 参数分支: 预测每条支路的 [b, g] (MSE 损失)
  - 拓扑分支: 预测每条支路的连通状态 {0, 1} (BCE 损失)

用法:
    python train.py --dataset dataset_attack --epochs 300
    python train.py --eval_only --checkpoint checkpoints/best_model.pth
=============================================================================
"""

import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pathlib import Path
from config import Config
from model import DGFN_Joint, JointLoss
from utils import DataLoaderFactory, evaluate_param_rmse, evaluate_topology, find_optimal_threshold


def train_one_epoch(model, loader, optimizer, loss_fn, device, grad_clip=1.0):
    """训练一个 epoch"""
    model.train()
    meters = {'total': 0, 'param': 0, 'topo': 0, 'hsic': 0, 'coupling': 0}
    n_batches = 0

    for batch in loader:
        x = batch['x'].to(device)
        y_param = batch['y_param'].to(device)
        y_topo = batch['y_topo'].to(device)
        adj = batch['branch_adj'].to(device)

        outputs = model(x, adj, compute_aux=True)
        losses = loss_fn(outputs, y_param, y_topo)

        optimizer.zero_grad()
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        for k in meters:
            meters[k] += losses[k].item()
        n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in meters.items()}


@torch.no_grad()
def evaluate(model, loader, device, topo_threshold=0.5):
    """验证/测试评估"""
    model.eval()
    all_pp, all_pt, all_yp, all_yt = [], [], [], []

    for batch in loader:
        x = batch['x'].to(device)
        adj = batch['branch_adj'].to(device)
        outputs = model(x, adj, compute_aux=False)
        all_pp.append(outputs['pred_param'].cpu().numpy())
        all_pt.append(outputs['pred_topo'].cpu().numpy())
        all_yp.append(batch['y_param'].numpy())
        all_yt.append(batch['y_topo'].numpy())

    pp = np.concatenate(all_pp)
    pt = np.concatenate(all_pt)
    yp = np.concatenate(all_yp)
    yt = np.concatenate(all_yt)

    param_m = evaluate_param_rmse(pp, yp)
    topo_m = evaluate_topology(pt, yt, threshold=topo_threshold)

    return {**param_m, **topo_m, 'pred_param': pp, 'pred_topo': pt,
            'y_param': yp, 'y_topo': yt}


def plot_results(history, test_results, save_path):
    """绘制训练曲线"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(history['total_loss'], 'b-')
    axes[0].set_title('Total Loss')
    axes[0].set_yscale('log')
    axes[0].grid(alpha=0.3)

    if 'val_f1' in history:
        axes[1].plot(history['val_f1'], 'purple')
        axes[1].set_title('Topology F1 (Val)')
        axes[1].set_ylim(0, 1.05)
        axes[1].grid(alpha=0.3)

    if test_results:
        metrics = ['accuracy', 'precision', 'recall', 'f1']
        vals = [test_results.get(m, 0) for m in metrics]
        axes[2].bar(metrics, vals, color=['steelblue', 'coral', 'seagreen', 'purple'])
        axes[2].set_ylim(0, 1.05)
        axes[2].set_title('Test Topology Metrics')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[训练] 结果图已保存: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="DGFN 训练")
    parser.add_argument("--dataset", type=str, default="dataset_attack")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    cfg = Config()
    if args.epochs:
        cfg.train.epochs = args.epochs
    device = cfg.train.get_device()
    print(cfg.summary())
    print(f"设备: {device}")

    # 数据加载
    factory = DataLoaderFactory(args.dataset)
    train_loader = factory.get_loader('train', cfg.train.batch_size)
    val_loader = factory.get_loader('val', cfg.train.batch_size, shuffle=False)
    test_loader = factory.get_loader('test', cfg.train.batch_size, shuffle=False)

    # 模型
    model = DGFN_Joint(
        feature_dim=cfg.model.feature_dim,
        gcn_hidden=cfg.model.gcn_hidden,
        fcn_hidden=cfg.model.fcn_hidden,
        param_output_dim=cfg.model.param_output_dim,
        init_threshold=cfg.model.radius_threshold,
        temperature=cfg.model.temperature,
        dropout=cfg.model.dropout,
        use_ste=cfg.model.use_ste,
    ).to(device)

    total_p = sum(p.numel() for p in model.parameters())
    print(f"模型参数: {total_p:,}")

    loss_fn = JointLoss(
        param_weight=cfg.train.param_weight,
        topo_weight=cfg.train.topo_weight,
        hsic_weight=cfg.train.hsic_weight,
        coupling_weight=cfg.train.coupling_weight,
    )

    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        print(f"[*] 已加载: {args.checkpoint}")

    if args.eval_only:
        r = evaluate(model, test_loader, device)
        print(f"RMSE: b={r['rmse_b']:.4f}, g={r['rmse_g']:.4f}")
        print(f"Topo: Acc={r['accuracy']:.4f}, F1={r['f1']:.4f}")
        return

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.learning_rate,
                                  weight_decay=cfg.train.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.train.epochs, eta_min=cfg.train.lr_min)

    save_dir = Path(cfg.train.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    history = {'total_loss': [], 'param_loss': [], 'topo_loss': [],
               'coupling_loss': [], 'val_f1': []}

    best_score = -float('inf')
    patience_cnt = 0
    best_state = None

    print(f"\n开始训练 ({cfg.train.epochs} 轮)...\n")
    t0 = time.time()

    for epoch in range(cfg.train.epochs):
        tm = train_one_epoch(model, train_loader, optimizer, loss_fn,
                             device, cfg.train.grad_clip)
        vr = evaluate(model, val_loader, device)
        scheduler.step()

        history['total_loss'].append(tm['total'])
        history['param_loss'].append(tm['param'])
        history['topo_loss'].append(tm['topo'])
        history['coupling_loss'].append(tm['coupling'])
        history['val_f1'].append(vr['f1'])

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1:03d}/{cfg.train.epochs}] | "
                  f"Loss: {tm['total']:.4f} (P:{tm['param']:.4f} T:{tm['topo']:.4f}) | "
                  f"Val F1={vr['f1']:.4f} Acc={vr['accuracy']:.4f}")

        avg_rmse = (vr['rmse_b'] + vr['rmse_g']) / 2
        score = vr['f1'] + (1 - min(avg_rmse, 1))
        if score > best_score:
            best_score = score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= cfg.train.patience:
                print(f"\n早停于 Epoch {epoch+1}")
                break

    print(f"\n训练完成! 耗时 {time.time()-t0:.1f}s")

    if best_state:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), save_dir / "best_model.pth")
    print(f"[*] 最佳模型已保存: {save_dir / 'best_model.pth'}")

    # 最优阈值
    vr = evaluate(model, val_loader, device, 0.5)
    best_t, _ = find_optimal_threshold(vr['pred_topo'], vr['y_topo'])
    print(f"最优拓扑阈值: {best_t:.2f}")

    # 测试
    tr = evaluate(model, test_loader, device, best_t)
    print(f"\n{'='*60}\n测试结果:")
    print(f"  RMSE: b={tr['rmse_b']:.4f}, g={tr['rmse_g']:.4f}")
    print(f"  Topo: Acc={tr['accuracy']:.4f}, P={tr['precision']:.4f}, "
          f"R={tr['recall']:.4f}, F1={tr['f1']:.4f}")
    print(f"{'='*60}")

    plot_results(history, tr, str(save_dir / "training_results.png"))


if __name__ == "__main__":
    main()
