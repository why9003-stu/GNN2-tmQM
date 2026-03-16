"""
测试输入特征一致性：训练vs推理
"""
import torch
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def analyze_training_inputs():
    """分析训练数据的输入特征"""
    print("分析训练数据输入特征...")

    # 加载训练数据
    train_data = torch.load('../processed/tmqm_train_data.pt')
    data_obj = train_data[0]

    print(f"训练数据样本数: {data_obj.y.shape[0]}")

    # 分析原子序数
    if hasattr(data_obj, 'x'):
        x = data_obj.x  # [N, 2] 第一列是原子序数，第二列是原子电荷
        atomic_numbers = x[:, 0]
        atomic_charges = x[:, 1]

        print(f"\n原子序数统计:")
        print(f"  范围: {atomic_numbers.min().item()} - {atomic_numbers.max().item()}")
        print(f"  唯一值: {torch.unique(atomic_numbers).tolist()}")

        print(f"\n原子电荷统计:")
        print(f"  范围: {atomic_charges.min().item():.4f} - {atomic_charges.max().item():.4f}")
        print(f"  均值: {atomic_charges.mean().item():.4f} ± {atomic_charges.std().item():.4f}")

    # 分析原子位置
    if hasattr(data_obj, 'pos'):
        pos = data_obj.pos
        print(f"\n原子位置统计:")
        print(f"  范围: X={pos[:, 0].min().item():.4f}-{pos[:, 0].max().item():.4f}")
        print(f"        Y={pos[:, 1].min().item():.4f}-{pos[:, 1].max().item():.4f}")
        print(f"        Z={pos[:, 2].min().item():.4f}-{pos[:, 2].max().item():.4f}")
        print(f"  均值绝对值: {torch.abs(pos).mean().item():.4f}")

    # 分析边特征
    if hasattr(data_obj, 'edge_attr'):
        edge_attr = data_obj.edge_attr
        print(f"\n边特征统计 (形状: {edge_attr.shape}):")
        for i in range(edge_attr.shape[1]):
            col = edge_attr[:, i]
            print(f"  第{i}列: 范围={col.min().item():.4f}-{col.max().item():.4f}, 均值={col.mean().item():.4f}")

    # 分析标签
    if hasattr(data_obj, 'tags'):
        tags = data_obj.tags
        unique_tags, counts = torch.unique(tags, return_counts=True)
        print(f"\n原子标签统计:")
        for tag, count in zip(unique_tags.tolist(), counts.tolist()):
            label = "催化剂" if tag == 1 else "反应物"
            print(f"  标签{tag}({label}): {count}个原子")

    # 分析全局特征
    if hasattr(data_obj, 'global_ctx'):
        global_ctx = data_obj.global_ctx
        print(f"\n全局特征统计 (形状: {global_ctx.shape}):")
        print(f"  归一化电荷: 范围={global_ctx[:, 0].min().item():.4f}-{global_ctx[:, 0].max().item():.4f}")
        print(f"  归一化自旋: 范围={global_ctx[:, 1].min().item():.4f}-{global_ctx[:, 1].max().item():.4f}")

def compare_with_inference():
    """比较训练数据和推理输入的差异"""
    print("\n" + "="*60)
    print("比较训练数据与推理输入...")

    # 创建一个与之前Pt配合物类似的推理输入
    atomic_numbers = [78, 17, 15, 6, 6, 1, 1, 1, 6, 6, 1, 1, 6, 6, 1, 1]
    atomic_charges = [0.6559, -0.42, 0.35, -0.12, -0.12, 0.08, 0.08, 0.08, 0.15, 0.15, 0.05, 0.05, 0.15, 0.15, 0.05, 0.05]

    print(f"\n推理输入原子序数: {atomic_numbers}")
    print(f"推理输入原子电荷: {atomic_charges}")

    # 检查原子电荷范围
    min_charge = min(atomic_charges)
    max_charge = max(atomic_charges)
    print(f"原子电荷范围: {min_charge:.4f} - {max_charge:.4f}")

    # 检查原子序数范围
    min_z = min(atomic_numbers)
    max_z = max(atomic_numbers)
    print(f"原子序数范围: {min_z} - {max_z}")

if __name__ == "__main__":
    analyze_training_inputs()
    compare_with_inference()