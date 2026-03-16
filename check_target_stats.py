"""
检查训练数据的目标值统计信息
"""
import torch
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from catalyst_dataset import TmQMDataset
except ImportError:
    print("错误: 无法导入TmQMDataset")
    sys.exit(1)

def check_target_statistics():
    """检查目标值统计信息"""
    print("检查tmQM数据集目标值统计信息...")

    # 加载训练数据集
    dataset = TmQMDataset(
        root=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "test_tmqm"),
        split='train',
        cutoff_radius=6.0,
        max_neighbors=64
    )

    print(f"数据集大小: {len(dataset)}")

    # 收集所有目标值
    all_hl_gap = []
    all_dipole = []
    all_metal_q = []

    for i, data in enumerate(dataset):
        if i >= 1000:  # 只检查前1000个样本
            break

        target = data.y.squeeze()
        all_hl_gap.append(target[0].item())
        all_dipole.append(target[1].item())
        all_metal_q.append(target[2].item())

    # 计算统计信息
    import numpy as np
    hl_gap_arr = np.array(all_hl_gap)
    dipole_arr = np.array(all_dipole)
    metal_q_arr = np.array(all_metal_q)

    print("\n目标值统计信息:")
    print("=" * 60)
    print(f"HL_Gap (Hartree):")
    print(f"  最小值: {hl_gap_arr.min():.6f}")
    print(f"  最大值: {hl_gap_arr.max():.6f}")
    print(f"  平均值: {hl_gap_arr.mean():.6f}")
    print(f"  标准差: {hl_gap_arr.std():.6f}")

    print(f"\nDipole_M (Debye):")
    print(f"  最小值: {dipole_arr.min():.6f}")
    print(f"  最大值: {dipole_arr.max():.6f}")
    print(f"  平均值: {dipole_arr.mean():.6f}")
    print(f"  标准差: {dipole_arr.std():.6f}")

    print(f"\nMetal_q:")
    print(f"  最小值: {metal_q_arr.min():.6f}")
    print(f"  最大值: {metal_q_arr.max():.6f}")
    print(f"  平均值: {metal_q_arr.mean():.6f}")
    print(f"  标准差: {metal_q_arr.std():.6f}")

    # 检查是否有负的HL_Gap
    negative_hl_gap = hl_gap_arr[hl_gap_arr < 0]
    if len(negative_hl_gap) > 0:
        print(f"\n警告: 发现 {len(negative_hl_gap)} 个负的HL_Gap值!")
        print(f"负值范围: {negative_hl_gap.min():.6f} 到 {negative_hl_gap.max():.6f}")
    else:
        print(f"\nHL_Gap全部为正数")

    # 检查Metal_q的范围
    print(f"\nMetal_q范围分析:")
    print(f"  < -1.0: {np.sum(metal_q_arr < -1.0)} 个")
    print(f"  -1.0 ~ 0.0: {np.sum((metal_q_arr >= -1.0) & (metal_q_arr < 0.0))} 个")
    print(f"  0.0 ~ 1.0: {np.sum((metal_q_arr >= 0.0) & (metal_q_arr < 1.0))} 个")
    print(f"  > 1.0: {np.sum(metal_q_arr > 1.0)} 个")

if __name__ == "__main__":
    check_target_statistics()