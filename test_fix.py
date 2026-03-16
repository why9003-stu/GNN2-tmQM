"""
测试边特征维度修复
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from inference_complete import TmQMInferenceComplete

def test_edge_features():
    """测试边特征维度"""
    print("测试边特征维度修复...")

    # 创建推理引擎
    inference = TmQMInferenceComplete()

    # 简单的测试分子
    atomic_numbers = [26, 6]  # Fe, C
    atomic_charges = [0.5, 0.4]
    positions = [
        [0.0, 0.0, 0.0],  # Fe
        [1.5, 0.0, 0.0]   # C
    ]
    chemical_bonds = [(0, 1, 0.8)]  # Fe-C 键
    tags = [1, 2]  # Fe是催化剂，C是反应物

    print(f"原子数: {len(atomic_numbers)}")
    print(f"化学键数: {len(chemical_bonds)}")

    # 测试构建边
    import torch
    pos_tensor = torch.tensor(positions, dtype=torch.float32)
    edge_index, edge_attr = inference._build_complete_edges(
        pos_tensor, chemical_bonds, add_spatial_edges=True
    )

    print(f"边索引形状: {edge_index.shape}")
    print(f"边特征形状: {edge_attr.shape}")
    print(f"边特征维度: {edge_attr.shape[1]}")

    if edge_attr.shape[1] == 6:
        print("OK 边特征维度正确 (6维)")
        print(f"边特征示例: {edge_attr[0]}")
    else:
        print(f"ERROR 边特征维度错误: 期望6，实际{edge_attr.shape[1]}")

    # 测试预测
    try:
        result = inference.predict_complete(
            atomic_numbers=atomic_numbers,
            atomic_charges=atomic_charges,
            positions=positions,
            chemical_bonds=chemical_bonds,
            tags=tags,
            total_charge=1.0,
            spin_multiplicity=3,
            add_spatial_edges=True
        )

        print("\nOK 预测成功!")
        print(f"  HL_Gap: {result['HL_Gap']:.6f}")
        print(f"  Dipole_M: {result['Dipole_M']:.6f}")
        print(f"  Metal_q: {result['Metal_q']:.6f}")

    except Exception as e:
        print(f"\nERROR 预测失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_edge_features()