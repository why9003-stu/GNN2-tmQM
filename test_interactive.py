"""
tmqm_gnn_deployment/test_interactive.py
直接交互测试脚本 - 无需命令行参数
"""

import json
from inference_complete import TmQMInferenceComplete

def run_interactive_test():
    """运行交互式测试"""
    print("=" * 70)
    print("tmQM GNN直接交互测试")
    print("=" * 70)

    # 示例数据 - 含铁配合物
    print("\n使用示例分子: 含铁配合物 [Fe(N)₃C]⁺")

    atomic_numbers = [26, 7, 7, 7, 6]  # Fe, N, N, N, C
    atomic_charges = [0.5, -0.3, -0.3, -0.3, 0.4]
    positions = [
        [0.0, 0.0, 0.0],    # Fe
        [2.0, 0.0, 0.0],    # N1
        [0.0, 2.0, 0.0],    # N2
        [0.0, 0.0, 2.0],    # N3
        [-2.0, 0.0, 0.0]    # C
    ]
    chemical_bonds = [
        (0, 1, 0.8),  # Fe-N1 配位键
        (0, 2, 0.8),  # Fe-N2
        (0, 3, 0.8),  # Fe-N3
        (4, 0, 0.2)   # C-Fe 弱相互作用
    ]
    tags = [1, 2, 2, 2, 2]  # Fe是催化剂，其他是反应物
    total_charge = 1.0
    spin_multiplicity = 4

    print("\n分子信息:")
    print(f"  原子: Fe, N, N, N, C")
    print(f"  原子电荷: {atomic_charges}")
    print(f"  标签: {tags} (1=催化剂, 2=反应物)")
    print(f"  化学键: 4个键")
    print(f"  总电荷: {total_charge}")
    print(f"  自旋多重度: {spin_multiplicity}")

    # 初始化推理引擎
    print("\n正在初始化模型...")
    inference = TmQMInferenceComplete()

    # 执行预测
    print("正在执行预测...")
    result = inference.predict_complete(
        atomic_numbers=atomic_numbers,
        atomic_charges=atomic_charges,
        positions=positions,
        chemical_bonds=chemical_bonds,
        tags=tags,
        total_charge=total_charge,
        spin_multiplicity=spin_multiplicity,
        add_spatial_edges=True
    )

    # 显示结果
    print("\n" + "=" * 70)
    print("预测结果:")
    print("=" * 70)
    print(f"HL_Gap (HOMO-LUMO能隙): {result['HL_Gap']:.6f} Hartree")
    print(f"Dipole_M (偶极矩): {result['Dipole_M']:.6f} Debye")
    print(f"Metal_q (金属电荷): {result['Metal_q']:.6f}")

    if 'catalyst_HL_Gap' in result:
        print(f"\n催化剂分支 (Fe):")
        print(f"  HL_Gap: {result['catalyst_HL_Gap']:.6f} Hartree")

    if 'reactant_HL_Gap' in result:
        print(f"\n反应物分支 (N, C):")
        print(f"  HL_Gap: {result['reactant_HL_Gap']:.6f} Hartree")

    # 保存结果
    output_file = "test_prediction_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存到: {output_file}")

    return result

if __name__ == "__main__":
    run_interactive_test()