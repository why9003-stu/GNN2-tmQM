"""
tmqm_gnn_deployment/cli_complete.py
完整的命令行交互程序
支持所有模型输入：原子、电荷、化学键、标签、全局特征等
"""

import argparse
import json
import sys
from pathlib import Path

from inference_complete import TmQMInferenceComplete


def get_valid_elements():
    """获取有效元素符号和原子序数映射"""
    element_to_z = {
        'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8,
        'F': 9, 'Ne': 10, 'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15,
        'S': 16, 'Cl': 17, 'Ar': 18, 'K': 19, 'Ca': 20, 'Sc': 21, 'Ti': 22,
        'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29,
        'Zn': 30, 'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Kr': 36,
        'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42, 'Tc': 43,
        'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48, 'In': 49, 'Sn': 50,
        'Sb': 51, 'Te': 52, 'I': 53, 'Xe': 54, 'Cs': 55, 'Ba': 56, 'La': 57,
        'Hf': 72, 'Ta': 73, 'W': 74, 'Re': 75, 'Os': 76, 'Ir': 77, 'Pt': 78,
        'Au': 79, 'Hg': 80
    }

    z_to_element = {v: k for k, v in element_to_z.items()}
    return element_to_z, z_to_element


def input_atomic_info(num_atoms):
    """输入原子信息"""
    element_to_z, z_to_element = get_valid_elements()

    atomic_numbers = []
    atomic_charges = []
    positions = []
    tags = []

    print(f"\n请输入 {num_atoms} 个原子的详细信息:")
    print("格式: 元素符号 电荷 x y z 标签(1=催化剂/过渡金属, 2=反应物/有机配体)")
    print("示例: Fe 0.5 0.0 0.0 0.0 1")
    print("       N -0.3 2.0 0.0 0.0 2")
    print("       C 0.4 -2.0 0.0 0.0 2")

    for i in range(num_atoms):
        while True:
            try:
                line = input(f"原子 {i+1}: ").strip()
                parts = line.split()

                if len(parts) != 6:
                    print("错误: 需要6个值: 元素符号 电荷 x y z 标签")
                    continue

                element = parts[0]
                if element not in element_to_z:
                    print(f"错误: '{element}' 不是有效的元素符号")
                    continue

                charge = float(parts[1])
                x = float(parts[2])
                y = float(parts[3])
                z = float(parts[4])
                tag = int(parts[5])

                if tag not in [1, 2]:
                    print("错误: 标签必须是1(催化剂)或2(反应物)")
                    continue

                atomic_numbers.append(element_to_z[element])
                atomic_charges.append(charge)
                positions.append([x, y, z])
                tags.append(tag)
                break

            except ValueError as e:
                print(f"错误: 输入格式错误 - {e}")
            except Exception as e:
                print(f"错误: {e}")

    return atomic_numbers, atomic_charges, positions, tags


def input_chemical_bonds(num_atoms):
    """输入化学键信息"""
    bonds = []

    print(f"\n请输入化学键信息 (输入空行结束):")
    print("格式: 原子1索引 原子2索引 键级")
    print("示例: 1 2 0.8  (表示原子1和原子2之间的键级为0.8)")
    print("索引从1开始，对应您输入的原子顺序")

    while True:
        line = input("化学键 (或直接回车结束): ").strip()
        if not line:
            break

        try:
            parts = line.split()
            if len(parts) != 3:
                print("错误: 需要3个值: 原子1索引 原子2索引 键级")
                continue

            src = int(parts[0]) - 1  # 转换为0-based索引
            dst = int(parts[1]) - 1
            bond_order = float(parts[2])

            if src < 0 or src >= num_atoms or dst < 0 or dst >= num_atoms:
                print(f"错误: 原子索引必须在1到{num_atoms}之间")
                continue

            if src == dst:
                print("错误: 原子不能与自己成键")
                continue

            if bond_order <= 0:
                print("错误: 键级必须大于0")
                continue

            bonds.append((src, dst, bond_order))
            print(f"  添加键: 原子{src+1}-原子{dst+1}, 键级={bond_order}")

        except ValueError as e:
            print(f"错误: 输入格式错误 - {e}")

    return bonds


def input_global_features():
    """输入全局特征"""
    print("\n请输入全局分子特征:")

    while True:
        try:
            total_charge = float(input("总电荷 (例如 0.0, 1.0, -1.0): ").strip())
            break
        except ValueError:
            print("错误: 请输入数字")

    while True:
        try:
            spin_multiplicity = int(input("自旋多重度 (例如 1, 2, 3, 4): ").strip())
            if spin_multiplicity < 1:
                print("错误: 自旋多重度必须大于0")
                continue
            break
        except ValueError:
            print("错误: 请输入整数")

    return total_charge, spin_multiplicity


def format_results(results):
    """格式化预测结果"""
    output = []
    output.append("=" * 70)
    output.append("完整的tmQM GNN预测结果")
    output.append("=" * 70)

    output.append("\n总性质预测:")
    output.append(f"  HL_Gap (HOMO-LUMO能隙): {results['HL_Gap']:.6f} Hartree")
    output.append(f"  Dipole_M (偶极矩): {results['Dipole_M']:.6f} Debye")
    output.append(f"  Metal_q (金属电荷): {results['Metal_q']:.6f}")

    if 'catalyst_HL_Gap' in results:
        output.append("\n催化剂分支 (过渡金属):")
        output.append(f"  HL_Gap: {results['catalyst_HL_Gap']:.6f} Hartree")
        output.append(f"  Dipole_M: {results['catalyst_Dipole_M']:.6f} Debye")
        output.append(f"  Metal_q: {results['catalyst_Metal_q']:.6f}")

    if 'reactant_HL_Gap' in results:
        output.append("\n反应物分支 (有机配体):")
        output.append(f"  HL_Gap: {results['reactant_HL_Gap']:.6f} Hartree")
        output.append(f"  Dipole_M: {results['reactant_Dipole_M']:.6f} Debye")
        output.append(f"  Metal_q: {results['reactant_Metal_q']:.6f}")

    output.append("\n" + "=" * 70)
    return "\n".join(output)


def interactive_mode():
    """交互式模式"""
    print("=" * 70)
    print("完整的tmQM GNN交互式预测")
    print("=" * 70)

    # 输入原子数
    while True:
        try:
            num_atoms = int(input("\n请输入原子总数: ").strip())
            if num_atoms <= 0:
                print("错误: 原子数必须大于0")
                continue
            break
        except ValueError:
            print("错误: 请输入整数")

    # 输入原子信息
    atomic_numbers, atomic_charges, positions, tags = input_atomic_info(num_atoms)

    # 输入化学键
    chemical_bonds = input_chemical_bonds(num_atoms)

    # 输入全局特征
    total_charge, spin_multiplicity = input_global_features()

    # 显示输入摘要
    print("\n" + "=" * 70)
    print("输入摘要:")
    print(f"  原子数: {num_atoms}")
    print(f"  原子序数: {atomic_numbers}")
    print(f"  原子电荷: {atomic_charges}")
    print(f"  标签 (1=催化剂, 2=反应物): {tags}")
    print(f"  化学键数量: {len(chemical_bonds)}")
    print(f"  总电荷: {total_charge}")
    print(f"  自旋多重度: {spin_multiplicity}")

    # 确认是否继续
    confirm = input("\n是否开始预测? (y/n): ").strip().lower()
    if confirm != 'y':
        print("预测取消")
        return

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
    print("\n" + format_results(result))

    # 保存结果
    output_file = "complete_prediction_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存到: {output_file}")

    return result


def example_mode():
    """示例模式"""
    print("\n运行示例: 含铁配合物")

    # 创建推理引擎
    inference = TmQMInferenceComplete()

    # 示例：含铁配合物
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
        (0, 1, 0.8),  # Fe-N1
        (0, 2, 0.8),  # Fe-N2
        (0, 3, 0.8),  # Fe-N3
        (4, 0, 0.2)   # C-Fe
    ]
    tags = [1, 2, 2, 2, 2]  # Fe是催化剂，其他是反应物
    total_charge = 1.0
    spin_multiplicity = 4

    # 执行预测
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
    print(format_results(result))

    # 保存结果
    output_file = "example_prediction_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存到: {output_file}")

    return result


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='完整的tmQM GNN预测工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  %(prog)s --interactive    # 交互式输入所有信息
  %(prog)s --example        # 运行示例分子
          """
    )

    parser.add_argument('--interactive', action='store_true', help='交互式输入模式')
    parser.add_argument('--example', action='store_true', help='运行示例分子')
    parser.add_argument('--model', type=str, help='自定义模型文件路径')
    parser.add_argument('--device', choices=['cpu', 'cuda'], help='计算设备')

    args = parser.parse_args()

    if not (args.interactive or args.example):
        parser.print_help()
        return

    try:
        if args.interactive:
            interactive_mode()
        elif args.example:
            example_mode()

    except KeyboardInterrupt:
        print("\n\n预测被用户取消")
        sys.exit(1)
    except Exception as e:
        print(f"\n错误: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()