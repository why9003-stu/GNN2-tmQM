"""
tmqm_gnn_deployment/inference_complete.py
完整的tmQM GNN模型推理模块
支持所有原始模型输入：原子信息、电荷、化学键、标签、全局特征等
"""

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from siamese_gnn_model import CatalystSiameseGNN, create_model
except ImportError:
    print("错误: 无法找到 siamese_gnn_model.py，请确保其在正确路径。")
    sys.exit(1)

class TmQMInferenceComplete:
    """
    完整的tmQM GNN模型推理类
    支持所有原始模型输入
    """

    def __init__(self, model_path=None, device=None):
        """
        初始化推理引擎

        Args:
            model_path: 模型权重文件路径
            device: 计算设备 ('cuda' 或 'cpu')
        """
        self.model_path = model_path or Path(__file__).parent / "models" / "best_model.pth"
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # 模型配置（与训练时完全一致）
        self.config = {
            'hidden_channels': 128,
            'num_encoder_layers': 4,
            'num_expert_layers': 4,
            'cutoff_radius': 6.0,
            'max_neighbors': 64,
            'num_properties': 3,
            'use_cross_attention': True,
            'expert_hidden_dim': 256
        }

        self.model = None
        self._load_model()

    def _load_model(self):
        """加载预训练模型"""
        print(f"正在加载模型: {self.model_path}")
        print(f"使用设备: {self.device}")

        # 创建模型实例
        self.model = create_model(self.config)

        # 加载预训练权重
        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=True)

        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint

        # 加载权重
        self.model.load_state_dict(state_dict, strict=False)
        self.model.to(self.device)
        self.model.eval()  # 设置为评估模式

        print("模型加载成功")

        # 打印模型信息
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"模型总参数量: {total_params:,}")

    def predict_complete(self,
                         atomic_numbers,      # 原子序数 [N]
                         atomic_charges,      # 原子电荷 [N, 1]
                         positions,           # 原子位置 [N, 3]
                         chemical_bonds=None, # 化学键 [(src, dst, bond_order), ...]
                         tags=None,           # 原子标签 [N] (1=催化剂, 2=反应物)
                         total_charge=0.0,    # 总电荷
                         spin_multiplicity=1, # 自旋多重度
                         add_spatial_edges=True): # 是否添加空间边
        """
        完整的模型预测，支持所有输入

        Args:
            atomic_numbers: 原子序数列表
            atomic_charges: 原子电荷列表
            positions: 原子坐标列表 [N, 3]
            chemical_bonds: 化学键列表，每个元素为 (src_idx, dst_idx, bond_order)
            tags: 原子标签列表 (1=催化剂/过渡金属, 2=反应物/有机配体)
            total_charge: 分子总电荷
            spin_multiplicity: 自旋多重度
            add_spatial_edges: 是否添加基于距离的空间边

        Returns:
            预测结果字典
        """
        # 转换为张量
        atomic_numbers_tensor = torch.tensor(atomic_numbers, dtype=torch.float32)
        atomic_charges_tensor = torch.tensor(atomic_charges, dtype=torch.float32).unsqueeze(1)
        pos_tensor = torch.tensor(positions, dtype=torch.float32)

        # 如果没有提供标签，自动识别过渡金属
        if tags is None:
            tags = self._identify_metal_atoms(atomic_numbers)
        tags_tensor = torch.tensor(tags, dtype=torch.long)

        # 构建边（化学键 + 可选的空间边）
        edge_index, edge_attr = self._build_complete_edges(
            pos_tensor, chemical_bonds, add_spatial_edges
        )

        # 全局特征
        normalized_charge = total_charge / 10.0
        normalized_spin = (spin_multiplicity - 1) / 4.0
        global_ctx = torch.tensor([[normalized_charge, normalized_spin]], dtype=torch.float32)

        # 批次索引
        batch = torch.zeros(len(atomic_numbers), dtype=torch.long)

        # 移动到设备
        atomic_numbers_tensor = atomic_numbers_tensor.to(self.device)
        atomic_charges_tensor = atomic_charges_tensor.to(self.device)
        pos_tensor = pos_tensor.to(self.device)
        tags_tensor = tags_tensor.to(self.device)
        edge_index = edge_index.to(self.device)
        edge_attr = edge_attr.to(self.device)
        global_ctx = global_ctx.to(self.device)
        batch = batch.to(self.device)

        # 执行预测
        with torch.no_grad():
            total_properties, catalyst_properties, reactant_properties = self.model(
                atomic_numbers=atomic_numbers_tensor,
                atomic_charges=atomic_charges_tensor,
                pos=pos_tensor,
                edge_index=edge_index,
                edge_attr=edge_attr,
                global_ctx=global_ctx,
                tags=tags_tensor,
                batch=batch
            )

        # 处理结果
        total_properties_np = total_properties.cpu().numpy().flatten()

        result = {
            'HL_Gap': float(total_properties_np[0]),
            'Dipole_M': float(total_properties_np[1]),
            'Metal_q': float(total_properties_np[2]),
            'raw_predictions': total_properties_np.tolist()
        }

        # 催化剂分支结果
        if catalyst_properties is not None:
            catalyst_np = catalyst_properties.cpu().numpy().flatten()
            result['catalyst_HL_Gap'] = float(catalyst_np[0])
            result['catalyst_Dipole_M'] = float(catalyst_np[1])
            result['catalyst_Metal_q'] = float(catalyst_np[2])

        # 反应物分支结果
        if reactant_properties is not None:
            reactant_np = reactant_properties.cpu().numpy().flatten()
            result['reactant_HL_Gap'] = float(reactant_np[0])
            result['reactant_Dipole_M'] = float(reactant_np[1])
            result['reactant_Metal_q'] = float(reactant_np[2])

        return result

    def _identify_metal_atoms(self, atomic_numbers):
        """识别过渡金属原子"""
        transition_metals = set([
            21, 22, 23, 24, 25, 26, 27, 28, 29, 30,  # Sc-Zn
            39, 40, 41, 42, 43, 44, 45, 46, 47, 48,  # Y-Cd
            57, 72, 73, 74, 75, 76, 77, 78, 79, 80   # La-Hg
        ])

        tags = []
        for z in atomic_numbers:
            if z in transition_metals:
                tags.append(1)  # 过渡金属（催化剂）
            else:
                tags.append(2)  # 有机配体（反应物）

        return tags

    def _build_complete_edges(self, positions, chemical_bonds=None, add_spatial_edges=True):
        """
        构建完整的边（化学键 + 空间边）

        Args:
            positions: 原子位置 [N, 3]
            chemical_bonds: 化学键列表
            add_spatial_edges: 是否添加空间边

        Returns:
            edge_index: 边索引 [2, E]
            edge_attr: 边特征 [E, 6]
        """
        from torch_geometric.nn import radius_graph

        all_edges = []
        all_edge_features = []

        # 1. 添加化学键
        if chemical_bonds:
            for src, dst, bond_order in chemical_bonds:
                # 确保索引在有效范围内
                if 0 <= src < len(positions) and 0 <= dst < len(positions):
                    all_edges.append((src, dst))
                    # 判断是否为共价键/配位键 (bond_order > 0.3)
                    is_covalent = 1.0 if bond_order > 0.3 else 0.0

                    # 计算距离和方向向量
                    vec = positions[dst] - positions[src]
                    dist = torch.norm(vec, dim=0, keepdim=True).item()
                    vec_norm = (vec / (dist + 1e-8)).tolist()

                    # 创建6维边特征
                    all_edge_features.append([
                        bond_order,           # 键级
                        is_covalent,          # 是否为共价键
                        dist,                 # 距离
                        vec_norm[0],          # 方向x
                        vec_norm[1],          # 方向y
                        vec_norm[2]           # 方向z
                    ])

        # 2. 添加空间边（如果需要）
        if add_spatial_edges:
            spatial_edge_index = radius_graph(
                positions,
                r=self.config['cutoff_radius'],
                batch=None,
                loop=False,
                max_num_neighbors=self.config['max_neighbors'],
                flow='source_to_target'
            )

            # 计算空间边特征
            row, col = spatial_edge_index
            vec = positions[col] - positions[row]
            dist = torch.norm(vec, dim=1, keepdim=True)
            vec_norm = vec / (dist + 1e-8)

            # 空间边特征：bond_order=0, is_covalent=0
            for i in range(spatial_edge_index.shape[1]):
                src = spatial_edge_index[0, i].item()
                dst = spatial_edge_index[1, i].item()
                all_edges.append((src, dst))
                all_edge_features.append([
                    0.0,  # bond_order
                    0.0,  # is_covalent
                    dist[i, 0].item(),
                    vec_norm[i, 0].item(),
                    vec_norm[i, 1].item(),
                    vec_norm[i, 2].item()
                ])
        else:
            # 如果没有空间边，只有化学键（已经计算了6维特征）
            if not chemical_bonds:
                # 没有任何边，返回空张量
                return torch.empty((2, 0), dtype=torch.long), torch.empty((0, 6), dtype=torch.float32)

        # 转换为张量
        if all_edges:
            edge_index = torch.tensor(all_edges, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(all_edge_features, dtype=torch.float32)

            # 确保边特征维度为6
            if edge_attr.shape[1] < 6:
                # 填充缺失的特征
                padding = torch.zeros((edge_attr.shape[0], 6 - edge_attr.shape[1]), dtype=torch.float32)
                edge_attr = torch.cat([edge_attr, padding], dim=1)

            return edge_index, edge_attr
        else:
            return torch.empty((2, 0), dtype=torch.long), torch.empty((0, 6), dtype=torch.float32)


def test_complete_inference():
    """测试完整的推理功能"""
    print("测试完整的tmQM GNN推理系统...")

    # 创建推理引擎
    inference = TmQMInferenceComplete()

    # 创建一个简单的含铁配合物测试
    print("\n1. 测试含铁配合物（完整输入）:")

    # 原子信息
    atomic_numbers = [26, 7, 7, 7, 6]  # Fe, N, N, N, C
    atomic_charges = [0.5, -0.3, -0.3, -0.3, 0.4]  # 示例电荷
    positions = [
        [0.0, 0.0, 0.0],    # Fe
        [2.0, 0.0, 0.0],    # N1
        [0.0, 2.0, 0.0],    # N2
        [0.0, 0.0, 2.0],    # N3
        [-2.0, 0.0, 0.0]    # C
    ]

    # 化学键
    chemical_bonds = [
        (0, 1, 0.8),  # Fe-N1 配位键
        (0, 2, 0.8),  # Fe-N2
        (0, 3, 0.8),  # Fe-N3
        (4, 0, 0.2)   # C-Fe 弱相互作用
    ]

    # 原子标签（1=催化剂/过渡金属, 2=反应物/有机配体）
    tags = [1, 2, 2, 2, 2]  # Fe是催化剂，其他是反应物

    # 全局特征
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

    print(f"  HL_Gap: {result['HL_Gap']:.6f} Hartree")
    print(f"  Dipole_M: {result['Dipole_M']:.6f} Debye")
    print(f"  Metal_q: {result['Metal_q']:.6f}")

    if 'catalyst_HL_Gap' in result:
        print(f"  催化剂分支HL_Gap: {result['catalyst_HL_Gap']:.6f}")
    if 'reactant_HL_Gap' in result:
        print(f"  反应物分支HL_Gap: {result['reactant_HL_Gap']:.6f}")

    return result


if __name__ == "__main__":
    test_complete_inference()