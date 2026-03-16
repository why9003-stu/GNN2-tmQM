"""
简单测试模型输入输出
"""

import torch
import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from siamese_gnn_model import CatalystSiameseGNN, create_model

def test_simple():
    """简单测试"""
    print("简单测试模型...")

    # 模型配置
    config = {
        'hidden_channels': 128,
        'num_encoder_layers': 4,
        'num_expert_layers': 4,
        'cutoff_radius': 6.0,
        'max_neighbors': 64,
        'num_properties': 3,
        'use_cross_attention': True,
        'expert_hidden_dim': 256
    }

    # 创建模型
    model = create_model(config)
    model.eval()

    # 创建测试数据
    num_atoms = 2
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 简单测试数据
    atomic_numbers = torch.tensor([26, 6], dtype=torch.float32).to(device)  # Fe, C
    atomic_charges = torch.tensor([[0.5], [0.4]], dtype=torch.float32).to(device)
    pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32).to(device)

    # 边索引 (一个边)
    edge_index = torch.tensor([[0], [1]], dtype=torch.long).to(device)

    # 测试不同维度的边特征
    print("\n测试不同维度的边特征:")

    # 测试2维边特征
    print("1. 测试2维边特征:")
    edge_attr_2d = torch.tensor([[0.8, 1.0]], dtype=torch.float32).to(device)  # bond_order, is_covalent
    try:
        with torch.no_grad():
            result = model(
                atomic_numbers=atomic_numbers,
                atomic_charges=atomic_charges,
                pos=pos,
                edge_index=edge_index,
                edge_attr=edge_attr_2d,
                global_ctx=torch.tensor([[0.0, 0.0]], dtype=torch.float32).to(device),
                tags=torch.tensor([1, 2], dtype=torch.long).to(device),
                batch=torch.tensor([0, 0], dtype=torch.long).to(device)
            )
        print("  成功! 输出形状:", result[0].shape)
    except Exception as e:
        print(f"  失败: {e}")

    # 测试6维边特征
    print("\n2. 测试6维边特征:")
    edge_attr_6d = torch.tensor([[0.8, 1.0, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float32).to(device)  # bond_order, is_covalent, dist, dir
    try:
        with torch.no_grad():
            result = model(
                atomic_numbers=atomic_numbers,
                atomic_charges=atomic_charges,
                pos=pos,
                edge_index=edge_index,
                edge_attr=edge_attr_6d,
                global_ctx=torch.tensor([[0.0, 0.0]], dtype=torch.float32).to(device),
                tags=torch.tensor([1, 2], dtype=torch.long).to(device),
                batch=torch.tensor([0, 0], dtype=torch.long).to(device)
            )
        print("  成功! 输出形状:", result[0].shape)
    except Exception as e:
        print(f"  失败: {e}")

    # 检查模型实际使用的边特征维度
    print("\n3. 检查模型边特征维度:")
    if hasattr(model.encoder.convs[0], 'edge_dim'):
        print(f"  模型edge_dim属性: {model.encoder.convs[0].edge_dim}")

    # 检查MLP输入维度
    if hasattr(model.encoder.convs[0], 'mlp'):
        mlp = model.encoder.convs[0].mlp
        if hasattr(mlp[0], 'in_features'):
            in_features = mlp[0].in_features
            print(f"  MLP输入维度: {in_features}")
            edge_dim = in_features - 2 * config['hidden_channels']
            print(f"  计算出的边特征维度: {edge_dim}")

if __name__ == "__main__":
    test_simple()