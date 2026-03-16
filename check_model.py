"""
检查模型期望的边特征维度
"""

import torch
import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from siamese_gnn_model import CatalystSiameseGNN, create_model
except ImportError as e:
    print(f"导入错误: {e}")
    sys.exit(1)

def check_model_edge_dim():
    """检查模型期望的边特征维度"""
    print("检查模型边特征维度...")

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

    # 创建新模型
    print("\n1. 创建新模型:")
    model = create_model(config)

    # 检查编码器的边特征维度
    if hasattr(model.encoder, 'convs') and len(model.encoder.convs) > 0:
        conv = model.encoder.convs[0]
        if hasattr(conv, 'edge_dim'):
            print(f"  新模型期望的边特征维度: {conv.edge_dim}")
        else:
            print(f"  新模型conv属性: {conv}")
            # 检查MLP的输入维度
            if hasattr(conv, 'mlp') and hasattr(conv.mlp[0], 'in_features'):
                in_features = conv.mlp[0].in_features
                print(f"  MLP输入维度: {in_features}")
                # 计算边特征维度: in_features = 2*hidden_channels + edge_dim
                edge_dim = in_features - 2 * config['hidden_channels']
                print(f"  计算出的边特征维度: {edge_dim}")

    # 加载预训练模型
    print("\n2. 加载预训练模型:")
    model_path = Path(__file__).parent / "models" / "best_model.pth"

    if not model_path.exists():
        print(f"  错误: 模型文件不存在: {model_path}")
        return

    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)

    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    # 检查权重键名
    print(f"  模型文件大小: {model_path.stat().st_size / 1024 / 1024:.1f} MB")
    print(f"  状态字典键数量: {len(state_dict)}")

    # 查找与边特征相关的权重
    edge_weights = [k for k in state_dict.keys() if 'mlp' in k and 'weight' in k]
    print(f"\n3. 边相关权重:")
    for key in edge_weights[:5]:  # 显示前5个
        shape = state_dict[key].shape
        print(f"  {key}: {shape}")

        # 如果是第一个线性层的权重，可以推断边特征维度
        if 'mlp.0.weight' in key:
            in_features = shape[1]
            print(f"    MLP输入维度: {in_features}")
            edge_dim = in_features - 2 * config['hidden_channels']
            print(f"    推断的边特征维度: {edge_dim}")

    # 检查模型架构
    print("\n4. 模型架构信息:")
    model.load_state_dict(state_dict, strict=False)

    # 再次检查编码器
    if hasattr(model.encoder, 'convs') and len(model.encoder.convs) > 0:
        conv = model.encoder.convs[0]
        if hasattr(conv, 'edge_dim'):
            print(f"  加载后模型期望的边特征维度: {conv.edge_dim}")
        elif hasattr(conv, 'mlp'):
            # 尝试从MLP推断
            mlp_layers = list(conv.mlp.children())
            if len(mlp_layers) > 0 and hasattr(mlp_layers[0], 'in_features'):
                in_features = mlp_layers[0].in_features
                edge_dim = in_features - 2 * config['hidden_channels']
                print(f"  从MLP推断的边特征维度: {edge_dim}")

if __name__ == "__main__":
    check_model_edge_dim()