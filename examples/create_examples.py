"""
tmqm_gnn_deployment/examples/create_examples.py
创建示例分子文件
"""

import os
from pathlib import Path

def create_examples():
    # 获取当前脚本所在目录，确保在 deployment 根目录下运行也能正确定位
    examples_dir = Path(__file__).parent
    examples_dir.mkdir(exist_ok=True)

    # 1. 水分子 (Water)
    water_xyz = """3
Water molecule
O    0.0000    0.0000    0.0000
H    0.7570    0.5860    0.0000
H   -0.7570    0.5860    0.0000"""

    with open(examples_dir / "water.xyz", "w") as f:
        f.write(water_xyz)

    # 2. 甲醇分子 (Methanol)
    methanol_xyz = """6
Methanol
C    0.0000    0.0000    0.0000
O    1.4300    0.0000    0.0000
H   -0.5400    0.9380    0.0000
H   -0.5400   -0.4690    0.8120
H   -0.5400   -0.4690   -0.8120
H    1.8300   -0.9380    0.0000"""

    with open(examples_dir / "methanol.xyz", "w") as f:
        f.write(methanol_xyz)

    # 3. 苯分子 (Benzene - 简化版)
    benzene_xyz = """12
Benzene (simplified)
C    0.0000    1.3960    0.0000
C    1.2090    0.6980    0.0000
C    1.2090   -0.6980    0.0000
C    0.0000   -1.3960    0.0000
C   -1.2090   -0.6980    0.0000
C   -1.2090    0.6980    0.0000
H    0.0000    2.4790    0.0000
H    2.1470    1.2390    0.0000
H    2.1470   -1.2390    0.0000
H    0.0000   -2.4790    0.0000
H   -2.1470   -1.2390    0.0000
H   -2.1470    1.2390    0.0000"""

    with open(examples_dir / "benzene.xyz", "w") as f:
        f.write(benzene_xyz)

    print(f"✓ 已创建3个示例分子文件在 {examples_dir.resolve()}:")
    print("  - water.xyz (水分子)")
    print("  - methanol.xyz (甲醇)")
    print("  - benzene.xyz (苯分子)")

if __name__ == "__main__":
    create_examples()