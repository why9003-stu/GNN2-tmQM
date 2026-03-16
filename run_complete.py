"""
tmqm_gnn_deployment/run_complete.py
一键自检脚本
"""
import subprocess
import sys
import os

def main():
    print("=" * 70)
    print("COMPLETE tmQM GNN TEST SYSTEM")
    print("=" * 70)

    model_path = "models/best_model.pth"
    if not os.path.exists(model_path):
        print(f"ERROR: 模型文件未找到: {model_path}")
        return

    print(f"✓ 模型就绪: {os.path.getsize(model_path)/1024/1024:.1f} MB")

    print("\n运行示例预测...")
    subprocess.run([sys.executable, "cli_complete.py", "--example"])

    print("\n后续步骤:")
    print("1. 运行交互模式: python cli_complete.py --interactive")
    print("2. 查看结果 JSON 文件")

if __name__ == "__main__":
    main()