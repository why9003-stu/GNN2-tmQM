"""
模拟交互式输入测试
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 模拟用户输入
class MockInput:
    def __init__(self, inputs):
        self.inputs = inputs
        self.index = 0

    def __call__(self, prompt=""):
        if self.index < len(self.inputs):
            value = self.inputs[self.index]
            self.index += 1
            print(f"{prompt}{value}")
            return value
        return ""

def test_interactive():
    """模拟交互式测试"""
    print("模拟交互式预测测试...")

    # 模拟用户输入
    mock_inputs = [
        "2",  # 原子总数
        "Fe 0.5 0.2 0.4 0.0 1",  # 原子1
        "C 0.4 0.0 0.0 0.0 2",   # 原子2
        "1 2 0.8",  # 化学键
        "",  # 结束化学键输入
        "1.0",  # 总电荷
        "3",  # 自旋多重度
        "y"  # 开始预测
    ]

    # 保存原始input函数
    original_input = __builtins__.input

    try:
        # 替换input函数
        mock = MockInput(mock_inputs)
        __builtins__.input = mock

        # 导入并运行cli_complete
        from cli_complete import main
        main()

    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 恢复原始input函数
        __builtins__.input = original_input

if __name__ == "__main__":
    test_interactive()