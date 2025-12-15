"""
快速测试脚本 - 验证SNN时序模式识别功能
用于快速验证代码是否正常工作
"""

import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from snn_temporal_pattern_recognition import (
    TemporalPatternGenerator, 
    SNNPatternRecognizer, 
    Visualizer
)
import numpy as np

def quick_test():
    """快速测试函数"""
    print("=" * 60)
    print("快速测试 - SPAIC SNN时序模式识别")
    print("=" * 60)
    
    # 1. 测试数据生成
    print("\n[测试1] 生成时序模式数据...")
    pattern_gen = TemporalPatternGenerator(pattern_length=30, num_patterns=3)
    X, y = pattern_gen.generate_dataset(num_samples=20, noise_level=0.1)
    print(f"✓ 数据生成成功: {X.shape}, 标签: {y.shape}")
    
    # 2. 测试网络创建
    print("\n[测试2] 创建SNN网络...")
    recognizer = SNNPatternRecognizer(
        input_size=30,
        hidden_size=10,  # 更小的网络用于快速测试
        output_size=3,
        dt=1.0
    )
    print("✓ 网络创建成功")
    
    # 3. 测试训练（只训练1轮）
    print("\n[测试3] 快速训练（1轮）...")
    X_train, X_test = X[:int(0.8*len(X))], X[int(0.8*len(X)):]
    y_train, y_test = y[:int(0.8*len(y))], y[int(0.8*len(y)):]
    
    recognizer.train(X_train, y_train, epochs=1, learning_rate=0.01)
    print("✓ 训练完成")
    
    # 4. 测试预测
    print("\n[测试4] 测试预测...")
    y_pred = recognizer.predict(X_test[:5])  # 只预测5个样本
    accuracy = np.mean(y_pred == y_test[:5])
    print(f"✓ 预测完成，准确率: {accuracy:.2%}")
    
    # 5. 测试可视化（只生成一个图）
    print("\n[测试5] 测试可视化...")
    visualizer = Visualizer(output_dir='./test_results')
    visualizer.plot_patterns(pattern_gen, filename='test_patterns.png')
    print("✓ 可视化完成")
    
    print("\n" + "=" * 60)
    print("所有测试通过！")
    print("=" * 60)

if __name__ == '__main__':
    try:
        quick_test()
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()

