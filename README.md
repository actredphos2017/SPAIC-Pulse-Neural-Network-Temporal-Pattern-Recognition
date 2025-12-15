# SPAIC平台 - SNN时序模式识别应用

这是一个基于SPAIC平台的脉冲神经网络（SNN）时序模式识别应用，针对性能较差的电脑进行了优化。

## 功能特点

- ✅ **时序模式识别**: 识别三种不同的时序模式（上升趋势、下降趋势、正弦波）
- ✅ **SNN网络**: 使用脉冲神经网络进行模式识别
- ✅ **可视化**: 生成多种图表（训练曲线、混淆矩阵、样本预测等）
- ✅ **性能优化**: 针对低性能电脑优化（小数据集、轻量级网络）
- ✅ **兼容性**: 即使没有完整SPAIC安装也能运行（使用简化模拟）

## 环境要求

- Python 3.7+
- NumPy
- Matplotlib
- scikit-learn
- seaborn
- SPAIC（可选，如果未安装会使用简化版本）

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

直接运行主程序：

```bash
python snn_temporal_pattern_recognition.py
```

程序将自动：
1. 生成时序模式数据
2. 创建并训练SNN网络
3. 测试网络性能
4. 生成可视化结果

## 输出结果

所有结果将保存在 `./results/` 目录下：

- `patterns.png`: 原始时序模式图
- `training_history.png`: 训练损失和准确率曲线
- `confusion_matrix.png`: 混淆矩阵
- `sample_predictions.png`: 样本预测结果

## 性能优化说明

考虑到电脑性能较差，代码进行了以下优化：

1. **小数据集**: 每个模式只生成100个样本（可调整）
2. **轻量级网络**: 隐藏层只有15个神经元
3. **较少训练轮数**: 默认5个epoch
4. **批量训练**: 每轮只训练50个样本
5. **非交互式后端**: 使用Agg后端节省资源

## 自定义参数

可以在 `main()` 函数中调整以下参数：

- `pattern_length`: 模式长度（默认50）
- `num_samples`: 每个模式的样本数（默认100）
- `hidden_size`: 隐藏层神经元数（默认15）
- `epochs`: 训练轮数（默认5）
- `learning_rate`: 学习率（默认0.01）

## 代码结构

- `TemporalPatternGenerator`: 生成时序模式数据
- `SNNPatternRecognizer`: SNN网络模型和训练
- `Visualizer`: 可视化工具类
- `main()`: 主程序入口

## 注意事项

1. 如果SPAIC库未安装，程序会自动使用简化模拟版本
2. 首次运行可能需要一些时间来生成数据和训练
3. 可视化结果保存在 `results/` 目录
4. 可以根据需要调整网络结构和训练参数

## 学习SPAIC平台

这个项目展示了SPAIC平台的基本使用方法：
- 脉冲编码（泊松编码）
- LIF神经元模型
- SNN网络构建
- 时序模式识别

## 许可证

本项目仅供学习和研究使用。

