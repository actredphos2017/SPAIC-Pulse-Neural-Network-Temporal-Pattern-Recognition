# SPAIC 脉冲神经网络时序模式识别 — 实现原理与流程

本文档简述当前项目的算法设计、训练流程、可视化结果以及可复述的讲解要点。所有图片均在 `results/` 目录中生成。

## 1. 问题与数据
- 目标：识别 3 类长度 50 的时序模式（上升、下降、正弦）。
- 数据生成：`TemporalPatternGenerator` 批量生成模式并叠加高斯噪声（默认每类 2000 样本），形成约 6000 条序列，按 8:2 划分训练/测试。
- 特征：使用脉冲编码（泊松），并在前向时引入“时序差分”特征，捕捉变化趋势。

## 2. 编码与特征
- **脉冲编码**：连续值 → 泊松发放概率（最高 100 Hz），得到 `[time, input_size]` 的二值脉冲矩阵。
- **特征融合**：
  - 脉冲计数（时间平均）反映整体能量。
  - 时序差分（序列的一阶差分）反映变化趋势。
  - 融合：`0.7 * 计数 + 0.3 * 差分`，提升对模式变化的敏感度。

## 3. 网络结构（简化 SNN 兼容）
- 输入层：`input_size=50`（时间步长度）。
- 隐藏层：`hidden_size=80`，ReLU 激活。
- 输出层：3 分类，Softmax 概率输出。
- 权重初始化：Xavier 均匀分布；含偏置 `b1, b2`。
- 训练损失：交叉熵。
- 优化策略：全量批（≈4800 样本/轮），学习率 0.01，**每 5 轮衰减 2%**（decay=0.98），梯度下降+权重裁剪。

## 4. 训练流程
1. 生成/划分数据（8:2）。
2. 前向：
   - 泊松编码 → 脉冲计数。
   - 时序差分特征融合。
   - 隐藏层 ReLU → 输出层 Softmax。
3. 损失：交叉熵；反向传播更新 W1/W2 与偏置。
4. 学习率衰减：每 5 轮 *0.98，提升收敛稳定性。

## 5. 可视化与结果
- **模式图**：三类原始时序模式  
  ![](results/patterns.png)
- **训练曲线**：每轮损失与准确率走势，观察收敛与过拟合  
  ![](results/training_history.png)
- **混淆矩阵**：各类预测正确/误差分布，定位易混淆模式  
  ![](results/confusion_matrix.png)
- **样本预测**：测试样本的真实/预测类别（标红为错误案例）  
  ![](results/sample_predictions.png)

## 6. 讲解要点（面向汇报）
- **核心思路**：用 SNN 风格的脉冲编码 + 简化前向（ReLU/Softmax）实现时序分类，兼顾可运行性与可解释性。
- **特征设计**：脉冲计数提供能量信息，差分特征提供趋势信息，二者融合提升模式区分度。
- **训练策略**：交叉熵 + 学习率衰减 + 权重裁剪，配合全量批使大样本充分迭代，提升稳定性。
- **结果展示**：强调训练曲线（收敛）、混淆矩阵（类间混淆）、样本预测（案例可视化）。
- **可扩展性**：可增加隐藏层规模/层数，或替换为更精细的 LIF 仿真；可调整差分权重或噪声水平以平衡鲁棒性。

## 7. 运行与复现
```bash
python snn_temporal_pattern_recognition.py
```
输出结果位于 `results/`，如需快速冒烟测试可运行 `quick_test.py`（小数据快跑）。

终端输出：
```
lab at lab-ONDA-H510-VH in ~/Study/Spaic-Study
$ /home/lab/Study/Spaic-Study/.conda/bin/python /home/lab/Study/Spaic-Study/snn_temporal_pattern_recognition.py
SPAIC库已加载
============================================================
SPAIC平台 - SNN时序模式识别应用
============================================================

训练参数配置 (优化版本):
  - 每个模式样本数: 2000
  - 总样本数: 6000
  - 隐藏层神经元数: 80
  - 训练轮数: 30
  - 每轮训练样本数: 全量(≈4800)
  - 初始学习率: 0.01 (每5轮衰减2%)
  - 激活函数: ReLU + Softmax
  - 损失函数: 交叉熵
  - 特征提取: 脉冲计数 + 时序差分
============================================================

[1/5] 生成时序模式数据（大数据集）...
训练集大小: 4800, 测试集大小: 1200

[2/5] 创建SNN网络...
网络创建完成

[3/5] 训练网络（优化版本）...
开始训练SNN网络...
训练样本数: 4800, 训练轮数: 30
Epoch 1/30 - Loss: 0.9345, Accuracy: 56.56%        : 0.9345
Epoch 2/30 - Loss: 0.5491, Accuracy: 89.90%        : 0.5491
Epoch 3/30 - Loss: 0.2549, Accuracy: 96.73%        : 0.2549
Epoch 4/30 - Loss: 0.1617, Accuracy: 96.81%        : 0.1617
Epoch 5/30 - Loss: 0.1206, Accuracy: 97.40%        : 0.1206

学习率衰减至: 0.009800
Epoch 6/30 - Loss: 0.1035, Accuracy: 97.29%        : 0.1035
Epoch 7/30 - Loss: 0.0950, Accuracy: 96.94%        : 0.0950
Epoch 8/30 - Loss: 0.0927, Accuracy: 97.02%        : 0.0927
Epoch 9/30 - Loss: 0.0885, Accuracy: 97.33%        : 0.0885
Epoch 10/30 - Loss: 0.0859, Accuracy: 97.12%        : 0.0859

学习率衰减至: 0.009604
Epoch 11/30 - Loss: 0.0830, Accuracy: 97.19%        : 0.0830
Epoch 12/30 - Loss: 0.0801, Accuracy: 97.38%        : 0.0801
Epoch 13/30 - Loss: 0.0798, Accuracy: 97.35%        : 0.0798
Epoch 14/30 - Loss: 0.0709, Accuracy: 97.44%        : 0.0709
Epoch 15/30 - Loss: 0.0809, Accuracy: 97.17%        : 0.0809

学习率衰减至: 0.009412
Epoch 16/30 - Loss: 0.0816, Accuracy: 96.77%        : 0.0816
Epoch 17/30 - Loss: 0.0768, Accuracy: 96.94%        : 0.0768
Epoch 18/30 - Loss: 0.0767, Accuracy: 97.17%        : 0.0767
Epoch 19/30 - Loss: 0.0795, Accuracy: 96.96%        : 0.0795
Epoch 20/30 - Loss: 0.0740, Accuracy: 97.19%        : 0.0740

学习率衰减至: 0.009224
Epoch 21/30 - Loss: 0.0805, Accuracy: 96.81%        : 0.0805
Epoch 22/30 - Loss: 0.0852, Accuracy: 96.65%        : 0.0852
Epoch 23/30 - Loss: 0.0752, Accuracy: 97.40%        : 0.0752
Epoch 24/30 - Loss: 0.0722, Accuracy: 97.21%        : 0.0722
Epoch 25/30 - Loss: 0.0631, Accuracy: 97.92%        : 0.0631

学习率衰减至: 0.009039
Epoch 26/30 - Loss: 0.0792, Accuracy: 97.15%        : 0.0792
Epoch 27/30 - Loss: 0.0688, Accuracy: 97.17%        : 0.0688
Epoch 28/30 - Loss: 0.0671, Accuracy: 97.33%        : 0.0671
Epoch 29/30 - Loss: 0.0701, Accuracy: 97.27%        : 0.0701
Epoch 30/30 - Loss: 0.0670, Accuracy: 97.42%        : 0.0670
训练完成，耗时: 28.08秒

[4/5] 测试网络...
测试准确率: 100.00%00

[5/5] 生成可视化结果...
已保存模式图: patterns.png
已保存训练历史图: training_history.png
/home/lab/Study/Spaic-Study/.conda/lib/python3.9/site-packages/sklearn/metrics/_classification.py:407: UserWarning: A single label was found in 'y_true' and 'y_pred'. For the confusion matrix to have the correct shape, use the 'labels' parameter to pass all known labels.
  warnings.warn(
已保存混淆矩阵: confusion_matrix.png
已保存样本预测图: sample_predictions.png

============================================================
所有任务完成！
结果已保存到 ./results/ 目录
============================================================
```

---
> 本实现兼容“无 SPAIC 库”场景，使用简化版本完成训练与可视化；如需切换真实 SPAIC，可在已安装环境中替换前向/后向逻辑以调用官方算子。

