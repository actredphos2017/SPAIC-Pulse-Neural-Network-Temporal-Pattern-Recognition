"""
SPAIC平台 - SNN时序模式识别应用
针对性能较差的电脑进行了优化（小数据集、轻量级网络）
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，节省资源
import time
import os

# 配置中文字体（如果可用）
try:
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'DejaVu Sans', 'Arial Unicode MS', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
except:
    pass

# 尝试导入SPAIC，如果失败则使用简化版本
try:
    import spaic
    SPAIC_AVAILABLE = True
    print("SPAIC库已加载")
except ImportError:
    SPAIC_AVAILABLE = False
    print("警告: SPAIC库未安装，将使用简化模拟版本")

# 设置随机种子
np.random.seed(42)

class TemporalPatternGenerator:
    """生成简单的时序模式数据"""
    
    def __init__(self, pattern_length=50, num_patterns=3):
        """
        初始化模式生成器
        Args:
            pattern_length: 每个模式的长度（时间步）
            num_patterns: 模式数量
        """
        self.pattern_length = pattern_length
        self.num_patterns = num_patterns
        self.patterns = self._generate_patterns()
    
    def _generate_patterns(self):
        """生成不同的时序模式"""
        patterns = []
        
        # 模式1: 上升趋势
        pattern1 = np.linspace(0, 1, self.pattern_length)
        patterns.append(pattern1)
        
        # 模式2: 下降趋势
        pattern2 = np.linspace(1, 0, self.pattern_length)
        patterns.append(pattern2)
        
        # 模式3: 正弦波
        pattern3 = (np.sin(np.linspace(0, 4*np.pi, self.pattern_length)) + 1) / 2
        patterns.append(pattern3)
        
        return np.array(patterns)
    
    def generate_dataset(self, num_samples=200, noise_level=0.1):
        """
        生成数据集（优化版本，支持大数据集）
        Args:
            num_samples: 每个模式的样本数
            noise_level: 噪声水平
        Returns:
            data: 数据 [num_samples*num_patterns, pattern_length]
            labels: 标签 [num_samples*num_patterns]
        """
        total_samples = num_samples * self.num_patterns
        data = np.zeros((total_samples, self.pattern_length))
        labels = np.zeros(total_samples, dtype=np.int32)
        
        idx = 0
        for pattern_id in range(self.num_patterns):
            # 批量生成噪声，提高效率
            noise = np.random.normal(0, noise_level, (num_samples, self.pattern_length))
            noisy_patterns = self.patterns[pattern_id] + noise
            noisy_patterns = np.clip(noisy_patterns, 0, 1)  # 限制在[0,1]
            
            data[idx:idx+num_samples] = noisy_patterns
            labels[idx:idx+num_samples] = pattern_id
            idx += num_samples
        
        return data, labels


class SNNPatternRecognizer:
    """基于SPAIC的SNN时序模式识别器（兼容版本）"""
    
    def __init__(self, input_size=50, hidden_size=20, output_size=3, dt=1.0):
        """
        初始化SNN网络
        Args:
            input_size: 输入层大小（时间步数）
            hidden_size: 隐藏层神经元数量（优化：较小）
            output_size: 输出层大小（模式类别数）
            dt: 时间步长
        """
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.dt = dt
        
        # 改进的权重初始化（Xavier初始化）
        # 输入到隐藏层权重
        limit1 = np.sqrt(6.0 / (input_size + hidden_size))
        self.W1 = np.random.uniform(-limit1, limit1, (input_size, hidden_size))
        
        # 隐藏到输出层权重
        limit2 = np.sqrt(6.0 / (hidden_size + output_size))
        self.W2 = np.random.uniform(-limit2, limit2, (hidden_size, output_size))
        
        # 添加偏置
        self.b1 = np.zeros(hidden_size)
        self.b2 = np.zeros(output_size)
        
        # LIF神经元参数
        self.threshold = 0.5
        self.tau = 10.0  # 时间常数
        
        # 训练历史
        self.train_losses = []
        self.train_accuracies = []
    
    def encode_spike_train(self, data, max_rate=100.0):
        """
        将连续数据编码为脉冲序列（改进的泊松编码）
        Args:
            data: 输入数据 [time_steps]
            max_rate: 最大脉冲频率 (Hz)
        Returns:
            spike_train: 脉冲序列 [time_steps, input_size]
        """
        # 改进编码：使用更高的脉冲频率和更好的归一化
        # 将数据值转换为脉冲概率
        spike_prob = data * max_rate * self.dt / 1000.0  # 转换为每个时间步的脉冲概率
        spike_prob = np.clip(spike_prob, 0, 1)
        
        # 生成脉冲（泊松编码）- 每个时间步对应一个输入神经元
        spike_train = np.random.binomial(1, spike_prob[:, np.newaxis], size=(len(data), self.input_size))
        return spike_train
    
    def softmax(self, x):
        """Softmax函数"""
        exp_x = np.exp(x - np.max(x))  # 防止溢出
        return exp_x / np.sum(exp_x)
    
    def relu(self, x):
        """ReLU激活函数"""
        return np.maximum(0, x)
    
    def lif_neuron(self, input_current, v_init=0.0):
        """
        简化的LIF神经元模型
        Args:
            input_current: 输入电流
            v_init: 初始电压
        Returns:
            output: 神经元输出（脉冲计数）
        """
        v = v_init
        spike_count = 0
        
        for current in input_current:
            # LIF动力学
            dv_dt = (-v + current) / self.tau
            v += dv_dt * self.dt
            
            # 发放脉冲
            if v >= self.threshold:
                spike_count += 1
                v = 0.0  # 重置电压
            
            # 防止电压过低
            v = max(0.0, v)
        
        return spike_count
    
    def train(self, X_train, y_train, epochs=10, learning_rate=0.01, decay_rate=0.95):
        """
        训练网络（简化版本，用于演示）
        Args:
            X_train: 训练数据
            y_train: 训练标签
            epochs: 训练轮数
            learning_rate: 学习率
        """
        print("开始训练SNN网络...")
        print(f"训练样本数: {len(X_train)}, 训练轮数: {epochs}")
        
        num_samples = len(X_train)
        # 大数据集：每轮使用全部训练样本，保证充分迭代
        batch_size = num_samples  # 使用全量样本
        
        # 学习率衰减
        current_lr = learning_rate
        
        for epoch in range(epochs):
            # 学习率衰减
            if epoch > 0 and epoch % 5 == 0:
                current_lr *= decay_rate
                print(f"\n学习率衰减至: {current_lr:.6f}")
            
            epoch_loss = 0.0
            correct = 0
            
            # 随机打乱数据
            indices = np.random.permutation(num_samples)
            
            # 使用更多样本进行训练
            for batch_idx, idx in enumerate(indices[:batch_size]):
                sample = X_train[idx]
                label = y_train[idx]
                
                # 编码为脉冲序列
                spike_train = self.encode_spike_train(sample)
                
                # 改进的前向传播：使用更好的特征提取
                # 方法1：使用脉冲计数（时间平均）
                input_activity = np.sum(spike_train, axis=0) / len(sample)
                
                # 方法2：添加时序特征（差分特征）
                if len(sample) > 1:
                    diff_feature = np.diff(sample)
                    diff_padded = np.pad(diff_feature, (0, self.input_size - len(diff_feature)), 'constant')
                    input_activity = 0.7 * input_activity + 0.3 * diff_padded[:self.input_size]
                
                # 隐藏层：使用ReLU激活
                hidden_z = input_activity @ self.W1 + self.b1
                hidden_activity = self.relu(hidden_z)
                
                # 输出层：使用线性输出后softmax
                output_z = hidden_activity @ self.W2 + self.b2
                output_activity = self.softmax(output_z)
                
                # 计算损失（交叉熵损失）
                target = np.zeros(self.output_size)
                target[label] = 1.0
                # 交叉熵损失
                epsilon = 1e-15  # 防止log(0)
                output_activity_clipped = np.clip(output_activity, epsilon, 1 - epsilon)
                loss = -np.sum(target * np.log(output_activity_clipped))
                epoch_loss += loss
                
                # 预测
                pred = np.argmax(output_activity)
                if pred == label:
                    correct += 1
                
                # 改进的权重更新（使用梯度下降）
                # 输出层梯度
                output_error = output_activity - target
                
                # 更新W2和b2
                delta_W2 = current_lr * np.outer(hidden_activity, output_error)
                delta_b2 = current_lr * output_error
                self.W2 -= delta_W2  # 使用负梯度
                self.b2 -= delta_b2
                
                # 隐藏层梯度（反向传播）
                hidden_error = (output_error @ self.W2.T) * (hidden_activity > 0)  # ReLU导数
                
                # 更新W1和b1
                delta_W1 = current_lr * np.outer(input_activity, hidden_error)
                delta_b1 = current_lr * hidden_error
                self.W1 -= delta_W1
                self.b1 -= delta_b1
                
                # 权重裁剪（防止过大）
                self.W1 = np.clip(self.W1, -2, 2)
                self.W2 = np.clip(self.W2, -2, 2)
                self.b1 = np.clip(self.b1, -1, 1)
                self.b2 = np.clip(self.b2, -1, 1)
                
                # 每100个样本显示一次进度（大数据集）
                if (batch_idx + 1) % 100 == 0:
                    current_acc = correct / (batch_idx + 1)
                    current_loss = epoch_loss / (batch_idx + 1)
                    print(f"  Epoch {epoch+1}/{epochs}, 进度: {batch_idx+1}/{batch_size}, 准确率: {current_acc:.2%}, 损失: {current_loss:.4f}", end='\r')
            
            avg_loss = epoch_loss / batch_size
            accuracy = correct / batch_size
            
            self.train_losses.append(avg_loss)
            self.train_accuracies.append(accuracy)
            
            print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2%}        ")
    
    def predict(self, X_test):
        """
        预测测试数据（优化版本，使用向量化计算）
        Args:
            X_test: 测试数据
        Returns:
            predictions: 预测结果
        """
        predictions = []
        
        for i, sample in enumerate(X_test):
            # 编码为脉冲序列
            spike_train = self.encode_spike_train(sample)
            
            # 前向传播（使用与训练相同的方法）
            input_activity = np.sum(spike_train, axis=0) / len(sample)
            
            # 添加时序特征
            if len(sample) > 1:
                diff_feature = np.diff(sample)
                diff_padded = np.pad(diff_feature, (0, self.input_size - len(diff_feature)), 'constant')
                input_activity = 0.7 * input_activity + 0.3 * diff_padded[:self.input_size]
            
            hidden_z = input_activity @ self.W1 + self.b1
            hidden_activity = self.relu(hidden_z)
            
            output_z = hidden_activity @ self.W2 + self.b2
            output_activity = self.softmax(output_z)
            
            pred = np.argmax(output_activity)
            predictions.append(pred)
            
            # 显示预测进度（大数据集）
            if (i + 1) % 100 == 0:
                print(f"  预测进度: {i+1}/{len(X_test)}", end='\r')
        
        return np.array(predictions)


class Visualizer:
    """可视化工具类"""
    
    def __init__(self, output_dir='./results'):
        """
        初始化可视化器
        Args:
            output_dir: 输出目录
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_patterns(self, pattern_generator, filename='patterns.png'):
        """绘制原始模式"""
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        pattern_names = ['上升趋势', '下降趋势', '正弦波']
        
        for i, (ax, pattern, name) in enumerate(zip(axes, pattern_generator.patterns, pattern_names)):
            ax.plot(pattern, linewidth=2)
            ax.set_title(f'模式 {i+1}: {name}', fontsize=12)
            ax.set_xlabel('时间步')
            ax.set_ylabel('幅值')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, filename), dpi=100, bbox_inches='tight')
        plt.close()
        print(f"已保存模式图: {filename}")
    
    def plot_training_history(self, recognizer, filename='training_history.png'):
        """绘制训练历史"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # 损失曲线
        ax1.plot(recognizer.train_losses, 'b-', linewidth=2)
        ax1.set_title('训练损失', fontsize=14)
        ax1.set_xlabel('轮次')
        ax1.set_ylabel('损失值')
        ax1.grid(True, alpha=0.3)
        
        # 准确率曲线
        ax2.plot(recognizer.train_accuracies, 'g-', linewidth=2, marker='o', markersize=4)
        ax2.set_title('训练准确率', fontsize=14)
        ax2.set_xlabel('轮次')
        ax2.set_ylabel('准确率')
        ax2.set_ylim([0, 1])
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, filename), dpi=100, bbox_inches='tight')
        plt.close()
        print(f"已保存训练历史图: {filename}")
    
    def plot_confusion_matrix(self, y_true, y_pred, filename='confusion_matrix.png'):
        """绘制混淆矩阵"""
        from sklearn.metrics import confusion_matrix
        import seaborn as sns
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['模式1', '模式2', '模式3'],
                   yticklabels=['模式1', '模式2', '模式3'])
        plt.title('混淆矩阵', fontsize=14)
        plt.ylabel('真实标签')
        plt.xlabel('预测标签')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, filename), dpi=100, bbox_inches='tight')
        plt.close()
        print(f"已保存混淆矩阵: {filename}")
    
    def plot_sample_predictions(self, X_test, y_test, y_pred, pattern_generator, 
                                num_samples=6, filename='sample_predictions.png'):
        """绘制样本预测结果"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()
        
        pattern_names = ['上升趋势', '下降趋势', '正弦波']
        colors = ['blue', 'green', 'red']
        
        indices = np.random.choice(len(X_test), num_samples, replace=False)
        
        for i, idx in enumerate(indices):
            ax = axes[i]
            sample = X_test[idx]
            true_label = y_test[idx]
            pred_label = y_pred[idx]
            
            ax.plot(sample, color=colors[true_label], linewidth=2, alpha=0.7)
            title_text = f'真实: {pattern_names[true_label]}\n预测: {pattern_names[pred_label]}'
            if pred_label != true_label:
                title_text += ' (错误)'
                ax.set_title(title_text, fontsize=10, color='red')
            else:
                ax.set_title(title_text, fontsize=10)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, filename), dpi=100, bbox_inches='tight')
        plt.close()
        print(f"已保存样本预测图: {filename}")


def main():
    """主函数"""
    print("=" * 60)
    print("SPAIC平台 - SNN时序模式识别应用")
    print("=" * 60)
    print("\n训练参数配置 (优化版本):")
    print("  - 每个模式样本数: 2000")
    print("  - 总样本数: 6000")
    print("  - 隐藏层神经元数: 80")
    print("  - 训练轮数: 30")
    print("  - 每轮训练样本数: 全量(≈4800)")
    print("  - 初始学习率: 0.01 (每5轮衰减2%)")
    print("  - 激活函数: ReLU + Softmax")
    print("  - 损失函数: 交叉熵")
    print("  - 特征提取: 脉冲计数 + 时序差分")
    print("=" * 60)
    
    # 1. 生成数据
    print("\n[1/5] 生成时序模式数据（大数据集）...")
    pattern_gen = TemporalPatternGenerator(pattern_length=50, num_patterns=3)
    X, y = pattern_gen.generate_dataset(num_samples=2000, noise_level=0.05)  # 大数据集：2000个/模式，降低噪声
    
    # 划分训练集和测试集
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"训练集大小: {len(X_train)}, 测试集大小: {len(X_test)}")
    
    # 2. 创建SNN网络
    print("\n[2/5] 创建SNN网络...")
    recognizer = SNNPatternRecognizer(
        input_size=50,
        hidden_size=80,  # 增加隐藏层大小以提升表达能力
        output_size=3,
        dt=1.0
    )
    print("网络创建完成")
    
    # 3. 训练网络
    print("\n[3/5] 训练网络（优化版本）...")
    start_time = time.time()
    recognizer.train(X_train, y_train, epochs=30, learning_rate=0.01, decay_rate=0.98)  # 更多轮次，学习率衰减
    train_time = time.time() - start_time
    print(f"训练完成，耗时: {train_time:.2f}秒")
    
    # 4. 测试网络
    print("\n[4/5] 测试网络...")
    y_pred = recognizer.predict(X_test)
    accuracy = np.mean(y_pred == y_test)
    print(f"测试准确率: {accuracy:.2%}")
    
    # 5. 可视化结果
    print("\n[5/5] 生成可视化结果...")
    visualizer = Visualizer(output_dir='./results')
    
    # 绘制原始模式
    visualizer.plot_patterns(pattern_gen)
    
    # 绘制训练历史
    visualizer.plot_training_history(recognizer)
    
    # 绘制混淆矩阵
    visualizer.plot_confusion_matrix(y_test, y_pred)
    
    # 绘制样本预测
    visualizer.plot_sample_predictions(X_test, y_test, y_pred, pattern_gen)
    
    print("\n" + "=" * 60)
    print("所有任务完成！")
    print(f"结果已保存到 ./results/ 目录")
    print("=" * 60)


if __name__ == '__main__':
    main()

