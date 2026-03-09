import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import seaborn as sns
import os
from datetime import datetime
import cv2
import torchvision.models as models
from torch.utils.data import DataLoader
import sys
import json
import gc
from pathlib import Path

# === 字体配置 ===
plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False

# 禁用 Albumentations 版本更新警告
os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'

# 设置CUDA配置
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.enabled = True

# 设置环境变量以减少内存使用
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import warnings

warnings.filterwarnings('ignore')


class AttentionModule(nn.Module):
    """注意力机制模块"""

    def __init__(self, channels, reduction=16):
        super(AttentionModule, self).__init__()
        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )
        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 通道注意力
        ca = self.channel_attention(x)
        x = x * ca

        # 空间注意力
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        sa_input = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial_attention(sa_input)
        x = x * sa

        return x


class WeaklySupervisedClassifier(nn.Module):
    """弱监督分类器 - 使用注意力机制学习破损区域"""

    def __init__(self, num_classes=1, pretrained=True):
        super(WeaklySupervisedClassifier, self).__init__()

        # 使用更小的EfficientNet-B0来减少内存使用
        if pretrained:
            self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        else:
            self.backbone = models.efficientnet_b0(weights=None)

        # 获取特征维度
        in_features = self.backbone.classifier[1].in_features

        # 保存特征提取部分
        self.features = self.backbone.features

        # 分类头
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # 注意力模块
        self.attention = AttentionModule(in_features)

        # 简化分类头以减少参数
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes),
            nn.Sigmoid() if num_classes == 1 else nn.Softmax(dim=1)
        )

        # 简化破损区域定位头
        self.damage_locator = nn.Sequential(
            nn.Conv2d(in_features, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x, return_attention=False):
        # 特征提取
        features = self.features(x)

        # 应用注意力
        attended_features = self.attention(features)

        # 全局平均池化 + 分类
        pooled = self.avgpool(attended_features)
        pooled = torch.flatten(pooled, 1)
        classification = self.classifier(pooled)

        if return_attention:
            # 获取破损区域热力图
            damage_heatmap = self.damage_locator(attended_features)
            return classification, damage_heatmap
        else:
            return classification


class FocalLoss(nn.Module):
    """Focal Loss用于处理类别不平衡"""

    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss

        if self.reduction == 'mean':
            return torch.mean(F_loss)
        elif self.reduction == 'sum':
            return torch.sum(F_loss)
        else:
            return F_loss


class ContainerClassifier:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        # 修复设备设置问题
        if device == 'cuda' and torch.cuda.is_available():
            self.device = torch.device('cuda')
            # 清理GPU缓存
            torch.cuda.empty_cache()
            print(f"GPU内存使用情况: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")
        else:
            self.device = torch.device('cpu')
            print("使用CPU进行训练")

        self.model = WeaklySupervisedClassifier(num_classes=1).to(self.device)

        # 计算模型参数数量
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"模型参数数量: {total_params:,}")

        self.criterion = FocalLoss()
        self.optimizer = optim.AdamW(self.model.parameters(), lr=0.001, weight_decay=0.01)
        self.scheduler = None
        self.history = {
            'train_loss': [], 'train_acc': [],
            'test_loss': [], 'test_acc': [],
            'learning_rates': []
        }

    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            # 确保数据在正确的设备上
            data, target = data.to(self.device), target.to(self.device).unsqueeze(1)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()

            # 添加梯度裁剪防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            running_loss += loss.item()
            predicted = (output > 0.5).float()
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            # 定期清理内存
            if batch_idx % 10 == 0:
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
                gc.collect()

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def test(self, test_loader):
        """测试模型"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_outputs = []
        all_targets = []

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device).unsqueeze(1)
                output = self.model(data)
                loss = self.criterion(output, target)

                running_loss += loss.item()
                predicted = (output > 0.5).float()
                total += target.size(0)
                correct += predicted.eq(target).sum().item()

                all_outputs.extend(output.cpu().numpy())
                all_targets.extend(target.cpu().numpy())

        epoch_loss = running_loss / len(test_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc, all_outputs, all_targets

    def train(self, train_loader, test_loader, epochs=50, save_dir='模型结果'):
        """完整训练过程"""
        os.makedirs(save_dir, exist_ok=True)

        # 学习率调度器
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs)

        best_acc = 0.0
        patience = 10
        patience_counter = 0

        print("开始训练弱监督分类器...")
        print(f"使用设备: {self.device}")

        # 预热：先运行一个小的训练步骤确保一切正常
        print("进行预热检查...")
        try:
            with torch.no_grad():
                sample_data, sample_target = next(iter(train_loader))
                sample_data = sample_data.to(self.device)
                sample_output = self.model(sample_data)
                print(f"预热检查完成，输出形状: {sample_output.shape}")

                # 检查内存使用
                if self.device.type == 'cuda':
                    print(f"GPU内存使用: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")
        except Exception as e:
            print(f"预热检查失败: {e}")
            return

        for epoch in range(epochs):
            try:
                # 训练
                train_loss, train_acc = self.train_epoch(train_loader)

                # 测试
                test_loss, test_acc, _, _ = self.test(test_loader)

                # 更新学习率
                current_lr = self.optimizer.param_groups[0]['lr']
                self.scheduler.step()

                # 记录历史
                self.history['train_loss'].append(train_loss)
                self.history['train_acc'].append(train_acc)
                self.history['test_loss'].append(test_loss)
                self.history['test_acc'].append(test_acc)
                self.history['learning_rates'].append(current_lr)

                print(f'Epoch {epoch + 1}/{epochs}:')
                print(f'  训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%')
                print(f'  测试损失: {test_loss:.4f}, 测试准确率: {test_acc:.2f}%')
                print(f'  学习率: {current_lr:.6f}')

                # 早停和模型保存
                if test_acc > best_acc:
                    best_acc = test_acc
                    patience_counter = 0
                    torch.save(self.model.state_dict(),
                               os.path.join(save_dir, 'best_model.pth'))
                    print(f'  保存最佳模型，准确率: {best_acc:.2f}%')
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f'早停于第 {epoch + 1} 轮')
                        break

                # 每5个epoch清理一次内存
                if epoch % 5 == 0:
                    gc.collect()
                    if self.device.type == 'cuda':
                        torch.cuda.empty_cache()

            except RuntimeError as e:
                if "cuDNN" in str(e) or "CUDA" in str(e) or "memory" in str(e):
                    print(f"内存错误在第 {epoch + 1} 轮: {e}")
                    print("尝试使用CPU训练...")
                    # 切换到CPU
                    self.device = torch.device('cpu')
                    self.model = self.model.to(self.device)
                    print("已切换到CPU训练")
                    continue
                else:
                    raise e

        # 保存最终模型
        torch.save(self.model.state_dict(),
                   os.path.join(save_dir, 'final_model.pth'))

        # 生成训练可视化
        self.plot_training_history(save_dir)

    def plot_training_history(self, save_dir):
        """绘制训练历史图表"""
        if not self.history['train_loss']:
            print("没有训练历史数据可可视化")
            return

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

        # 损失曲线
        ax1.plot(self.history['train_loss'], label='训练损失', linewidth=2)
        ax1.plot(self.history['test_loss'], label='测试损失', linewidth=2)
        ax1.set_title('训练和测试损失', fontsize=14, fontweight='bold')
        ax1.set_xlabel('训练轮次')
        ax1.set_ylabel('损失值')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 准确率曲线
        ax2.plot(self.history['train_acc'], label='训练准确率', linewidth=2)
        ax2.plot(self.history['test_acc'], label='测试准确率', linewidth=2)
        ax2.set_title('训练和测试准确率', fontsize=14, fontweight='bold')
        ax2.set_xlabel('训练轮次')
        ax2.set_ylabel('准确率 (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 学习率变化
        ax3.plot(self.history['learning_rates'], color='red', linewidth=2)
        ax3.set_title('学习率变化', fontsize=14, fontweight='bold')
        ax3.set_xlabel('训练轮次')
        ax3.set_ylabel('学习率')
        ax3.grid(True, alpha=0.3)

        # 最终性能总结
        ax4.axis('off')
        final_train_acc = self.history['train_acc'][-1] if self.history['train_acc'] else 0
        final_test_acc = self.history['test_acc'][-1] if self.history['test_acc'] else 0
        best_test_acc = max(self.history['test_acc']) if self.history['test_acc'] else 0

        summary_text = f"""最终训练准确率: {final_train_acc:.2f}%
最终测试准确率: {final_test_acc:.2f}%
最佳测试准确率: {best_test_acc:.2f}%
总训练轮次: {len(self.history['train_loss'])}"""

        ax4.text(0.1, 0.5, summary_text, fontsize=12, va='center')
        ax4.set_title('训练结果总结', fontsize=14, fontweight='bold')

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, '训练过程可视化.png'),
                    bbox_inches='tight', dpi=200, facecolor='white')  # 降低DPI节省内存
        plt.close()

    def evaluate(self, test_loader, save_dir='模型结果'):
        """模型评估"""
        self.model.eval()
        all_predictions = []
        all_targets = []
        all_probabilities = []

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device).unsqueeze(1)
                output = self.model(data)

                all_predictions.extend((output > 0.5).float().cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                all_probabilities.extend(output.cpu().numpy())

        # 计算各项指标
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        accuracy = accuracy_score(all_targets, all_predictions)
        precision = precision_score(all_targets, all_predictions, average='binary', zero_division=0)
        recall = recall_score(all_targets, all_predictions, average='binary', zero_division=0)
        f1 = f1_score(all_targets, all_predictions, average='binary', zero_division=0)

        # 创建评估可视化
        self.create_evaluation_visualizations(
            all_targets, all_predictions, all_probabilities,
            accuracy, precision, recall, f1, save_dir
        )

        return accuracy, precision, recall, f1

    def create_evaluation_visualizations(self, targets, predictions, probabilities,
                                         accuracy, precision, recall, f1, save_dir):
        """创建评估可视化图表"""
        # 混淆矩阵
        cm = confusion_matrix(targets, predictions)

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))  # 减小图像尺寸

        # 1. 混淆矩阵热力图
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['无破损', '有破损'], yticklabels=['无破损', '有破损'], ax=ax1)
        ax1.set_title('混淆矩阵', fontsize=12, fontweight='bold')
        ax1.set_xlabel('预测标签')
        ax1.set_ylabel('真实标签')

        # 2. ROC曲线
        fpr, tpr, _ = roc_curve(targets, probabilities)
        roc_auc = roc_auc_score(targets, probabilities)

        ax2.plot(fpr, tpr, color='darkorange', lw=2,
                 label=f'ROC曲线 (AUC = {roc_auc:.3f})')
        ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax2.set_xlim([0.0, 1.0])
        ax2.set_ylim([0.0, 1.05])
        ax2.set_xlabel('假正率')
        ax2.set_ylabel('真正率')
        ax2.set_title('ROC曲线', fontsize=12, fontweight='bold')
        ax2.legend(loc="lower right")
        ax2.grid(True, alpha=0.3)

        # 3. 精确率-召回率曲线
        from sklearn.metrics import precision_recall_curve
        precision_vals, recall_vals, _ = precision_recall_curve(targets, probabilities)
        ax3.plot(recall_vals, precision_vals, color='green', lw=2)
        ax3.set_xlabel('召回率')
        ax3.set_ylabel('精确率')
        ax3.set_title('精确率-召回率曲线', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)

        # 4. 性能指标总结
        ax4.axis('off')
        metrics_text = f"""模型性能指标总结:

准确率: {accuracy:.4f}
精确率: {precision:.4f}
召回率: {recall:.4f}
F1分数: {f1:.4f}
AUC-ROC: {roc_auc:.4f}"""

        ax4.text(0.1, 0.5, metrics_text, fontsize=10, va='center')
        ax4.set_title('性能指标总结', fontsize=12, fontweight='bold')

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, '模型评估结果.png'),
                    bbox_inches='tight', dpi=200, facecolor='white')
        plt.close()

    def visualize_attention(self, test_loader, num_samples=3, save_dir='模型结果'):
        """可视化注意力热力图"""
        try:
            self.model.eval()

            # 获取一个批次的数据
            data_iter = iter(test_loader)
            data, targets = next(data_iter)

            # 确保不会超出批次大小的限制
            actual_num_samples = min(num_samples, data.size(0))
            if actual_num_samples < num_samples:
                print(
                    f"警告: 请求显示 {num_samples} 个样本，但批次大小只有 {data.size(0)}，将显示 {actual_num_samples} 个样本")

            # 只取前actual_num_samples个样本
            data = data[:actual_num_samples].to(self.device)
            targets = targets[:actual_num_samples]

            # 获取预测和注意力热力图
            with torch.no_grad():
                predictions, attention_maps = self.model(data, return_attention=True)

            # 创建可视化
            fig, axes = plt.subplots(actual_num_samples, 3, figsize=(15, 5 * actual_num_samples))
            if actual_num_samples == 1:
                axes = axes.reshape(1, -1)

            for i in range(actual_num_samples):
                # 原始图像
                img = data[i].cpu().permute(1, 2, 0).numpy()
                # 反标准化
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img = img * std + mean
                img = np.clip(img, 0, 1)

                # 注意力热力图
                attention_map = attention_maps[i, 0].cpu().numpy()
                attention_map = cv2.resize(attention_map, (img.shape[1], img.shape[0]))

                # 原始图像
                axes[i, 0].imshow(img)
                axes[i, 0].set_title(f'原始图像\n真实标签: {targets[i].item()}')
                axes[i, 0].axis('off')

                # 注意力热力图
                im = axes[i, 1].imshow(attention_map, cmap='hot')
                axes[i, 1].set_title(f'注意力热力图\n预测: {predictions[i].item():.3f}')
                axes[i, 1].axis('off')
                plt.colorbar(im, ax=axes[i, 1])

                # 叠加显示
                axes[i, 2].imshow(img)
                axes[i, 2].imshow(attention_map, cmap='hot', alpha=0.5)
                axes[i, 2].set_title('叠加显示')
                axes[i, 2].axis('off')

            plt.tight_layout()
            os.makedirs(save_dir, exist_ok=True)
            plt.savefig(os.path.join(save_dir, '注意力可视化.png'),
                        bbox_inches='tight', dpi=150, facecolor='white')
            plt.close()

            print(f"注意力可视化已保存到: {os.path.join(save_dir, '注意力可视化.png')}")

        except Exception as e:
            print(f"注意力可视化失败: {e}")
            import traceback
            traceback.print_exc()

    def predict_validation_set(self, val_df, save_dir='模型结果'):
        """对验证集进行预测并生成结果文件"""
        from shujv import WeaklySupervisedDataset
        import albumentations as A
        from albumentations.pytorch import ToTensorV2

        # 创建验证集变换
        val_transform = A.Compose([
            A.Resize(640, 640),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

        # 创建验证集数据集
        val_dataset = WeaklySupervisedDataset(val_df, transform=val_transform, is_training=False)
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2)

        self.model.eval()
        predictions = []
        image_paths = []

        with torch.no_grad():
            for data, paths in val_loader:
                data = data.to(self.device)
                output = self.model(data)
                pred = (output > 0.5).float().cpu().numpy()
                predictions.extend(pred)
                image_paths.extend(paths)

        # 创建结果DataFrame
        results = []
        for path, pred in zip(image_paths, predictions):
            image_id = Path(path).stem
            has_damage = int(pred[0])
            results.append({
                'image_id': image_id,
                'has_damage': has_damage
            })

        result_df = pd.DataFrame(results)
        result_file = os.path.join(save_dir, 'validation_predictions.csv')
        result_df.to_csv(result_file, index=False)
        print(f"验证集预测结果已保存到: {result_file}")

        return result_df


def create_data_loaders():
    """创建数据加载器 - 使用shujv.py中定义的类"""
    try:
        # 添加当前目录到路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        sys.path.append(current_dir)

        # 导入shujv.py中的类
        from shujv import ContainerDataPreprocessor, WeaklySupervisedDataset

        # 创建数据预处理器
        data_path = r"D:\Users\ninet\Zuomian\MathorCup\MathorCup A2\data3713"
        preprocessor = ContainerDataPreprocessor(data_path)

        # 加载数据
        df = preprocessor.load_and_analyze_data()
        train_df, test_df, val_df = preprocessor.split_data()

        # 创建数据增强流水线
        train_transform, test_transform = preprocessor.create_augmentation_pipeline()

        # 创建数据集和数据加载器 - 进一步减小批量大小
        train_dataset = WeaklySupervisedDataset(train_df, transform=train_transform, is_training=True)
        test_dataset = WeaklySupervisedDataset(test_df, transform=test_transform, is_training=True)

        # 使用更小的批量大小
        train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0)
        test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False, num_workers=0)

        print("数据加载器创建成功！")
        print(f"训练集大小: {len(train_dataset)}")
        print(f"测试集大小: {len(test_dataset)}")
        print(f"验证集大小: {len(val_df)}")

        return train_loader, test_loader, val_df

    except Exception as e:
        print(f"创建数据加载器时出错: {e}")
        import traceback
        traceback.print_exc()
        print("请确保shujv.py已正确运行并定义了ContainerDataPreprocessor和WeaklySupervisedDataset类")
        return None, None, None


# 主函数
if __name__ == "__main__":
    # 强制垃圾回收
    gc.collect()

    # 初始化分类器
    classifier = ContainerClassifier()

    print("弱监督分类模型代码定义完成！")
    print("使用轻量级EfficientNet-B0模型以减少内存使用")

    # 读取data_info.json文件（如果存在）
    try:
        with open('data_info.json', 'r', encoding='utf-8') as f:
            data_info = json.load(f)
        print("数据信息:")
        print(f"  总样本数: {data_info['total_samples']}")
        print(f"  训练集大小: {data_info['train_size']}")
        print(f"  测试集大小: {data_info['test_size']}")
        print(f"  验证集大小: {data_info['val_size']}")
        print(f"  有破损样本: {data_info['damaged_samples']}")
        print(f"  类别映射: {data_info['class_names']}")
    except FileNotFoundError:
        print("未找到data_info.json文件，请先运行shujv.py")

    # 创建数据加载器
    print("正在创建数据加载器...")
    train_loader, test_loader, val_df = create_data_loaders()

    if train_loader is not None and test_loader is not None:
        # 开始训练
        print("开始训练模型...")
        classifier.train(train_loader, test_loader, epochs=30)  # 减少训练轮次

        # 评估模型
        accuracy, precision, recall, f1 = classifier.evaluate(test_loader)
        print(f"模型评估结果: 准确率={accuracy:.4f}, 精确率={precision:.4f}, 召回率={recall:.4f}, F1={f1:.4f}")

        # 可视化注意力
        classifier.visualize_attention(test_loader, num_samples=3)

        # 对验证集进行预测
        if val_df is not None:
            print("开始对验证集进行预测...")
            val_results = classifier.predict_validation_set(val_df)
            print(f"验证集预测完成，共预测 {len(val_results)} 张图像")

        print("训练完成！结果保存在'模型结果'文件夹中")
    else:
        print("无法创建数据加载器，请检查shujv.py是否正确配置并运行")
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.optim.lr_scheduler import CosineAnnealingLR
# import torch.nn.functional as F
# import matplotlib.pyplot as plt
# import pandas as pd
# import numpy as np
# from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
# import seaborn as sns
# import os
# from datetime import datetime
# import cv2
# import torchvision.models as models
# from torch.utils.data import DataLoader
# import sys
# import json
# import gc
# from pathlib import Path
#
# # === 字体配置 ===
# plt.rcParams['font.family'] = 'SimHei'
# plt.rcParams['axes.unicode_minus'] = False
#
# # 禁用 Albumentations 版本更新警告
# os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'
#
# # 设置CUDA配置
# torch.backends.cudnn.benchmark = True
# torch.backends.cudnn.deterministic = False
# torch.backends.cudnn.enabled = True
#
# # 设置环境变量以减少内存使用
# os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
#
# import warnings
#
# warnings.filterwarnings('ignore')
#
#
# class AttentionModule(nn.Module):
#     """注意力机制模块"""
#
#     def __init__(self, channels, reduction=16):
#         super(AttentionModule, self).__init__()
#         # 通道注意力
#         self.channel_attention = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(channels, channels // reduction, 1, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(channels // reduction, channels, 1, bias=False),
#             nn.Sigmoid()
#         )
#         # 空间注意力
#         self.spatial_attention = nn.Sequential(
#             nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         # 通道注意力
#         ca = self.channel_attention(x)
#         x = x * ca
#
#         # 空间注意力
#         avg_out = torch.mean(x, dim=1, keepdim=True)
#         max_out, _ = torch.max(x, dim=1, keepdim=True)
#         sa_input = torch.cat([avg_out, max_out], dim=1)
#         sa = self.spatial_attention(sa_input)
#         x = x * sa
#
#         return x
#
#
# class WeaklySupervisedClassifier(nn.Module):
#     """弱监督分类器 - 使用注意力机制学习破损区域"""
#
#     def __init__(self, num_classes=1, pretrained=True):
#         super(WeaklySupervisedClassifier, self).__init__()
#
#         # 使用更小的EfficientNet-B0来减少内存使用
#         if pretrained:
#             self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
#         else:
#             self.backbone = models.efficientnet_b0(weights=None)
#
#         # 获取特征维度
#         in_features = self.backbone.classifier[1].in_features
#
#         # 保存特征提取部分
#         self.features = self.backbone.features
#
#         # 分类头
#         self.avgpool = nn.AdaptiveAvgPool2d(1)
#
#         # 注意力模块
#         self.attention = AttentionModule(in_features)
#
#         # 简化分类头以减少参数
#         self.classifier = nn.Sequential(
#             nn.Dropout(0.2),
#             nn.Linear(in_features, 256),
#             nn.ReLU(inplace=True),
#             nn.BatchNorm1d(256),
#             nn.Dropout(0.1),
#             nn.Linear(256, num_classes),
#             nn.Sigmoid() if num_classes == 1 else nn.Softmax(dim=1)
#         )
#
#         # 简化破损区域定位头
#         self.damage_locator = nn.Sequential(
#             nn.Conv2d(in_features, 128, 3, padding=1),
#             nn.BatchNorm2d(128),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(128, 64, 3, padding=1),
#             nn.BatchNorm2d(64),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(64, 1, 1),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x, return_attention=False):
#         # 特征提取
#         features = self.features(x)
#
#         # 应用注意力
#         attended_features = self.attention(features)
#
#         # 全局平均池化 + 分类
#         pooled = self.avgpool(attended_features)
#         pooled = torch.flatten(pooled, 1)
#         classification = self.classifier(pooled)
#
#         if return_attention:
#             # 获取破损区域热力图
#             damage_heatmap = self.damage_locator(attended_features)
#             return classification, damage_heatmap
#         else:
#             return classification
#
#
# class FocalLoss(nn.Module):
#     """Focal Loss用于处理类别不平衡"""
#
#     def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
#         super(FocalLoss, self).__init__()
#         self.alpha = alpha
#         self.gamma = gamma
#         self.reduction = reduction
#
#     def forward(self, inputs, targets):
#         BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
#         pt = torch.exp(-BCE_loss)
#         F_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
#
#         if self.reduction == 'mean':
#             return torch.mean(F_loss)
#         elif self.reduction == 'sum':
#             return torch.sum(F_loss)
#         else:
#             return F_loss
#
#
# class ContainerClassifier:
#     def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
#         # 修复设备设置问题
#         if device == 'cuda' and torch.cuda.is_available():
#             self.device = torch.device('cuda')
#             # 清理GPU缓存
#             torch.cuda.empty_cache()
#             print(f"GPU内存使用情况: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")
#         else:
#             self.device = torch.device('cpu')
#             print("使用CPU进行训练")
#
#         self.model = WeaklySupervisedClassifier(num_classes=1).to(self.device)
#
#         # 计算模型参数数量
#         total_params = sum(p.numel() for p in self.model.parameters())
#         print(f"模型参数数量: {total_params:,}")
#
#         self.criterion = FocalLoss()
#         self.optimizer = optim.AdamW(self.model.parameters(), lr=0.001, weight_decay=0.01)
#         self.scheduler = None
#         self.history = {
#             'train_loss': [], 'train_acc': [],
#             'test_loss': [], 'test_acc': [],
#             'learning_rates': []
#         }
#
#     def train_epoch(self, train_loader):
#         """训练一个epoch"""
#         self.model.train()
#         running_loss = 0.0
#         correct = 0
#         total = 0
#
#         for batch_idx, (data, target) in enumerate(train_loader):
#             # 确保数据在正确的设备上
#             data, target = data.to(self.device), target.to(self.device).unsqueeze(1)
#
#             self.optimizer.zero_grad()
#             output = self.model(data)
#             loss = self.criterion(output, target)
#             loss.backward()
#
#             # 添加梯度裁剪防止梯度爆炸
#             torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
#
#             self.optimizer.step()
#
#             running_loss += loss.item()
#             predicted = (output > 0.5).float()
#             total += target.size(0)
#             correct += predicted.eq(target).sum().item()
#
#             # 定期清理内存
#             if batch_idx % 10 == 0:
#                 if self.device.type == 'cuda':
#                     torch.cuda.empty_cache()
#                 gc.collect()
#
#         epoch_loss = running_loss / len(train_loader)
#         epoch_acc = 100. * correct / total
#
#         return epoch_loss, epoch_acc
#
#     def test(self, test_loader):
#         """测试模型"""
#         self.model.eval()
#         running_loss = 0.0
#         correct = 0
#         total = 0
#         all_outputs = []
#         all_targets = []
#
#         with torch.no_grad():
#             for data, target in test_loader:
#                 data, target = data.to(self.device), target.to(self.device).unsqueeze(1)
#                 output = self.model(data)
#                 loss = self.criterion(output, target)
#
#                 running_loss += loss.item()
#                 predicted = (output > 0.5).float()
#                 total += target.size(0)
#                 correct += predicted.eq(target).sum().item()
#
#                 all_outputs.extend(output.cpu().numpy())
#                 all_targets.extend(target.cpu().numpy())
#
#         epoch_loss = running_loss / len(test_loader)
#         epoch_acc = 100. * correct / total
#
#         return epoch_loss, epoch_acc, all_outputs, all_targets
#
#     def train(self, train_loader, test_loader, epochs=50, save_dir='模型结果'):
#         """完整训练过程"""
#         os.makedirs(save_dir, exist_ok=True)
#
#         # 学习率调度器
#         self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs)
#
#         best_acc = 0.0
#         patience = 10
#         patience_counter = 0
#
#         print("开始训练弱监督分类器...")
#         print(f"使用设备: {self.device}")
#
#         # 预热：先运行一个小的训练步骤确保一切正常
#         print("进行预热检查...")
#         try:
#             with torch.no_grad():
#                 sample_data, sample_target = next(iter(train_loader))
#                 sample_data = sample_data.to(self.device)
#                 sample_output = self.model(sample_data)
#                 print(f"预热检查完成，输出形状: {sample_output.shape}")
#
#                 # 检查内存使用
#                 if self.device.type == 'cuda':
#                     print(f"GPU内存使用: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")
#         except Exception as e:
#             print(f"预热检查失败: {e}")
#             return
#
#         for epoch in range(epochs):
#             try:
#                 # 训练
#                 train_loss, train_acc = self.train_epoch(train_loader)
#
#                 # 测试
#                 test_loss, test_acc, _, _ = self.test(test_loader)
#
#                 # 更新学习率
#                 current_lr = self.optimizer.param_groups[0]['lr']
#                 self.scheduler.step()
#
#                 # 记录历史
#                 self.history['train_loss'].append(train_loss)
#                 self.history['train_acc'].append(train_acc)
#                 self.history['test_loss'].append(test_loss)
#                 self.history['test_acc'].append(test_acc)
#                 self.history['learning_rates'].append(current_lr)
#
#                 print(f'Epoch {epoch + 1}/{epochs}:')
#                 print(f'  训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%')
#                 print(f'  测试损失: {test_loss:.4f}, 测试准确率: {test_acc:.2f}%')
#                 print(f'  学习率: {current_lr:.6f}')
#
#                 # 早停和模型保存
#                 if test_acc > best_acc:
#                     best_acc = test_acc
#                     patience_counter = 0
#                     torch.save(self.model.state_dict(),
#                                os.path.join(save_dir, 'best_model.pth'))
#                     print(f'  保存最佳模型，准确率: {best_acc:.2f}%')
#                 else:
#                     patience_counter += 1
#                     if patience_counter >= patience:
#                         print(f'早停于第 {epoch + 1} 轮')
#                         break
#
#                 # 每5个epoch清理一次内存
#                 if epoch % 5 == 0:
#                     gc.collect()
#                     if self.device.type == 'cuda':
#                         torch.cuda.empty_cache()
#
#             except RuntimeError as e:
#                 if "cuDNN" in str(e) or "CUDA" in str(e) or "memory" in str(e):
#                     print(f"内存错误在第 {epoch + 1} 轮: {e}")
#                     print("尝试使用CPU训练...")
#                     # 切换到CPU
#                     self.device = torch.device('cpu')
#                     self.model = self.model.to(self.device)
#                     print("已切换到CPU训练")
#                     continue
#                 else:
#                     raise e
#
#         # 保存最终模型
#         torch.save(self.model.state_dict(),
#                    os.path.join(save_dir, 'final_model.pth'))
#
#         # 生成训练可视化
#         self.plot_training_history(save_dir)
#
#     def plot_training_history(self, save_dir):
#         """绘制训练历史图表"""
#         if not self.history['train_loss']:
#             print("没有训练历史数据可可视化")
#             return
#
#         fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
#
#         # 损失曲线
#         ax1.plot(self.history['train_loss'], label='训练损失', linewidth=2)
#         ax1.plot(self.history['test_loss'], label='测试损失', linewidth=2)
#         ax1.set_title('训练和测试损失', fontsize=14, fontweight='bold')
#         ax1.set_xlabel('训练轮次')
#         ax1.set_ylabel('损失值')
#         ax1.legend()
#         ax1.grid(True, alpha=0.3)
#
#         # 准确率曲线
#         ax2.plot(self.history['train_acc'], label='训练准确率', linewidth=2)
#         ax2.plot(self.history['test_acc'], label='测试准确率', linewidth=2)
#         ax2.set_title('训练和测试准确率', fontsize=14, fontweight='bold')
#         ax2.set_xlabel('训练轮次')
#         ax2.set_ylabel('准确率 (%)')
#         ax2.legend()
#         ax2.grid(True, alpha=0.3)
#
#         # 学习率变化
#         ax3.plot(self.history['learning_rates'], color='red', linewidth=2)
#         ax3.set_title('学习率变化', fontsize=14, fontweight='bold')
#         ax3.set_xlabel('训练轮次')
#         ax3.set_ylabel('学习率')
#         ax3.grid(True, alpha=0.3)
#
#         # 最终性能总结
#         ax4.axis('off')
#         final_train_acc = self.history['train_acc'][-1] if self.history['train_acc'] else 0
#         final_test_acc = self.history['test_acc'][-1] if self.history['test_acc'] else 0
#         best_test_acc = max(self.history['test_acc']) if self.history['test_acc'] else 0
#
#         summary_text = f"""最终训练准确率: {final_train_acc:.2f}%
# 最终测试准确率: {final_test_acc:.2f}%
# 最佳测试准确率: {best_test_acc:.2f}%
# 总训练轮次: {len(self.history['train_loss'])}"""
#
#         ax4.text(0.1, 0.5, summary_text, fontsize=12, va='center')
#         ax4.set_title('训练结果总结', fontsize=14, fontweight='bold')
#
#         plt.tight_layout()
#         plt.savefig(os.path.join(save_dir, '训练过程可视化.png'),
#                     bbox_inches='tight', dpi=200, facecolor='white')  # 降低DPI节省内存
#         plt.close()
#
#     def evaluate(self, test_loader, save_dir='模型结果'):
#         """模型评估"""
#         self.model.eval()
#         all_predictions = []
#         all_targets = []
#         all_probabilities = []
#
#         with torch.no_grad():
#             for data, target in test_loader:
#                 data, target = data.to(self.device), target.to(self.device).unsqueeze(1)
#                 output = self.model(data)
#
#                 all_predictions.extend((output > 0.5).float().cpu().numpy())
#                 all_targets.extend(target.cpu().numpy())
#                 all_probabilities.extend(output.cpu().numpy())
#
#         # 计算各项指标
#         from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
#
#         accuracy = accuracy_score(all_targets, all_predictions)
#         precision = precision_score(all_targets, all_predictions, average='binary', zero_division=0)
#         recall = recall_score(all_targets, all_predictions, average='binary', zero_division=0)
#         f1 = f1_score(all_targets, all_predictions, average='binary', zero_division=0)
#
#         # 创建评估可视化
#         self.create_evaluation_visualizations(
#             all_targets, all_predictions, all_probabilities,
#             accuracy, precision, recall, f1, save_dir
#         )
#
#         return accuracy, precision, recall, f1
#
#     def create_evaluation_visualizations(self, targets, predictions, probabilities,
#                                          accuracy, precision, recall, f1, save_dir):
#         """创建评估可视化图表"""
#         # 混淆矩阵
#         cm = confusion_matrix(targets, predictions)
#
#         fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))  # 减小图像尺寸
#
#         # 1. 混淆矩阵热力图
#         sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#                     xticklabels=['无破损', '有破损'], yticklabels=['无破损', '有破损'], ax=ax1)
#         ax1.set_title('混淆矩阵', fontsize=12, fontweight='bold')
#         ax1.set_xlabel('预测标签')
#         ax1.set_ylabel('真实标签')
#
#         # 2. ROC曲线
#         fpr, tpr, _ = roc_curve(targets, probabilities)
#         roc_auc = roc_auc_score(targets, probabilities)
#
#         ax2.plot(fpr, tpr, color='darkorange', lw=2,
#                  label=f'ROC曲线 (AUC = {roc_auc:.3f})')
#         ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
#         ax2.set_xlim([0.0, 1.0])
#         ax2.set_ylim([0.0, 1.05])
#         ax2.set_xlabel('假正率')
#         ax2.set_ylabel('真正率')
#         ax2.set_title('ROC曲线', fontsize=12, fontweight='bold')
#         ax2.legend(loc="lower right")
#         ax2.grid(True, alpha=0.3)
#
#         # 3. 精确率-召回率曲线
#         from sklearn.metrics import precision_recall_curve
#         precision_vals, recall_vals, _ = precision_recall_curve(targets, probabilities)
#         ax3.plot(recall_vals, precision_vals, color='green', lw=2)
#         ax3.set_xlabel('召回率')
#         ax3.set_ylabel('精确率')
#         ax3.set_title('精确率-召回率曲线', fontsize=12, fontweight='bold')
#         ax3.grid(True, alpha=0.3)
#
#         # 4. 性能指标总结
#         ax4.axis('off')
#         metrics_text = f"""模型性能指标总结:
#
# 准确率: {accuracy:.4f}
# 精确率: {precision:.4f}
# 召回率: {recall:.4f}
# F1分数: {f1:.4f}
# AUC-ROC: {roc_auc:.4f}"""
#
#         ax4.text(0.1, 0.5, metrics_text, fontsize=10, va='center')
#         ax4.set_title('性能指标总结', fontsize=12, fontweight='bold')
#
#         plt.tight_layout()
#         plt.savefig(os.path.join(save_dir, '模型评估结果.png'),
#                     bbox_inches='tight', dpi=200, facecolor='white')
#         plt.close()
#
#     def predict_validation_set(self, val_df, save_dir='模型结果'):
#         """对验证集进行预测并生成结果文件"""
#         from shujv import WeaklySupervisedDataset
#         import albumentations as A
#         from albumentations.pytorch import ToTensorV2
#
#         # 创建验证集变换
#         val_transform = A.Compose([
#             A.Resize(640, 640),
#             A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#             ToTensorV2(),
#         ])
#
#         # 创建验证集数据集
#         val_dataset = WeaklySupervisedDataset(val_df, transform=val_transform, is_training=False)
#         val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2)
#
#         self.model.eval()
#         predictions = []
#         image_paths = []
#
#         with torch.no_grad():
#             for data, paths in val_loader:
#                 data = data.to(self.device)
#                 output = self.model(data)
#                 pred = (output > 0.5).float().cpu().numpy()
#                 predictions.extend(pred)
#                 image_paths.extend(paths)
#
#         # 创建结果DataFrame
#         results = []
#         for path, pred in zip(image_paths, predictions):
#             image_id = Path(path).stem
#             has_damage = int(pred[0])
#             results.append({
#                 'image_id': image_id,
#                 'has_damage': has_damage
#             })
#
#         result_df = pd.DataFrame(results)
#         result_file = os.path.join(save_dir, 'validation_predictions.csv')
#         result_df.to_csv(result_file, index=False)
#         print(f"验证集预测结果已保存到: {result_file}")
#
#         return result_df
#
#
# def create_data_loaders():
#     """创建数据加载器 - 使用shujv.py中定义的类"""
#     try:
#         # 添加当前目录到路径
#         current_dir = os.path.dirname(os.path.abspath(__file__))
#         sys.path.append(current_dir)
#
#         # 导入shujv.py中的类
#         from shujv import ContainerDataPreprocessor, WeaklySupervisedDataset
#
#         # 创建数据预处理器
#         data_path = r"D:\Users\ninet\Zuomian\MathorCup\MathorCup A2\data3713"
#         preprocessor = ContainerDataPreprocessor(data_path)
#
#         # 加载数据
#         df = preprocessor.load_and_analyze_data()
#         train_df, test_df, val_df = preprocessor.split_data()
#
#         # 创建数据增强流水线
#         train_transform, test_transform = preprocessor.create_augmentation_pipeline()
#
#         # 创建数据集和数据加载器 - 进一步减小批量大小
#         train_dataset = WeaklySupervisedDataset(train_df, transform=train_transform, is_training=True)
#         test_dataset = WeaklySupervisedDataset(test_df, transform=test_transform, is_training=True)
#
#         # 使用更小的批量大小
#         train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0)
#         test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False, num_workers=0)
#
#         print("数据加载器创建成功！")
#         print(f"训练集大小: {len(train_dataset)}")
#         print(f"测试集大小: {len(test_dataset)}")
#         print(f"验证集大小: {len(val_df)}")
#
#         return train_loader, test_loader, val_df
#
#     except Exception as e:
#         print(f"创建数据加载器时出错: {e}")
#         import traceback
#         traceback.print_exc()
#         print("请确保shujv.py已正确运行并定义了ContainerDataPreprocessor和WeaklySupervisedDataset类")
#         return None, None, None
#
#
# # 主函数
# if __name__ == "__main__":
#     # 强制垃圾回收
#     gc.collect()
#
#     # 初始化分类器
#     classifier = ContainerClassifier()
#
#     print("弱监督分类模型代码定义完成！")
#     print("使用轻量级EfficientNet-B0模型以减少内存使用")
#
#     # 读取data_info.json文件（如果存在）
#     try:
#         with open('data_info.json', 'r', encoding='utf-8') as f:
#             data_info = json.load(f)
#         print("数据信息:")
#         print(f"  总样本数: {data_info['total_samples']}")
#         print(f"  训练集大小: {data_info['train_size']}")
#         print(f"  测试集大小: {data_info['test_size']}")
#         print(f"  验证集大小: {data_info['val_size']}")
#         print(f"  有破损样本: {data_info['damaged_samples']}")
#         print(f"  类别映射: {data_info['class_names']}")
#     except FileNotFoundError:
#         print("未找到data_info.json文件，请先运行shujv.py")
#
#     # 创建数据加载器
#     print("正在创建数据加载器...")
#     train_loader, test_loader, val_df = create_data_loaders()
#
#     if train_loader is not None and test_loader is not None:
#         # 开始训练
#         print("开始训练模型...")
#         classifier.train(train_loader, test_loader, epochs=30)  # 减少训练轮次
#
#         # 评估模型
#         accuracy, precision, recall, f1 = classifier.evaluate(test_loader)
#         print(f"模型评估结果: 准确率={accuracy:.4f}, 精确率={precision:.4f}, 召回率={recall:.4f}, F1={f1:.4f}")
#
#         # 可视化注意力
#         classifier.visualize_attention(test_loader, num_samples=3)
#
#         # 对验证集进行预测
#         if val_df is not None:
#             print("开始对验证集进行预测...")
#             val_results = classifier.predict_validation_set(val_df)
#             print(f"验证集预测完成，共预测 {len(val_results)} 张图像")
#
#         print("训练完成！结果保存在'模型结果'文件夹中")
#     else:
#         print("无法创建数据加载器，请检查shujv.py是否正确配置并运行")