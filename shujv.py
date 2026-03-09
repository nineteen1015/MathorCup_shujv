import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import os
import json
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import warnings

# 禁用 Albumentations 版本更新警告
os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'
warnings.filterwarnings('ignore')

# === 字体配置 ===
plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False


class ContainerDataPreprocessor:
    def __init__(self, data_path):
        self.data_path = Path(data_path)
        # 根据实际数据结构调整路径
        self.train_images_dir = self.data_path / 'images' / 'train'
        self.test_images_dir = self.data_path / 'images' / 'test'
        self.val_images_dir = self.data_path / 'val-images'  # 新增验证集路径
        self.train_labels_dir = self.data_path / 'labels' / 'train'
        self.test_labels_dir = self.data_path / 'labels' / 'test'
        self.df = None
        self.train_df = None
        self.test_df = None
        self.val_df = None  # 新增验证集数据框
        # 类别映射
        self.class_names = {0: 'dent', 1: 'hole', 2: 'rusty'}

    def load_and_analyze_data(self):
        """加载并分析数据集"""
        print("=== 数据加载与统计分析 ===")

        # 分别获取训练集、测试集和验证集图像文件
        train_image_files = list(self.train_images_dir.glob('*.jpg')) + list(self.train_images_dir.glob('*.png'))
        test_image_files = list(self.test_images_dir.glob('*.jpg')) + list(self.test_images_dir.glob('*.png'))
        val_image_files = list(self.val_images_dir.glob('*.jpg')) + list(self.val_images_dir.glob('*.png'))

        print(f"找到训练集图像: {len(train_image_files)} 张")
        print(f"找到测试集图像: {len(test_image_files)} 张")
        print(f"找到验证集图像: {len(val_image_files)} 张")

        # 构建训练集数据框
        train_data = []
        for img_path in train_image_files:
            image_id = img_path.stem
            label_path = self.train_labels_dir / f"{image_id}.txt"

            # 读取图像获取尺寸
            image = cv2.imread(str(img_path))
            if image is None:
                print(f"警告：无法读取图像 {img_path}")
                continue

            img_height, img_width = image.shape[:2]

            # 检查标签文件是否存在且有内容
            has_damage = False
            damage_classes = []
            bbox_info = []

            if label_path.exists() and os.path.getsize(label_path) > 0:
                has_damage = True
                with open(label_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            damage_classes.append(class_id)

                            # 解析边界框信息
                            x_center, y_center, width, height = map(float, parts[1:5])
                            bbox_info.append({
                                'class_id': class_id,
                                'class_name': self.class_names.get(class_id, f'class_{class_id}'),
                                'x_center': x_center,
                                'y_center': y_center,
                                'width': width,
                                'height': height,
                                # 计算绝对坐标（用于可视化）
                                'x_center_abs': x_center * img_width,
                                'y_center_abs': y_center * img_height,
                                'width_abs': width * img_width,
                                'height_abs': height * img_height
                            })

            train_data.append({
                'image_id': image_id,
                'image_path': str(img_path),
                'has_damage': has_damage,
                'damage_classes': damage_classes,
                'bbox_info': bbox_info,
                'img_width': img_width,
                'img_height': img_height,
                'num_boxes': len(damage_classes) if has_damage else 0,
                'dataset': 'train'
            })

        # 构建测试集数据框
        test_data = []
        for img_path in test_image_files:
            image_id = img_path.stem
            label_path = self.test_labels_dir / f"{image_id}.txt"

            # 读取图像获取尺寸
            image = cv2.imread(str(img_path))
            if image is None:
                print(f"警告：无法读取图像 {img_path}")
                continue

            img_height, img_width = image.shape[:2]

            # 检查标签文件是否存在且有内容
            has_damage = False
            damage_classes = []
            bbox_info = []

            if label_path.exists() and os.path.getsize(label_path) > 0:
                has_damage = True
                with open(label_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            damage_classes.append(class_id)

                            # 解析边界框信息
                            x_center, y_center, width, height = map(float, parts[1:5])
                            bbox_info.append({
                                'class_id': class_id,
                                'class_name': self.class_names.get(class_id, f'class_{class_id}'),
                                'x_center': x_center,
                                'y_center': y_center,
                                'width': width,
                                'height': height,
                                # 计算绝对坐标（用于可视化）
                                'x_center_abs': x_center * img_width,
                                'y_center_abs': y_center * img_height,
                                'width_abs': width * img_width,
                                'height_abs': height * img_height
                            })

            test_data.append({
                'image_id': image_id,
                'image_path': str(img_path),
                'has_damage': has_damage,
                'damage_classes': damage_classes,
                'bbox_info': bbox_info,
                'img_width': img_width,
                'img_height': img_height,
                'num_boxes': len(damage_classes) if has_damage else 0,
                'dataset': 'test'
            })

        # 构建验证集数据框（无标签）
        val_data = []
        for img_path in val_image_files:
            image_id = img_path.stem

            # 读取图像获取尺寸
            image = cv2.imread(str(img_path))
            if image is None:
                print(f"警告：无法读取图像 {img_path}")
                continue

            img_height, img_width = image.shape[:2]

            # 验证集没有标签文件，默认为无破损
            val_data.append({
                'image_id': image_id,
                'image_path': str(img_path),
                'has_damage': False,  # 验证集需要模型预测
                'damage_classes': [],
                'bbox_info': [],
                'img_width': img_width,
                'img_height': img_height,
                'num_boxes': 0,
                'dataset': 'val'
            })

        # 合并数据
        self.train_df = pd.DataFrame(train_data)
        self.test_df = pd.DataFrame(test_data)
        self.val_df = pd.DataFrame(val_data)
        self.df = pd.concat([self.train_df, self.test_df, self.val_df], ignore_index=True)

        # 数据基本信息
        print(f"总样本数: {len(self.df)}")
        print(f"训练集样本数: {len(self.train_df)}")
        print(f"测试集样本数: {len(self.test_df)}")
        print(f"验证集样本数: {len(self.val_df)}")
        print(f"有破损样本: {self.df['has_damage'].sum()}")

        # 破损类别分布
        if self.df['has_damage'].sum() > 0:
            all_classes = []
            for classes in self.df[self.df['has_damage']]['damage_classes']:
                all_classes.extend(classes)

            class_dist = pd.Series(all_classes).value_counts().sort_index()
            print("\n破损类别分布:")
            for class_id, count in class_dist.items():
                class_name = self.class_names.get(class_id, f'class_{class_id}')
                print(f"  {class_name}: {count}")

        return self.df

    def create_visualizations(self, output_dir="可视化结果"):
        """创建数据可视化图表"""
        os.makedirs(output_dir, exist_ok=True)

        # 1. 破损分布饼图
        damage_dist = self.df['has_damage'].value_counts()
        labels = ['有破损', '无破损'] if len(damage_dist) == 2 else ['有破损']

        plt.figure(figsize=(15, 12))

        plt.subplot(2, 3, 1)
        colors = ['#ff9999', '#66b3ff']
        plt.pie(damage_dist.values, labels=labels, autopct='%1.1f%%',
                colors=colors[:len(damage_dist)], startangle=90)
        plt.title('集装箱破损分布', fontsize=14, fontweight='bold')

        # 2. 每图标注框数量分布
        plt.subplot(2, 3, 2)
        if self.df['has_damage'].sum() > 0:
            boxes_per_image = self.df[self.df['has_damage']]['num_boxes']
            plt.hist(boxes_per_image, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
            plt.title('每图标注框数量分布', fontsize=14, fontweight='bold')
            plt.xlabel('标注框数量')
            plt.ylabel('图像数量')
            plt.grid(True, alpha=0.3)
        else:
            plt.text(0.5, 0.5, '无破损标注数据', ha='center', va='center', fontsize=12)
            plt.title('每图标注框数量分布', fontsize=14, fontweight='bold')

        # 3. 图像尺寸分布
        plt.subplot(2, 3, 3)
        plt.scatter(self.df['img_width'], self.df['img_height'], alpha=0.6)
        plt.title('图像尺寸分布', fontsize=14, fontweight='bold')
        plt.xlabel('宽度(像素)')
        plt.ylabel('高度(像素)')

        # 4. 数据分割比例
        plt.subplot(2, 3, 4)
        if self.train_df is not None and self.test_df is not None and self.val_df is not None:
            split_data = [len(self.train_df), len(self.test_df), len(self.val_df)]
            split_labels = ['训练集', '测试集', '验证集']
            split_colors = ['#ff9999', '#66b3ff', '#99ff99']
            plt.pie(split_data, labels=split_labels, autopct='%1.1f%%',
                    colors=split_colors, startangle=90)
            plt.title('数据集分割比例', fontsize=14, fontweight='bold')
        else:
            plt.text(0.5, 0.5, '数据未分割', ha='center', va='center', fontsize=12)
            plt.title('数据集分割比例', fontsize=14, fontweight='bold')

        # 5. 破损类别分布
        plt.subplot(2, 3, 5)
        if self.df['has_damage'].sum() > 0:
            all_classes = []
            for classes in self.df[self.df['has_damage']]['damage_classes']:
                all_classes.extend(classes)

            class_dist = pd.Series(all_classes).value_counts().sort_index()
            class_names_list = [self.class_names.get(i, f'class_{i}') for i in class_dist.index]

            bars = plt.bar(class_names_list, class_dist.values, color=['#ff6b6b', '#4ecdc4', '#45b7d1'])
            plt.title('破损类别分布', fontsize=14, fontweight='bold')
            plt.xlabel('破损类别')
            plt.ylabel('数量')

            # 在柱子上添加数值
            for bar, value in zip(bars, class_dist.values):
                plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                         str(value), ha='center', va='bottom')
        else:
            plt.text(0.5, 0.5, '无破损数据', ha='center', va='center', fontsize=12)
            plt.title('破损类别分布', fontsize=14, fontweight='bold')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, '数据统计分析.png'),
                    bbox_inches='tight', dpi=300, facecolor='white')
        plt.close()

        # 创建数据统计表格
        self._create_statistical_table(output_dir)

        # 创建样本可视化
        self._visualize_sample_images(output_dir)

    def _create_statistical_table(self, output_dir):
        """创建数据统计表格"""
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.axis('tight')
        ax.axis('off')

        # 统计数据
        stats_data = [
            ['总样本数', len(self.df)],
            ['训练集样本数', len(self.train_df)],
            ['测试集样本数', len(self.test_df)],
            ['验证集样本数', len(self.val_df)],
            ['有破损样本数', self.df['has_damage'].sum()],
            ['无破损样本数', len(self.df) - self.df['has_damage'].sum()],
            ['图像平均宽度', f"{self.df['img_width'].mean():.1f}像素"],
            ['图像平均高度', f"{self.df['img_height'].mean():.1f}像素"],
        ]

        # 添加破损类别统计
        if self.df['has_damage'].sum() > 0:
            all_classes = []
            for classes in self.df[self.df['has_damage']]['damage_classes']:
                all_classes.extend(classes)
            class_dist = pd.Series(all_classes).value_counts().sort_index()

            for class_id, count in class_dist.items():
                class_name = self.class_names.get(class_id, f'class_{class_id}')
                stats_data.append([f'{class_name}数量', count])

        table = plt.table(cellText=stats_data,
                          colLabels=['统计指标', '数值'],
                          cellLoc='center',
                          loc='center',
                          colColours=['#F5B7B1', '#D2B4DE'])

        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1, 2)

        plt.title('数据集统计信息汇总', fontsize=16, fontweight='bold', pad=20)
        plt.savefig(os.path.join(output_dir, '数据统计表.png'),
                    bbox_inches='tight', dpi=300, facecolor='white')
        plt.close()

    def _visualize_sample_images(self, output_dir, num_samples=5):
        """可视化样本图像和标注"""
        if self.df['has_damage'].sum() == 0:
            return

        # 选择有破损的样本
        damaged_samples = self.df[self.df['has_damage']].head(num_samples)

        fig, axes = plt.subplots(2, num_samples, figsize=(4 * num_samples, 8))
        if num_samples == 1:
            axes = axes.reshape(2, 1)

        for i, (idx, sample) in enumerate(damaged_samples.iterrows()):
            # 读取图像
            img = cv2.imread(sample['image_path'])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_with_boxes = img.copy()

            # 绘制边界框
            for bbox in sample['bbox_info']:
                x_center = bbox['x_center_abs']
                y_center = bbox['y_center_abs']
                width = bbox['width_abs']
                height = bbox['height_abs']

                # 计算边界框坐标
                x1 = int(x_center - width / 2)
                y1 = int(y_center - height / 2)
                x2 = int(x_center + width / 2)
                y2 = int(y_center + height / 2)

                # 绘制矩形
                color_map = {0: (255, 0, 0), 1: (0, 255, 0), 2: (0, 0, 255)}  # 不同类别不同颜色
                color = color_map.get(bbox['class_id'], (255, 255, 0))
                cv2.rectangle(img_with_boxes, (x1, y1), (x2, y2), color, 3)

                # 添加类别标签
                label = bbox['class_name']
                cv2.putText(img_with_boxes, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

            # 显示原始图像
            axes[0, i].imshow(img)
            axes[0, i].set_title(f'原始图像 {i + 1}')
            axes[0, i].axis('off')

            # 显示带标注的图像
            axes[1, i].imshow(img_with_boxes)
            axes[1, i].set_title(f'标注图像 {i + 1}')
            axes[1, i].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, '样本可视化.png'),
                    bbox_inches='tight', dpi=300, facecolor='white')
        plt.close()

    def split_data(self):
        """返回已经分割的数据集"""
        print(f"训练集: {len(self.train_df)} 样本")
        print(f"测试集: {len(self.test_df)} 样本")
        print(f"验证集: {len(self.val_df)} 样本")
        return self.train_df, self.test_df, self.val_df

    def create_augmentation_pipeline(self):
        """创建数据增强流水线"""
        train_transform = A.Compose([
            A.Resize(640, 640),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomRotate90(p=0.3),
            A.RandomBrightnessContrast(p=0.3),
            A.HueSaturationValue(p=0.3),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
            A.MotionBlur(blur_limit=7, p=0.2),
            A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

        test_transform = A.Compose([
            A.Resize(640, 640),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

        return train_transform, test_transform


class WeaklySupervisedDataset(Dataset):
    def __init__(self, dataframe, transform=None, is_training=True):
        self.dataframe = dataframe
        self.transform = transform
        self.is_training = is_training

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_path = self.dataframe.iloc[idx]['image_path']
        has_damage = self.dataframe.iloc[idx]['has_damage']

        # 读取图像
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            image = self.transform(image=image)['image']

        # 对于训练，我们返回图像和是否有破损的标签
        # 对于测试，我们只返回图像
        if self.is_training:
            return image, torch.tensor(has_damage, dtype=torch.float32)
        else:
            return image, img_path


# 自定义JSON编码器来处理numpy类型
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        else:
            return super().default(obj)


# 主函数
if __name__ == "__main__":
    # 初始化数据预处理器
    data_path = r"D:\Users\ninet\Zuomian\MathorCup\MathorCup A2\data3713"
    preprocessor = ContainerDataPreprocessor(data_path)

    # 加载和分析数据
    df = preprocessor.load_and_analyze_data()

    # 获取已经分割的数据
    train_df, test_df, val_df = preprocessor.split_data()

    # 创建可视化
    preprocessor.create_visualizations()

    # 创建数据增强流水线
    train_transform, test_transform = preprocessor.create_augmentation_pipeline()

    # 创建数据加载器
    train_dataset = WeaklySupervisedDataset(train_df, transform=train_transform, is_training=True)
    test_dataset = WeaklySupervisedDataset(test_df, transform=test_transform, is_training=True)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=2)

    print("数据预处理完成！")
    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    print(f"验证集大小: {len(val_df)}")

    # 保存数据加载器信息供1.py使用
    data_info = {
        'train_size': len(train_dataset),
        'test_size': len(test_dataset),
        'val_size': len(val_df),
        'class_names': preprocessor.class_names,
        'total_samples': len(df),
        'damaged_samples': df['has_damage'].sum()
    }

    # 保存数据信息（使用自定义编码器处理numpy类型）
    with open('data_info.json', 'w', encoding='utf-8') as f:
        json.dump(data_info, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)

    print("数据信息已保存到 data_info.json")