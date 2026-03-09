import pandas as pd
import numpy as np
import os
from pathlib import Path


class TestResultGenerator:
    def __init__(self, classification_results_path, detection_results_path):
        self.classification_results_path = classification_results_path
        self.detection_results_path = detection_results_path

    def generate_final_result(self, output_file='test_result.csv'):
        """生成最终的测试结果文件"""
        # 读取分类结果
        if os.path.exists(self.classification_results_path):
            cls_df = pd.read_csv(self.classification_results_path)
            print(f"读取分类结果: {len(cls_df)} 条记录")
        else:
            print(f"分类结果文件不存在: {self.classification_results_path}")
            return

        # 读取检测结果
        if os.path.exists(self.detection_results_path):
            det_df = pd.read_csv(self.detection_results_path)
            print(f"读取检测结果: {len(det_df)} 条记录")
        else:
            print(f"检测结果文件不存在: {self.detection_results_path}")
            return

        # 合并结果
        merged_df = pd.merge(cls_df, det_df, on='image_id', how='outer', suffixes=('_cls', '_det'))

        # 处理合并后的结果
        final_results = []
        for _, row in merged_df.iterrows():
            image_id = row['image_id']

            # 优先使用检测结果判断是否有破损
            if pd.notna(row['has_damage_det']):
                has_damage = row['has_damage_det']
                detections = row['detections'] if pd.notna(row['detections']) else ''
            else:
                has_damage = row['has_damage_cls']
                detections = ''

            final_results.append({
                'image_id': image_id,
                'has_damage': int(has_damage),
                'detections': detections
            })

        # 创建最终DataFrame
        final_df = pd.DataFrame(final_results)

        # 保存结果
        final_df.to_csv(output_file, index=False)
        print(f"最终结果已保存到: {output_file}")
        print(f"总共处理 {len(final_df)} 张图像")
        print(f"有破损图像: {final_df['has_damage'].sum()} 张")

        return final_df


# 主函数
if __name__ == "__main__":
    # 文件路径
    classification_results = r"模型结果\validation_predictions.csv"
    detection_results = r"检测模型结果\validation_detections.csv"

    # 生成最终结果
    generator = TestResultGenerator(classification_results, detection_results)
    final_result = generator.generate_final_result('test_result.csv')

    # 显示前几行结果
    if final_result is not None:
        print("\n前5行结果:")
        print(final_result.head())