import os
import pickle
import random
from glob import glob

import cv2
import numpy as np


def compute_mean_std_from_pkl(
    train_pkl_path,
    resize=(224, 224),
    max_images=None
):
    """
    根据训练集 pkl 计算 mean / std

    Args:
        train_pkl_path (str): morph50_train.pkl 路径
        resize (tuple): 统一 resize 尺寸 (W, H)
        max_images (int or None): 调试用，限制最多使用多少张

    Returns:
        mean (list), std (list)  # RGB 顺序
    """

    with open(train_pkl_path, 'rb') as f:
        train_data = pickle.load(f)

    if max_images is not None:
        train_data = train_data[:max_images]

    pixel_sum = np.zeros(3, dtype=np.float64)
    pixel_sq_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0

    for idx, item in enumerate(train_data):
        img_path = item['img_root']

        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        # BGR -> RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if resize is not None:
            img = cv2.resize(img, resize)

        img = img.astype(np.float64) / 255.0

        h, w, c = img.shape
        pixel_count += h * w

        pixel_sum += img.sum(axis=(0, 1))
        pixel_sq_sum += (img ** 2).sum(axis=(0, 1))

        if (idx + 1) % 1000 == 0:
            print(f"Processed {idx + 1}/{len(train_data)} images")

    mean = pixel_sum / pixel_count
    std = np.sqrt(pixel_sq_sum / pixel_count - mean ** 2)

    return mean.tolist(), std.tolist()


def get_image_files(class_dir):
    """获取类别文件夹中的所有图片文件"""
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob(os.path.join(class_dir, ext)))
    return sorted(image_files)


def create_pkl_files(
    data_dir,
    output_dir,
    min_per_class=300,
    train_ratio=0.8,
    seed=2000
):
    """
    按类别生成训练/测试 pkl（支持类别不平衡裁剪）

    Args:
        data_dir (str): 数据集根目录（只读）
        output_dir (str): pkl 输出目录
        min_per_class (int): 每类最少/最多使用的图片数量
        train_ratio (float): 训练集比例
        seed (int): 随机种子
    """
    random.seed(seed)

    os.makedirs(output_dir, exist_ok=True)

    # 扫描所有类别目录
    all_class_dirs = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d)) and d != '__pycache__'
    ])

    print(f"发现 {len(all_class_dirs)} 个原始类别")

    # ===== 1. 过滤类别 & 收集图片 =====
    valid_classes = []
    class_to_images = {}

    for class_name in all_class_dirs:
        class_dir = os.path.join(data_dir, class_name)
        images = get_image_files(class_dir)

        if len(images) < min_per_class:
            print(f"[跳过] {class_name}: {len(images)} < {min_per_class}")
            continue

        valid_classes.append(class_name)
        class_to_images[class_name] = images

    print(f"\n最终使用 {len(valid_classes)} 个类别")

    # 基准路径（保持你原有 pkl 结构）
    base_path = os.path.abspath(os.path.join(data_dir, '..', '..'))

    all_train_data = []
    all_test_data = []

    # ===== 2. 逐类生成 pkl =====
    for class_idx, class_name in enumerate(valid_classes):
        images = class_to_images[class_name]

        random.shuffle(images)
        images = images[:min_per_class]  # 裁剪大类

        split_idx = int(len(images) * train_ratio)
        train_files = images[:split_idx]
        test_files = images[split_idx:]

        train_data = []
        test_data = []

        for img in train_files:
            rel_path = os.path.relpath(img, base_path)
            item = {
                'img_root': rel_path,
                'label': class_idx
            }
            train_data.append(item)
            all_train_data.append(item)

        for img in test_files:
            rel_path = os.path.relpath(img, base_path)
            item = {
                'img_root': rel_path,
                'label': class_idx
            }
            test_data.append(item)
            all_test_data.append(item)

        # 单类 pkl 输出
        train_pkl = os.path.join(output_dir, f'{class_name}_train.pkl')
        test_pkl = os.path.join(output_dir, f'{class_name}_test.pkl')

        with open(train_pkl, 'wb') as f:
            pickle.dump(train_data, f)

        with open(test_pkl, 'wb') as f:
            pickle.dump(test_data, f)

        print(
            f"[{class_name}] label={class_idx} "
            f"total={len(images)} train={len(train_data)} test={len(test_data)}"
        )

    # ===== 3. 汇总 pkl =====
    all_train_pkl = os.path.join(output_dir, 'HerbalVision154_train.pkl')
    all_test_pkl = os.path.join(output_dir, 'HerbalVision154_test.pkl')

    with open(all_train_pkl, 'wb') as f:
        pickle.dump(all_train_data, f)

    with open(all_test_pkl, 'wb') as f:
        pickle.dump(all_test_data, f)

    print("\n=== 生成完成 ===")
    print(f"训练集总数: {len(all_train_data)} -> {all_train_pkl}")
    print(f"测试集总数: {len(all_test_data)} -> {all_test_pkl}")


if __name__ == '__main__':
    # create_pkl_files(
    #     data_dir="./dataset/HerbalVision154",
    #     output_dir="./dataset/HerbalVision154/",
    #     min_per_class=300,
    #     train_ratio=0.7,
    #     seed=2000
    # )
    train_pkl = "./dataset/HerbalVision154/HerbalVision154_train.pkl"

    mean, std = compute_mean_std_from_pkl(
        train_pkl_path=train_pkl,
        resize=(224, 224)
    )
    
    print("Train mean:", mean)
    print("Train std :", std)