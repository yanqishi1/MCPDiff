import os
import pickle
import random
from glob import glob
from pathlib import Path

def get_image_files(class_dir):
    """获取类别文件夹中的所有图片文件"""
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob(os.path.join(class_dir, ext)))
    return sorted(image_files)

def create_pkl_files(data_dir, train_ratio=0.8, seed=2000):
    """
    为每个类别生成训练集和测试集的pkl文件
    
    Args:
        data_dir: 数据目录路径（包含所有类别文件夹）
        train_ratio: 训练集比例，默认0.8
        seed: 随机种子，默认2000
    """
    random.seed(seed)
    
    # 获取所有类别文件夹
    class_dirs = [d for d in os.listdir(data_dir) 
                  if os.path.isdir(os.path.join(data_dir, d)) and d != '__pycache__']
    class_dirs = sorted(class_dirs)
    
    print(f"找到 {len(class_dirs)} 个类别")
    
    # 为每个类别生成训练集和测试集pkl文件
    for class_idx, class_name in enumerate(class_dirs):
        class_dir = os.path.join(data_dir, class_name)
        image_files = get_image_files(class_dir)
        
        if len(image_files) == 0:
            print(f"警告: 类别 {class_name} 中没有找到图片文件")
            continue
        
        # 随机打乱
        random.shuffle(image_files)
        
        # 划分训练集和测试集
        split_idx = int(len(image_files) * train_ratio)
        train_files = image_files[:split_idx]
        test_files = image_files[split_idx:]
        
        # 创建数据列表
        train_data = []
        test_data = []
        
        # 使用相对路径（相对于项目根目录）
        base_path = os.path.abspath(os.path.join(data_dir, '..', '..'))
        
        for img_file in train_files:
            # 转换为相对路径
            rel_path = os.path.relpath(img_file, base_path)
            train_data.append({
                'img_root': rel_path,
                'label': class_idx
            })
        
        for img_file in test_files:
            rel_path = os.path.relpath(img_file, base_path)
            test_data.append({
                'img_root': rel_path,
                'label': class_idx
            })

        # 保存pkl文件
        train_pkl_path = os.path.join(data_dir, f'{class_name}_train.pkl')
        test_pkl_path = os.path.join(data_dir, f'{class_name}_test.pkl')

        with open(train_pkl_path, 'wb') as f:
            pickle.dump(train_data, f)

        with open(test_pkl_path, 'wb') as f:
            pickle.dump(test_data, f)

        print(f"类别 {class_name} (标签: {class_idx}):")
        print(f"  - 总图片数: {len(image_files)}")
        print(f"  - 训练集: {len(train_data)} 张 -> {train_pkl_path}")
        print(f"  - 测试集: {len(test_data)} 张 -> {test_pkl_path}")
    
    # 同时生成一个包含所有类别的训练集和测试集pkl文件
    all_train_data = []
    all_test_data = []
    
    for class_idx, class_name in enumerate(class_dirs):
        class_dir = os.path.join(data_dir, class_name)
        image_files = get_image_files(class_dir)
        
        if len(image_files) == 0:
            continue
        
        random.shuffle(image_files)
        split_idx = int(len(image_files) * train_ratio)
        train_files = image_files[:split_idx]
        test_files = image_files[split_idx:]
        
        base_path = os.path.abspath(os.path.join(data_dir, '..', '..'))
        
        for img_file in train_files:
            rel_path = os.path.relpath(img_file, base_path)
            all_train_data.append({
                'img_root': rel_path,
                'label': class_idx
            })
        
        for img_file in test_files:
            rel_path = os.path.relpath(img_file, base_path)
            all_test_data.append({
                'img_root': rel_path,
                'label': class_idx
            })
    
    # 保存包含所有类别的pkl文件
    all_train_pkl_path = os.path.join(data_dir, 'morph50_train.pkl')
    all_test_pkl_path = os.path.join(data_dir, 'morph50_test.pkl')
    
    with open(all_train_pkl_path, 'wb') as f:
        pickle.dump(all_train_data, f)
    
    with open(all_test_pkl_path, 'wb') as f:
        pickle.dump(all_test_data, f)
    
    print(f"\n所有类别汇总:")
    print(f"  - 训练集总数: {len(all_train_data)} 张 -> {all_train_pkl_path}")
    print(f"  - 测试集总数: {len(all_test_data)} 张 -> {all_test_pkl_path}")
    print(f"\n完成！已为 {len(class_dirs)} 个类别生成了pkl文件。")

def merge_class_pkl_files(data_dir, output_train='morph50_train.pkl', output_test='morph50_test.pkl'):
    """
    读取每个类别的单独pkl文件，合并成一个训练集pkl和一个测试集pkl
    
    Args:
        data_dir: 数据目录路径（包含所有类别pkl文件）
        output_train: 输出的训练集pkl文件名
        output_test: 输出的测试集pkl文件名
    """
    # 获取所有类别文件夹
    class_dirs = [d for d in os.listdir(data_dir) 
                  if os.path.isdir(os.path.join(data_dir, d)) and d != '__pycache__']
    class_dirs = sorted(class_dirs)
    
    print(f"找到 {len(class_dirs)} 个类别，开始合并pkl文件...")
    
    all_train_data = []
    all_test_data = []
    
    for class_idx, class_name in enumerate(class_dirs):
        train_pkl_path = os.path.join(data_dir, f'{class_name}_train.pkl')
        test_pkl_path = os.path.join(data_dir, f'{class_name}_test.pkl')
        
        # 读取训练集pkl文件
        if os.path.exists(train_pkl_path):
            with open(train_pkl_path, 'rb') as f:
                train_data = pickle.load(f)
                # 确保标签正确
                for item in train_data:
                    item['label'] = class_idx
                all_train_data.extend(train_data)
            print(f"  类别 {class_name} (标签: {class_idx}): 训练集 {len(train_data)} 张")
        else:
            print(f"  警告: 未找到 {train_pkl_path}")
        
        # 读取测试集pkl文件
        if os.path.exists(test_pkl_path):
            with open(test_pkl_path, 'rb') as f:
                test_data = pickle.load(f)
                # 确保标签正确
                for item in test_data:
                    item['label'] = class_idx
                all_test_data.extend(test_data)
            print(f"  类别 {class_name} (标签: {class_idx}): 测试集 {len(test_data)} 张")
        else:
            print(f"  警告: 未找到 {test_pkl_path}")
    
    # 保存合并后的pkl文件
    output_train_path = os.path.join(data_dir, output_train)
    output_test_path = os.path.join(data_dir, output_test)
    
    with open(output_train_path, 'wb') as f:
        pickle.dump(all_train_data, f)
    
    with open(output_test_path, 'wb') as f:
        pickle.dump(all_test_data, f)
    
    print(f"\n合并完成！")
    print(f"  - 训练集总数: {len(all_train_data)} 张 -> {output_train_path}")
    print(f"  - 测试集总数: {len(all_test_data)} 张 -> {output_test_path}")

if __name__ == '__main__':
    # 获取当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 如果已经生成了每个类别的pkl文件，则合并它们
    # 否则先生成每个类别的pkl文件
    class_dirs = [d for d in os.listdir(current_dir) 
                  if os.path.isdir(os.path.join(current_dir, d)) and d != '__pycache__']
    
    # 检查是否已有类别的pkl文件
    has_class_pkls = False
    if class_dirs:
        first_class = sorted(class_dirs)[0]
        if os.path.exists(os.path.join(current_dir, f'{first_class}_train.pkl')):
            has_class_pkls = True
    
    if has_class_pkls:
        print("检测到已存在每个类别的pkl文件，开始合并...")
        merge_class_pkl_files(current_dir, output_train='morph50_train.pkl', output_test='morph50_test.pkl')
    else:
        print("未找到每个类别的pkl文件，开始生成...")
        create_pkl_files(current_dir, train_ratio=0.8, seed=2000)

