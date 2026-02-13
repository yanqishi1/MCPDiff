import os
from glob import glob
from pathlib import Path
from PIL import Image
def rename_images_in_folders(data_dir):
    """
    对每个文件夹下的图片进行resize到224x224，并按照"文件夹名+图片名"进行重命名
    
    Args:
        data_dir: 数据目录路径（包含所有类别文件夹）
    """
    # 获取所有类别文件夹
    class_dirs = [d for d in os.listdir(data_dir) 
                  if os.path.isdir(os.path.join(data_dir, d)) and d != '__pycache__']
    class_dirs = sorted(class_dirs)
    
    print(f"找到 {len(class_dirs)} 个类别文件夹")
    
    total_renamed = 0
    
    for class_name in class_dirs:
        class_dir = os.path.join(data_dir, class_name)
        
        # 获取所有图片文件
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
        image_files = []
        for ext in image_extensions:
            image_files.extend(glob(os.path.join(class_dir, ext)))
        
        if len(image_files) == 0:
            print(f"  警告: 类别 {class_name} 中没有找到图片文件")
            continue
        
        renamed_count = 0
        
        for img_path in image_files:
            # 获取原文件名和扩展名
            old_filename = os.path.basename(img_path)
            name_part, ext = os.path.splitext(old_filename)
            
            # 构建新文件名：文件夹名_原文件名.扩展名
            new_filename = f"{class_name}_{old_filename}"
            
            # 检查文件名是否已经以文件夹名开头
            if old_filename.startswith(f"{class_name}_"):
                # 已经包含文件夹名前缀，只需要resize
                output_path = img_path
            else:
                # 需要重命名，使用新文件名
                output_path = os.path.join(class_dir, new_filename)
            
            # 打开图片并resize到224x224
            try:
                with Image.open(img_path) as img:
                    # Resize图片到224x224，使用LANCZOS重采样以获得更好的质量
                    img_resized = img.resize((224, 224), Image.Resampling.LANCZOS)
                    # 保存resize后的图片
                    img_resized.save(output_path)
                
                # 如果文件名不同，删除旧文件
                if output_path != img_path:
                    os.remove(img_path)
                    renamed_count += 1
            except Exception as e:
                print(f"  错误: 处理 {img_path} 失败: {e}")
        
        total_renamed += renamed_count
        print(f"  类别 {class_name}: 处理了 {len(image_files)} 张图片（resize到224x224），重命名了 {renamed_count} 张图片")
    
    print(f"\n完成！总共处理并重命名了 {total_renamed} 张图片（所有图片已resize到224x224）。")

if __name__ == '__main__':
    # 获取当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    rename_images_in_folders(current_dir)

