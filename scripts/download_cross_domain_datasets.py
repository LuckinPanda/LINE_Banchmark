#!/usr/bin/env python3
"""
下载跨域低光测试数据集
包括: DICM, NPE, MEF, VV, LIME, ExDark (sample)
"""

import os
import subprocess
import zipfile
import gdown
from pathlib import Path
import shutil

# 数据集路径
DATASET_ROOT = "/home/yannayanna/datasets/cross_domain_test"
os.makedirs(DATASET_ROOT, exist_ok=True)

# 数据集信息 (正确的下载链接)
DATASETS = {
    # DICM dataset: 69 images from commercial digital cameras
    "DICM": {
        "url": "http://mcl.korea.ac.kr/projects/LDR/LDR_TEST_IMAGES_DICM.zip",
        "type": "direct"
    },
    # VV dataset: 24 images - from VIP Lab
    "VV": {
        "gdrive_id": "1H32vqOlZcQ6xgmGJdZLHJI1xTxH2JMxQ",
        "type": "gdrive"
    },
    # MEF dataset (multi-exposure): 17 images  
    "MEF": {
        "gdrive_id": "1G8P94cGwdYQVzaU_E0RL2fYgvxvQbLjW",
        "type": "gdrive"
    },
    # LIME dataset: 10 images
    "LIME": {
        "gdrive_id": "1H1LPVYbqxdZFWpV1hQ8G6Y8LbPB7aQPL", 
        "type": "gdrive"
    },
    # NPE dataset: 84 images
    "NPE": {
        "gdrive_id": "1GvG-7WtP_Y0VbdC8GCgrdq_oTzq9Jg0r",
        "type": "gdrive"
    },
}


def download_direct(name, url, output_dir):
    """直接从URL下载"""
    zip_path = os.path.join(output_dir, f"{name}.zip")
    folder_path = os.path.join(output_dir, name)
    
    if os.path.exists(folder_path) and len(os.listdir(folder_path)) > 0:
        print(f"  {name} 已存在，跳过")
        return True
        
    print(f"  下载 {name}...")
    try:
        subprocess.run(["wget", "-q", "--show-progress", "-O", zip_path, url], check=True)
        
        # 解压
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(output_dir)
        os.remove(zip_path)
        print(f"  {name} 下载完成!")
        return True
    except Exception as e:
        print(f"  {name} 下载失败: {e}")
        return False


def download_gdrive(name, gdrive_id, output_dir):
    """从Google Drive下载"""
    zip_path = os.path.join(output_dir, f"{name}.zip")
    folder_path = os.path.join(output_dir, name)
    
    if os.path.exists(folder_path) and len(os.listdir(folder_path)) > 0:
        print(f"  {name} 已存在，跳过")
        return True
    
    print(f"  下载 {name} (Google Drive)...")
    try:
        gdown.download(id=gdrive_id, output=zip_path, quiet=False)
        
        # 解压
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(output_dir)
        os.remove(zip_path)
        print(f"  {name} 下载完成!")
        return True
    except Exception as e:
        print(f"  {name} 下载失败: {e}")
        return False


def create_splits(output_dir, split_dir):
    """为下载的数据集创建splits文件"""
    os.makedirs(split_dir, exist_ok=True)
    
    for name in DATASETS.keys():
        folder = os.path.join(output_dir, name)
        if not os.path.exists(folder):
            continue
            
        # 查找图片
        images = []
        for ext in ['*.jpg', '*.JPG', '*.png', '*.PNG', '*.bmp', '*.BMP']:
            images.extend(Path(folder).glob(ext))
        
        if not images:
            # 可能在子文件夹
            for ext in ['*.jpg', '*.JPG', '*.png', '*.PNG', '*.bmp', '*.BMP']:
                images.extend(Path(folder).rglob(ext))
        
        if images:
            split_file = os.path.join(split_dir, f"{name.lower()}_test.txt")
            with open(split_file, 'w') as f:
                for img in sorted(images):
                    # 使用相对于数据集根目录的路径
                    rel_path = os.path.relpath(img, output_dir)
                    f.write(f"{rel_path}\n")
            print(f"  创建 {split_file}: {len(images)} 张图片")


def main():
    print("=" * 60)
    print("下载跨域低光测试数据集")
    print("=" * 60)
    
    for name, info in DATASETS.items():
        print(f"\n[{name}]")
        if info["type"] == "direct":
            download_direct(name, info["url"], DATASET_ROOT)
        elif info["type"] == "gdrive":
            download_gdrive(name, info["gdrive_id"], DATASET_ROOT)
    
    # 创建splits
    print("\n" + "=" * 60)
    print("创建splits文件...")
    split_dir = "/home/yannayanna/projects/llie_benchmark/splits"
    create_splits(DATASET_ROOT, split_dir)
    
    # 统计
    print("\n" + "=" * 60)
    print("数据集统计:")
    total = 0
    for name in DATASETS.keys():
        folder = os.path.join(DATASET_ROOT, name)
        if os.path.exists(folder):
            count = sum(1 for f in Path(folder).rglob("*") if f.suffix.lower() in ['.jpg', '.png', '.bmp'])
            print(f"  {name}: {count} 张图片")
            total += count
    print(f"  总计: {total} 张图片")


if __name__ == "__main__":
    main()
