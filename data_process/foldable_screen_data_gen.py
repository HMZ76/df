import os
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm

def npy_to_png_batch(input_folder, output_folder=None, normalize=True):
    """
    将指定文件夹下的所有 .npy 文件转换为 .png 图像。
    
    参数:
    input_folder (str): 包含 .npy 文件的源文件夹路径。
    output_folder (str): 存放 .png 文件的目标文件夹路径。如果为 None，则保存在原文件夹。
    normalize (bool): 是否将数据归一化到 0-255。如果你的数据已经是 0-255 的 uint8 格式，可以设为 False。
    """
    # 1. 确定并创建输出文件夹
    if output_folder is None:
        output_folder = input_folder
    os.makedirs(output_folder, exist_ok=True)

    # 2. 获取所有 .npy 文件
    input_dir = Path(input_folder)
    npy_files = list(input_dir.glob("*.npy"))
    
    if not npy_files:
        print(f"在 {input_folder} 中没有找到 .npy 文件！")
        return

    print(f"找到 {len(npy_files)} 个 .npy 文件，开始转换...")

    # 3. 遍历并转换
    for npy_path in tqdm(npy_files, desc="Converting"):
        try:
            # 读取 numpy 数组
            arr = np.load(npy_path)
            
            # 确保数组是 2D (灰度图) 或 3D (RGB图)
            if arr.ndim not in [2, 3]:
                print(f"\n跳过 {npy_path.name}: 不支持的维度 {arr.ndim}。仅支持 2D 或 3D 数组。")
                continue
                
            # 处理归一化和类型转换
            if normalize:
                # 避免除以 0 的情况（全黑或纯色图片）
                arr_min, arr_max = arr.min(), arr.max()
                if arr_max > arr_min:
                    arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
                else:
                    arr = np.zeros_like(arr)
            
            # 转换为 8 位无符号整数
            arr = arr.astype(np.uint8)
            
            # 将数组转换为 Image 对象
            # 注意：如果是 3D 数组，形状通常需要是 (H, W, 3) 或 (H, W, 4)
            img = Image.fromarray(arr)
            
            # 构造输出路径，替换后缀名为 .png
            output_filename = npy_path.stem + ".png"
            output_path = os.path.join(output_folder, output_filename)
            
            # 保存图片
            img.save(output_path)
            
        except Exception as e:
            print(f"\n转换 {npy_path.name} 时发生错误: {e}")

if __name__ == "__main__":
    # 使用示例
    # 替换为你实际的文件夹路径
    SOURCE_DIR = "./train_data/" # val_data/   
    TARGET_DIR = "./train_img/"  # val_img/ 
    
    npy_to_png_batch(
        input_folder=SOURCE_DIR, 
        output_folder=TARGET_DIR, 
        normalize=True  # 如果你的数据是从神经网络出来的浮点数，建议保持 True
    )