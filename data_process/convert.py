import os
import numpy as np
import cv2
import re
import random
from pathlib import Path
from tqdm import tqdm

# ================= 配置区域 =================
# 包含 .npy 文件的源文件夹
SOURCE_NPY_DIR = "./train_data" 
# 保存生成的 PNG 图像的文件夹
OUTPUT_PNG_DIR = "./train_img1"

# 需要抽取的成对数量
NUM_PAIRS_TO_TAKE = 800000000

# 用于区分图形和背景的亮度阈值 (0-255)
MASK_THRESHOLD = 5 

# 折叠屏噪声配置 (支持 'gaussian', 'sp', 'pooling')
# 左侧使用：平均池化噪声 (模拟分辨率下降/马赛克模糊)
LEFT_NOISE_CFG = {
    'type': 'pooling',
    'params': {'pool_size': 2, 'mode': 'average'} 
}

# 右侧使用：高斯噪声 (模拟传感器电子噪点/颗粒感)
RIGHT_NOISE_CFG = {
    'type': 'gaussian',
    'params': {'mean': 0, 'sigma': 18} # sigma 越大，颗粒感/噪点越重，建议在 5-30 之间调整
}
# ===========================================

# --- 噪声辅助函数 ---
def add_gaussian_noise(image, mean=0, sigma=25):
    noise = np.random.normal(mean, sigma, image.shape)
    noisy_image = np.clip(image.astype(np.float32) + noise, 0, 255)
    return noisy_image.astype(np.uint8)

def add_sp_noise(image, prob=0.05):
    output = np.copy(image)
    num_salt = np.ceil(prob * image.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_salt)) for i in image.shape]
    output[tuple(coords)] = 255
    num_pepper = np.ceil(prob * image.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in image.shape]
    output[tuple(coords)] = 0
    return output

def add_pooling_noise(image, pool_size=2, mode='average'):
    if pool_size <= 1:
        return image
        
    h, w = image.shape[:2]
    nh, nw = max(1, h // pool_size), max(1, w // pool_size)
    
    if mode == 'average':
        small = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    elif mode == 'max':
        kernel = np.ones((pool_size, pool_size), np.uint8)
        dilated = cv2.dilate(image, kernel, iterations=1)
        small = cv2.resize(dilated, (nw, nh), interpolation=cv2.INTER_NEAREST)
    else:
        small = image

    noisy_image = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return noisy_image

# =--- 核心修改函数：掩膜遮罩加噪 ---=
def apply_folding_noise_masked(img, left_cfg, right_cfg, threshold=MASK_THRESHOLD):
    """
    将噪声仅应用在图形上，背景保持全黑。
    """
    # 1. 生成图形的掩膜 (Mask)
    if img.ndim == 3: 
        gray = cv2.cvtColor(img, cv2.cvtColor.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    else: 
        _, mask = cv2.threshold(img, threshold, 255, cv2.THRESH_BINARY)
    
    # 2. 生成一张针对全图应用噪声后的中间图像
    h, w = img.shape[:2]
    mid_x = w // 2
    
    left_half_img = img[:, :mid_x]
    right_half_img = img[:, mid_x:]

    def apply_cfg(half_img, cfg):
        if cfg['type'] == 'gaussian': return add_gaussian_noise(half_img, **cfg['params'])
        if cfg['type'] == 'sp': return add_sp_noise(half_img, **cfg['params'])
        if cfg['type'] == 'pooling': return add_pooling_noise(half_img, **cfg['params'])
        return half_img

    global_noisy_left = apply_cfg(left_half_img, left_cfg)
    global_noisy_right = apply_cfg(right_half_img, right_cfg)
    full_global_noisy_img = np.hstack((global_noisy_left, global_noisy_right))

    # 3. 核心合成逻辑 (用掩膜遮罩)
    final_output = np.zeros_like(img)
    final_output[mask == 255] = full_global_noisy_img[mask == 255]

    return final_output

def npy_to_uint8_image(npy_path):
    try:
        arr = np.load(npy_path, allow_pickle=True)
        arr = np.squeeze(arr) 
        if arr.ndim not in [2, 3]: return None, f"不支持的维度: {arr.ndim}"
        arr_min, arr_max = arr.min(), arr.max()
        if arr_max > arr_min:
            arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
        else:
            arr = np.zeros_like(arr)
        return arr.astype(np.uint8), None
    except Exception as e:
        return None, str(e)

# --- 主处理逻辑 ---
def main():
    src_dir = Path(SOURCE_NPY_DIR)
    out_dir = Path(OUTPUT_PNG_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not src_dir.exists():
        print(f"错误：源文件夹 {SOURCE_NPY_DIR} 不存在。")
        return

    print("正在扫描文件夹并匹配文件对...")
    pattern = re.compile(r'example_(input|target)_?(\d+)\.npy')
    matches = {}

    for fname in os.listdir(src_dir):
        match = pattern.match(fname)
        if match:
            f_type = match.group(1) 
            f_id = match.group(2)   
            f_path = src_dir / fname
            norm_id = str(int(f_id)) 
            if norm_id not in matches: matches[norm_id] = {}
            matches[norm_id][f_type] = f_path

    valid_pairs = [
        ( norm_id, info['input'], info['target'] ) 
        for norm_id, info in matches.items() 
        if 'input' in info and 'target' in info
    ]

    total_found = len(valid_pairs)
    print(f"共找到 {total_found} 对成对的 .npy 文件。")

    if total_found == 0: return

    if total_found > NUM_PAIRS_TO_TAKE:
        print(f"随机抽取 {NUM_PAIRS_TO_TAKE} 对进行处理...")
        selected_pairs = random.sample(valid_pairs, NUM_PAIRS_TO_TAKE)
    else:
        print(f"数据量不足 {NUM_PAIRS_TO_TAKE} 对，将处理所有找到的 {total_found} 对...")
        selected_pairs = valid_pairs

    for norm_id, input_path, target_path in tqdm(selected_pairs, desc="Processing Pairs"):
        input_img, err = npy_to_uint8_image(input_path)
        if input_img is None:
            continue

        target_img, err = npy_to_uint8_image(target_path)
        if target_img is None:
            continue
            
        

        noisy_input_img = apply_folding_noise_masked(input_img, LEFT_NOISE_CFG, RIGHT_NOISE_CFG)
        noisy_target_img = apply_folding_noise_masked(target_img, LEFT_NOISE_CFG, RIGHT_NOISE_CFG)

        out_name_id = norm_id.zfill(5) 
        
        #path_input_clean = out_dir / f"input_{out_name_id}_clean.png"
        path_input_noisy = out_dir / f"input_{out_name_id}.png"
        #path_target_clean = out_dir / f"target_{out_name_id}_clean.png"
        path_target_noisy = out_dir / f"target_{out_name_id}.png"

        #cv2.imwrite(str(path_input_clean), input_img)         
        cv2.imwrite(str(path_input_noisy), noisy_input_img)   
        #cv2.imwrite(str(path_target_clean), target_img)       
        cv2.imwrite(str(path_target_noisy), noisy_target_img) 

    print(f"\n全部处理完成！生成的 PNG 文件已保存至: {OUTPUT_PNG_DIR}")

if __name__ == "__main__":
    main()