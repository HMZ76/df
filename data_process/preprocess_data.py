import os
import pickle
import pandas as pd
import numpy as np
from tqdm import tqdm
import simulate
import gc  # 引入垃圾回收机制

def process_and_save_data_memory_efficient(file_paths, output_dir, start_idx=0):
    """
    内存安全的数据处理方案：
    逐个文件读取，逐行处理并直接保存，避免在内存中拼接和堆积矩阵。
    """
    os.makedirs(output_dir, exist_ok=True)
    global_idx = start_idx
    
    for file_path in file_paths:
        print(f"\nLoading data from {file_path}...")
        # 1. 每次只将一个 pickle 文件读入内存
        with open(file_path, 'rb') as file:
            data = pickle.load(file)
            
        print(f"Processing and saving {len(data)} rows from {file_path}...")
        
        # 2. 遍历数据，不使用 apply 创建新列
        # itertuples 性能极高，index=False 避免带来无用的索引列
        for row in tqdm(data.itertuples(index=False), total=len(data), desc="Processing"):
            
            # 3. 动态生成 Marker（用完即弃，不存入 DataFrame）
            marker = simulate.load_tag(
                row.Size, row.MarkerType, row.Id, row.Angle, MARKER_PATH="./markers_official/"
            )
            
            # 4. 立刻保存到硬盘
            input_filename = os.path.join(output_dir, f"example_input_{global_idx:05d}.npy")
            target_filename = os.path.join(output_dir, f"example_target_{global_idx:05d}.npy")
            
            np.save(input_filename, marker)
            np.save(target_filename, row.Blob) 
            
            global_idx += 1
            
        # 5. 处理完一个文件后，立刻释放内存
        del data
        gc.collect()  # 强制进行垃圾回收
        
    return global_idx

if __name__ == "__main__":
    # 处理训练集
    # 按照列表顺序依次处理，保证最终的 index 是连续的 (00000, 00001...)
    process_and_save_data_memory_efficient(
        file_paths=['data/36h11_training.pkl', 'data/16h5_training.pkl'],
        output_dir='./train_data_npy/',
        start_idx=0
    )

    # 处理验证集
    process_and_save_data_memory_efficient(
        file_paths=['data/36h11_validation.pkl', 'data/16h5_validation.pkl'],
        output_dir='./val_data/',
        start_idx=0 
    )