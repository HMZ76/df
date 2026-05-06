import os
import glob
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ---------------- 设备配置 ----------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------------- 图像辅助函数 ----------------
def normalize_img(x):
    x = np.array(x, dtype=np.float32)
    if x.max() > 1.5:  
        x = x / 127.5 - 1.0
    else:  
        x = x * 2.0 - 1.0
    return x

def denormalize_img(x):
    # 将 [-1, 1] 的 Tensor 转换为 [0, 255] 的 uint8
    return ((x + 1) * 127.5).clamp(0, 255).to(torch.uint8)

# ---------------- 推理专用 Dataset ----------------
class InferenceDataset(Dataset):
    def __init__(self, data_root, target_size=32, template_size=128, max_samples=10000):
        self.target_size = target_size
        self.template_size = template_size
        
        input_files = sorted(glob.glob(os.path.join(data_root, "input_*.png")))
        target_files = sorted(glob.glob(os.path.join(data_root, "target_*.png")))
        
        assert len(input_files) == len(target_files), "输入与目标文件数量不匹配！"
        
        # 限制最大采样数量 (例如 10000 张)
        self.data_pairs = list(zip(input_files, target_files))[:max_samples]
        print(f"准备推理 {len(self.data_pairs)} 张图像...")

    def __len__(self):
        return len(self.data_pairs)

    def __getitem__(self, idx):
        input_path, target_path = self.data_pairs[idx]
        
        template_img = Image.open(input_path).convert('L')
        target_img = Image.open(target_path).convert('L')
        
        template = np.array(template_img, dtype=np.float32) / 255.0
        target = np.array(target_img, dtype=np.float32) / 255.0
        
        condition = normalize_img(template)
        target = normalize_img(target)
        
        # 转换为 Tensor: (1, H, W)
        condition_tensor = torch.from_numpy(condition).float().unsqueeze(0)
        target_tensor = torch.from_numpy(target).float().unsqueeze(0)
        
        return condition_tensor, target_tensor

# ---------------- 模型结构 (仅需 Generator) ----------------
class DownBlock(nn.Module):
    def __init__(self, in_c, out_c, bn=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1, bias=not bn),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        if bn:
            layers.append(nn.BatchNorm2d(out_c, momentum=0.8))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

class UpBlock(nn.Module):
    def __init__(self, in_c, out_c, apply_dropout=False):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.bn = nn.BatchNorm2d(out_c, momentum=0.8)
        self.dropout = nn.Dropout(0.5) if apply_dropout else nn.Identity()

    def forward(self, x, skip_input):
        x = self.up(x)
        x = self.conv(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.bn(x)
        return torch.cat([x, skip_input], dim=1)

class Generator(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        self.d1 = DownBlock(in_channels, 32, bn=False)
        self.d2 = DownBlock(32, 64)
        self.d3 = DownBlock(64, 128)
        self.d4 = DownBlock(128, 256)
        self.d5 = DownBlock(256, 512)

        self.u5 = UpBlock(512, 256, apply_dropout=False) # 推理时可关闭Dropout，或保持开启以增加多样性，这里默认关闭
        self.u6 = UpBlock(512, 128)
        self.u7 = nn.Upsample(scale_factor=2, mode='nearest')
        
        self.final_conv = nn.Sequential(
            nn.Conv2d(256, out_channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        d1 = self.d1(x)
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        d4 = self.d4(d3)
        d5 = self.d5(d4)

        u5 = self.u5(d5, d4)
        u6 = self.u6(u5, d3)
        u7 = self.u7(u6)
        
        return self.final_conv(u7)

# ---------------- 主干推理流程 ----------------
def main():
    # ================= 配置区 =================
    test_data_root = "../val_img1/"                    # 测试集文件夹路径
    model_weight_path = "./models/cgan_generator_epoch_14.pth" # 训练好的生成器权重路径
    save_root = "./eval_results/"                      # 结果保存根目录
    
    batch_size = 64
    max_samples = 10000                                # 最大抽取数量
    # ==========================================

    # 1. 创建保存目录
    gen_dir = os.path.join(save_root, "generated")
    target_dir = os.path.join(save_root, "target")
    os.makedirs(gen_dir, exist_ok=True)
    os.makedirs(target_dir, exist_ok=True)

    # 2. 准备数据
    dataset = InferenceDataset(test_data_root, max_samples=max_samples)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # 3. 加载模型
    generator = Generator().to(device)
    if os.path.exists(model_weight_path):
        generator.load_state_dict(torch.load(model_weight_path, map_location=device))
        print(f"成功加载生成器权重: {model_weight_path}")
    else:
        raise FileNotFoundError(f"未找到权重文件: {model_weight_path}")

    # 开启评估模式 (固定 BatchNorm 统计量，关闭 Dropout)
    generator.eval()

    # 4. 开始批量推理
    global_idx = 0
    with torch.no_grad():
        for cond, target in tqdm(dataloader, desc="推理进度"):
            cond = cond.to(device)
            target = target.to(device)
            
            # 模型前向生成
            fake_target = generator(cond)
            
            # 取消归一化，转回 [0, 255] 的 CPU Tensor
            fake_imgs = denormalize_img(fake_target.cpu())
            real_imgs = denormalize_img(target.cpu())
            
            current_batch_size = cond.shape[0]
            
            # 逐张保存
            for i in range(current_batch_size):
                # 提取单张图像，去掉多余维度 (1, 32, 32) -> (32, 32)
                gen_pil = Image.fromarray(fake_imgs[i].squeeze().numpy())
                tar_pil = Image.fromarray(real_imgs[i].squeeze().numpy())

                # 使用全局序号命名，保证绝对对应
                file_name = f"{global_idx:05d}.png"
                
                gen_pil.save(os.path.join(gen_dir, file_name))
                tar_pil.save(os.path.join(target_dir, file_name))
                
                global_idx += 1

    print("-" * 40)
    print("推理全部完成！")
    print(f"生成的图像已保存至: {gen_dir}")
    print(f"真实的图像已保存至: {target_dir}")
    print(f"总计生成: {global_idx} 对图像。")

if __name__ == "__main__":
    main()