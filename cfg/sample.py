import os
import math
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ---------------- 设备配置 ----------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"当前使用设备: {device}")

# ---------------- 图像辅助函数 ----------------
def normalize_img(x):
    x = np.array(x, dtype=np.float32)
    if x.max() > 1.5:  
        x = x / 127.5 - 1.0
    else:  
        x = x * 2.0 - 1.0
    return x

def denormalize_img(x):
    return ((x + 1) * 127.5).clamp(0, 255).to(torch.uint8)

# ---------------- 推理专用 Dataset ----------------
class InferenceDataset(Dataset):
    def __init__(self, data_root, target_size=32, template_size=128, max_samples=10000):
        self.target_size = target_size
        self.template_size = template_size
        
        input_files = sorted(glob.glob(os.path.join(data_root, "input_*.png")))
        target_files = sorted(glob.glob(os.path.join(data_root, "target_*.png")))
        
        assert len(input_files) == len(target_files), "输入与目标文件数量不匹配！"
        assert len(input_files) > 0, f"未在 {data_root} 找到 .png 数据文件"
        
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
        
        condition_tensor = torch.from_numpy(condition).float().unsqueeze(0)
        target_tensor = torch.from_numpy(target).float().unsqueeze(0)
        
        return condition_tensor, target_tensor

# ---------------- 模型组件定义 ----------------
class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=time.device, dtype=torch.float32) * -emb)
        emb = time.float()[:, None] * emb[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return emb

class ConditionEncoder(nn.Module):
    def __init__(self, in_ch=1, base_ch=64):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_ch, base_ch, 3, padding=1), nn.GroupNorm(8, base_ch), nn.SiLU())
        self.conv2 = nn.Sequential(nn.Conv2d(base_ch, base_ch*2, 3, stride=2, padding=1), nn.GroupNorm(8, base_ch*2), nn.SiLU())
        self.conv3 = nn.Sequential(nn.Conv2d(base_ch*2, base_ch*4, 3, stride=2, padding=1), nn.GroupNorm(8, base_ch*4), nn.SiLU())
        self.conv4 = nn.Sequential(nn.Conv2d(base_ch*4, base_ch*4, 3, stride=2, padding=1), nn.GroupNorm(8, base_ch*4), nn.SiLU())
        self.conv5 = nn.Sequential(nn.Conv2d(base_ch*4, base_ch*8, 3, stride=2, padding=1), nn.GroupNorm(8, base_ch*8), nn.SiLU())

    def forward(self, cond):
        h1 = self.conv1(cond)
        h2 = self.conv2(h1)
        h3 = self.conv3(h2)
        h4 = self.conv4(h3)
        h5 = self.conv5(h4)
        return {'128': h1, '64': h2, '32': h3, '16': h4, '8': h5}

class MultiScaleUNet(nn.Module):
    def __init__(self, target_size=32):
        super().__init__()
        self.condition_encoder = ConditionEncoder()
        
        self.time_embed = nn.Sequential(
            TimeEmbedding(64), nn.Linear(64, 256), nn.SiLU(), nn.Linear(256, 256)
        )
        
        self.enc1 = nn.Sequential(nn.Conv2d(1, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU())
        self.enc2 = nn.Sequential(nn.Conv2d(64 + 256, 128, 3, padding=1, stride=2), nn.GroupNorm(8, 128), nn.SiLU())
        self.enc3 = nn.Sequential(nn.Conv2d(128, 256, 3, padding=1, stride=2), nn.GroupNorm(8, 256), nn.SiLU())
        
        self.mid = nn.Sequential(
            nn.Conv2d(256 + 512, 512, 3, padding=1), nn.GroupNorm(8, 512), nn.SiLU(),
            nn.Conv2d(512, 256, 3, padding=1), nn.GroupNorm(8, 256), nn.SiLU()
        )
        
        self.dec3 = nn.Sequential(nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), nn.GroupNorm(8, 128), nn.SiLU())
        self.dec2 = nn.Sequential(nn.ConvTranspose2d(256, 64, 4, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU())
        self.dec1 = nn.Sequential(nn.Conv2d(128 + 256, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(), nn.Conv2d(64, 1, 3, padding=1))
        
        self.time_proj1 = nn.Linear(256, 64)
        self.time_proj2 = nn.Linear(256, 128)
        self.time_proj3 = nn.Linear(256, 256)

    def forward(self, x, t, cond):
        x = x.float()
        cond = cond.float()
        t = t.long()
        
        cond_features = self.condition_encoder(cond)
        t_emb = self.time_embed(t)
        
        h1 = self.enc1(x)
        h1 = h1 + self.time_proj1(t_emb)[:, :, None, None]
        cond_32 = cond_features['32']
        if cond_32.shape[2:] != h1.shape[2:]:
            cond_32 = F.interpolate(cond_32, size=h1.shape[2:], mode='nearest')
        h1_with_cond = torch.cat([h1, cond_32], dim=1)
        
        h2 = self.enc2(h1_with_cond)
        h2 = h2 + self.time_proj2(t_emb)[:, :, None, None]
        
        h3 = self.enc3(h2)
        h3 = h3 + self.time_proj3(t_emb)[:, :, None, None]
        
        cond_8 = cond_features['8']
        if cond_8.shape[2:] != h3.shape[2:]:
            cond_8 = F.interpolate(cond_8, size=h3.shape[2:], mode='nearest')
        h3_with_cond = torch.cat([h3, cond_8], dim=1)
        h = self.mid(h3_with_cond)
        
        h = self.dec3(h)
        if h.shape[2:] != h2.shape[2:]:
            h = F.interpolate(h, size=h2.shape[2:], mode='nearest')
        h = torch.cat([h, h2], dim=1)
        
        h = self.dec2(h)
        if h.shape[2:] != h1.shape[2:]:
            h = F.interpolate(h, size=h1.shape[2:], mode='nearest')
        if cond_32.shape[2:] != h1.shape[2:]:
            cond_32 = F.interpolate(cond_32, size=h1.shape[2:], mode='nearest')
        h_with_skip_and_cond = torch.cat([h, h1, cond_32], dim=1)
        
        h = self.dec1(h_with_skip_and_cond)
        return h

# ---------------- 扩散过程定义 ----------------
class SimpleDiffusion:
    def __init__(self, timesteps=1000, device='cuda'):
        self.timesteps = timesteps
        self.device = device
        betas = torch.linspace(1e-4, 2e-2, timesteps, dtype=torch.float32, device=device)
        self.betas = betas
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    @torch.no_grad()
    def sample(self, model, cond, shape, steps=50, cfg_scale=3.0):
        b = shape[0]
        x = torch.randn(shape, device=self.device, dtype=torch.float32)
        
        # 构造空条件，用于 Classifier-Free Guidance
        cond_null = torch.zeros_like(cond)
        step_size = self.timesteps // steps
        
        for i in reversed(range(0, self.timesteps, step_size)):
            t = torch.full((b,), i, device=self.device, dtype=torch.long)
            
            # 分别计算有条件噪声和无条件噪声
            eps_cond = model(x, t, cond)
            eps_uncond = model(x, t, cond_null)
            
            # 应用 CFG 公式外推
            eps = eps_uncond + cfg_scale * (eps_cond - eps_uncond)
            
            alpha = self.alphas[i]
            alpha_cumprod = self.alphas_cumprod[i]
            beta = self.betas[i]
            
            pred_x0 = (x - torch.sqrt(1 - alpha_cumprod) * eps) / torch.sqrt(alpha_cumprod)
            pred_x0 = pred_x0.clamp(-1, 1)
            
            if i > 0:
                noise = torch.randn_like(x)
                x = torch.sqrt(alpha) * pred_x0 + torch.sqrt(beta) * noise
            else:
                x = pred_x0
                
        return x

# ---------------- 主干推理流程 ----------------
def main():
    # ================= 配置区 =================
    test_data_root = "../val_img/"                    # 测试集文件夹路径
    model_weight_path = "./checkpoints/multiscale_model_epoch_6.pt"  # 扩散模型预训练权重路径
    save_root = "./eval_results/"            # 结果保存根目录
    
    target_size = 32
    template_size = 128
    batch_size = 64                                    # 采样时的Batch Size (扩散模型对显存要求较高，可能需要调小)
    max_samples = 10000                                # 最大抽取数量
    
    # 扩散模型推理超参数
    sampling_steps = 50                                # 采样步数 (步数越少越快，但质量可能下降)
    cfg_scale = 1.0                                    # Classifier-Free Guidance 引导强度
    # ==========================================

    # 1. 创建保存目录
    gen_dir = os.path.join(save_root, "generated")
    target_dir = os.path.join(save_root, "target")
    os.makedirs(gen_dir, exist_ok=True)
    os.makedirs(target_dir, exist_ok=True)

    # 2. 准备数据
    dataset = InferenceDataset(test_data_root, target_size, template_size, max_samples=max_samples)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # 3. 加载模型
    model = MultiScaleUNet(target_size).to(device)
    if os.path.exists(model_weight_path):
        model.load_state_dict(torch.load(model_weight_path, map_location=device))
        print(f"成功加载扩散模型权重: {model_weight_path}")
    else:
        raise FileNotFoundError(f"未找到权重文件: {model_weight_path}")

    model.eval()

    # 4. 初始化扩散器
    diffusion = SimpleDiffusion(device=device)

    # 5. 开始批量推理
    global_idx = 0
    with torch.no_grad():
        for cond, target in tqdm(dataloader, desc="扩散模型采样进度"):
            cond = cond.to(device)
            target = target.to(device)
            current_batch_size = cond.shape[0]
            
            # 使用 CFG 进行多步采样
            samples = diffusion.sample(
                model, 
                cond, 
                shape=(current_batch_size, 1, target_size, target_size),
                steps=sampling_steps,
                cfg_scale=cfg_scale 
            )
            
            # 取消归一化，转回 [0, 255] 的 CPU Tensor
            fake_imgs = denormalize_img(samples.cpu())
            real_imgs = denormalize_img(target.cpu())
            
            # 逐张保存
            for i in range(current_batch_size):
                gen_pil = Image.fromarray(fake_imgs[i].squeeze().numpy())
                tar_pil = Image.fromarray(real_imgs[i].squeeze().numpy())

                # 使用全局序号命名，保证与cGAN产生的图像命名逻辑完全一致
                file_name = f"{global_idx:05d}.png"
                
                gen_pil.save(os.path.join(gen_dir, file_name))
                tar_pil.save(os.path.join(target_dir, file_name))
                
                global_idx += 1

    print("-" * 40)
    print("扩散模型推理全部完成！")
    print(f"生成的图像已保存至: {gen_dir}")
    print(f"真实的图像已保存至: {target_dir}")
    print(f"总计生成: {global_idx} 对图像。")

if __name__ == "__main__":
    main()