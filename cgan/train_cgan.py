import os
import glob
import time
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter  # 导入TensorBoard
from datetime import datetime  # 用于生成时间戳

# 设置Matplotlib为无头模式，防止在没有GUI的服务器上报错
plt.switch_backend('agg')

# ---------------- 设备配置 ----------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# ---------------- 路径配置 ----------------
DATA_ROOT = "../train_img"  # 替换为你的本地数据文件夹路径
models_dir = "./models"
samples_dir = "./samples"
os.makedirs(models_dir, exist_ok=True)
os.makedirs(samples_dir, exist_ok=True)

# ---------------- 图像处理与可视化辅助函数 ----------------
def normalize_img(x):
    x = np.array(x, dtype=np.float32)
    if x.max() > 1.5:  # 0~255范围
        x = x / 127.5 - 1.0
    else:  # 0~1范围
        x = x * 2.0 - 1.0
    return x

def denormalize_img(x):
    return ((x + 1) * 127.5).clamp(0, 255).to(torch.uint8)

def save_image(tensor, path):
    img = denormalize_img(tensor.squeeze(0).cpu())
    Image.fromarray(img.numpy()).save(path)

def create_single_comparison(condition, target, generated, save_path, epoch, idx):
    cond_img = denormalize_img(condition.squeeze(0).cpu()).numpy()
    target_img = denormalize_img(target.squeeze(0).cpu()).numpy()
    gen_img = denormalize_img(generated.squeeze(0).cpu()).numpy()
    
    size = 128
    cond_pil = Image.fromarray(cond_img).resize((size, size), Image.NEAREST)
    target_pil = Image.fromarray(target_img).resize((size, size), Image.NEAREST)
    gen_pil = Image.fromarray(gen_img).resize((size, size), Image.NEAREST)
    
    label_height = 30
    total_width = size * 3
    total_height = size + label_height
    comparison = Image.new('RGB', (total_width, total_height), color='white')
    
    comparison.paste(cond_pil, (0, label_height))
    comparison.paste(target_pil, (size, label_height))  
    comparison.paste(gen_pil, (size*2, label_height))
    
    draw = ImageDraw.Draw(comparison)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except:
        font = ImageFont.load_default()
    
    labels = ['Input (128x128)', 'Target (32x32)', 'Generated (32x32)']
    for i, label in enumerate(labels):
        x_pos = i * size + 10
        if font:
            draw.text((x_pos, 8), label, fill='black', font=font)
    
    comparison.save(save_path)
    return comparison

def create_comparison_grid(conditions, targets, generated, epoch, save_path):
    try:
        n_samples = len(conditions)
        fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4*n_samples))
        
        if n_samples == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(n_samples):
            cond_np = denormalize_img(conditions[i].squeeze(0).cpu()).numpy()
            target_np = denormalize_img(targets[i].squeeze(0).cpu()).numpy()  
            gen_np = denormalize_img(generated[i].squeeze(0).cpu()).numpy()
            
            axes[i, 0].imshow(cond_np, cmap='gray')
            axes[i, 0].set_title(f'Input (128×128)', fontsize=12)
            axes[i, 0].axis('off')
            
            axes[i, 1].imshow(target_np, cmap='gray')
            axes[i, 1].set_title(f'Target (32×32)', fontsize=12)
            axes[i, 1].axis('off')
            
            axes[i, 2].imshow(gen_np, cmap='gray')
            axes[i, 2].set_title(f'Generated (32×32)', fontsize=12) 
            axes[i, 2].axis('off')
        
        plt.suptitle(f'Epoch {epoch} - Comparison Results', fontsize=16, y=0.98)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        print(f"创建网格失败: {e}")
        for i, (cond, target, gen) in enumerate(zip(conditions, targets, generated)):
            simple_path = save_path.replace('.png', f'_sample_{i}.png')
            create_single_comparison(cond, target, gen, simple_path, epoch, i)

def save_comparison(condition, target, generated, path, epoch, idx):
    try:
        comparison_path = path.replace('.png', f'_comparison.png')
        create_single_comparison(condition, target, generated, comparison_path, epoch, idx)
        save_image(condition, path.replace('.png', f'_input.png'))
        save_image(target, path.replace('.png', f'_target.png'))
        save_image(generated, path.replace('.png', f'_generated.png'))
    except Exception as e:
        print(f"保存对比图像出错: {e}")
        save_image(condition, path.replace('.png', f'_input.png'))
        save_image(target, path.replace('.png', f'_target.png'))
        save_image(generated, path.replace('.png', f'_generated.png'))

# ---------------- Dataset ----------------
class MultiScaleDataset(Dataset):
    def __init__(self, data_root, target_size=32, template_size=128):
        self.target_size = target_size
        self.template_size = template_size
        
        input_files = sorted(glob.glob(os.path.join(data_root, "input_*.png")))
        target_files = sorted(glob.glob(os.path.join(data_root, "target_*.png")))
        
        assert len(input_files) == len(target_files), f"文件数量不匹配: input={len(input_files)}, target={len(target_files)}"
        assert len(input_files) > 0, f"未在 {data_root} 找到 .png 数据文件"
        
        self.data_pairs = list(zip(input_files, target_files))
        print(f"加载了 {len(self.data_pairs)} 个数据对")
        print(f"条件图像尺寸: {template_size}x{template_size}")
        print(f"目标图像尺寸: {target_size}x{target_size}")

    def __len__(self):
        return len(self.data_pairs)

    def __getitem__(self, idx):
        input_path, target_path = self.data_pairs[idx]
        
        try:
            template_img = Image.open(input_path).convert('L')
            target_img = Image.open(target_path).convert('L')
            
            template = np.array(template_img, dtype=np.float32) / 255.0
            target = np.array(target_img, dtype=np.float32) / 255.0
            
            condition = normalize_img(template)
            target = normalize_img(target)
            
            if random.random() < 0: 
                condition = np.zeros_like(condition)
            
            condition_tensor = torch.from_numpy(condition).float().unsqueeze(0)
            target_tensor = torch.from_numpy(target).float().unsqueeze(0)
            
            return condition_tensor, target_tensor
            
        except Exception as e:
            print(f"加载数据出错 {input_path}: {e}")
            return (torch.zeros(1, self.template_size, self.template_size), 
                    torch.zeros(1, self.target_size, self.target_size))

# ---------------- 模型组件 ----------------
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

        self.u5 = UpBlock(512, 256, apply_dropout=True)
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

class Discriminator(nn.Module):
    def __init__(self, in_channels=1):
        super().__init__()
        def d_layer(in_c, out_c, stride=2, bn=True, k=4, p=1):
            layers = [
                nn.Conv2d(in_c, out_c, kernel_size=k, stride=stride, padding=p, bias=not bn),
                nn.LeakyReLU(0.2, inplace=True)
            ]
            if bn:
                layers.append(nn.BatchNorm2d(out_c, momentum=0.8))
            return nn.Sequential(*layers)

        self.db1 = d_layer(in_channels, 16, stride=2, bn=False)
        self.db2 = d_layer(16, 32, stride=2)
        self.da1 = d_layer(in_channels, 32, stride=1, k=3, p=1)

        self.d1 = d_layer(32 + 32, 64, bn=False)
        self.d2 = d_layer(64, 128)
        self.d3 = d_layer(128, 256)
        self.validity = nn.Conv2d(256, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, img_B, img_A):
        db2 = self.db2(self.db1(img_B))
        da1 = self.da1(img_A)
        combined = torch.cat([db2, da1], dim=1)
        d3 = self.d3(self.d2(self.d1(combined)))
        return self.validity(d3)

def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm2d') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)

# ---------------- 主流程 ----------------
def main():
    # ========== TensorBoard 配置 ==========
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"./tensorboard_logs/run_{timestamp}"
    writer = SummaryWriter(log_dir=log_dir)
    print(f"TensorBoard日志保存路径: {log_dir}")
    # ======================================

    batch_size = 4096  # 注意：这么大的Batch Size可能需要很大的显存，如果OOM请调小
    dataset = MultiScaleDataset(DATA_ROOT, target_size=32, template_size=128)
    
    train_loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=4,
        pin_memory=True
    )

    generator = Generator().to(device)
    discriminator = Discriminator().to(device)

    generator.apply(weights_init_normal)
    discriminator.apply(weights_init_normal)

    criterion_GAN = nn.BCEWithLogitsLoss().to(device)
    criterion_L1 = nn.L1Loss().to(device)

    gen_opt = optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    disc_opt = optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))

    LAMBDA = 100
    EPOCHS = 100 # 根据需要调整总轮数
    steps_per_epoch = len(train_loader)
    
    global_step = 0

    for epoch in range(EPOCHS):
        print(f"\n===== Epoch {epoch+1}/{EPOCHS} =====")
        start = time.time()
        
        generator.train()
        discriminator.train()
        
        avg_gen_loss = []
        avg_disc_loss = []

        for step, (real_B, real_A) in enumerate(train_loader):
            real_B = real_B.to(device) 
            real_A = real_A.to(device) 

            # 训练判别器
            disc_opt.zero_grad()
            pred_real = discriminator(real_B, real_A)
            loss_real = criterion_GAN(pred_real, torch.ones_like(pred_real))

            fake_A = generator(real_B)
            pred_fake = discriminator(real_B, fake_A.detach())
            loss_fake = criterion_GAN(pred_fake, torch.zeros_like(pred_fake))

            loss_D = (loss_real + loss_fake) * 0.5
            loss_D.backward()
            disc_opt.step()

            # 训练生成器
            gen_opt.zero_grad()
            pred_fake_gen = discriminator(real_B, fake_A)
            loss_G_GAN = criterion_GAN(pred_fake_gen, torch.ones_like(pred_fake_gen))
            loss_G_L1 = criterion_L1(fake_A, real_A)
            
            loss_G = loss_G_GAN + LAMBDA * loss_G_L1
            loss_G.backward()
            gen_opt.step()

            avg_gen_loss.append(loss_G.item())
            avg_disc_loss.append(loss_D.item())

            # 记录 Step Loss 到 TensorBoard
            writer.add_scalar('Train/Loss_G_Step', loss_G.item(), global_step)
            writer.add_scalar('Train/Loss_D_Step', loss_D.item(), global_step)
            global_step += 1

            if step % 50 == 0:
                print(f"  step {step}/{steps_per_epoch}  Gen Loss: {loss_G.item():.4f}  Disc Loss: {loss_D.item():.4f}")

        # 记录 Epoch 平均 Loss 到 TensorBoard
        if avg_gen_loss:
            writer.add_scalar('Train/Loss_G_Epoch', np.mean(avg_gen_loss), epoch)
            writer.add_scalar('Train/Loss_D_Epoch', np.mean(avg_disc_loss), epoch)
            print(f"  Epoch 平均 Generator loss: {np.mean(avg_gen_loss):.4f}")
            print(f"  Epoch 平均 Discriminator loss: {np.mean(avg_disc_loss):.4f}")

        elapsed = time.time() - start
        print(f"Epoch {epoch+1} 用时 {elapsed:.1f} 秒")

        # =======================================================
        # 每 2 轮进行一次模型保存、采样生成与可视化
        # =======================================================
        if epoch % 2 == 0:
            # ---> 新增：每两轮保存一次权重 <---
            gen_save_path = os.path.join(models_dir, f"cgan_generator_epoch_{epoch}.pth")
            disc_save_path = os.path.join(models_dir, f"cgan_discriminator_epoch_{epoch}.pth")
            
            torch.save(generator.state_dict(), gen_save_path)
            torch.save(discriminator.state_dict(), disc_save_path)
            print(f"  --> 已保存第 {epoch} 轮的模型权重到 {models_dir}")
            
            try:
                generator.eval() # 开启评估模式 (关闭Dropout等)
                with torch.no_grad():
                    # 从DataLoader随便抓取一个批次的数据用于可视化验证
                    batch_data = next(iter(train_loader))
                    cond_batch = batch_data[0][:4].to(device)  # 只取前4张图
                    target_batch = batch_data[1][:4].to(device)
                    
                    # 生成预测结果 (cGAN的生成是一步到位的)
                    samples = generator(cond_batch)
                    
                    # 保存独立的对比图像
                    for i in range(min(4, samples.size(0))):
                        save_comparison(
                            condition=cond_batch[i], 
                            target=target_batch[i],
                            generated=samples[i],
                            path=f"./samples/epoch_{epoch}_sample_{i}.png",
                            epoch=epoch,
                            idx=i
                        )
                    
                    # 创建并保存对比网格图
                    grid_path = f"./samples/epoch_{epoch}_grid.png"
                    create_comparison_grid(
                        conditions=cond_batch,
                        targets=target_batch,
                        generated=samples,
                        epoch=epoch,
                        save_path=grid_path
                    )
                    
                    # 归一化图像到 [0, 1] 范围，用于推送到 TensorBoard
                    cond_imgs = denormalize_img(cond_batch) / 255.0     # (4,1,128,128)
                    target_imgs = denormalize_img(target_batch) / 255.0 # (4,1,32,32)
                    gen_imgs = denormalize_img(samples) / 255.0         # (4,1,32,32)
                    
                    writer.add_images('Images/Input_128x128', cond_imgs, epoch, dataformats='NCHW')
                    writer.add_images('Images/Target_32x32', target_imgs, epoch, dataformats='NCHW')
                    writer.add_images('Images/Generated_32x32', gen_imgs, epoch, dataformats='NCHW')
                    
                    # 将32x32的目标和生成图上采样到128x128，以便在同一画面里横向拼接
                    target_imgs_upscaled = F.interpolate(target_imgs, size=(128, 128), mode='nearest')
                    gen_imgs_upscaled = F.interpolate(gen_imgs, size=(128, 128), mode='nearest')
                    
                    # 拼接成 [Input, Target, Generated] 横向排布
                    comparison_grid = torch.cat([cond_imgs, target_imgs_upscaled, gen_imgs_upscaled], dim=3)
                    writer.add_images('Images/Comparison_Grid', comparison_grid, epoch, dataformats='NCHW')
                    
                print(f"  --> 已保存第 {epoch} 轮的采样样本到 ./samples/ 并同步至 TensorBoard")
            except Exception as e:
                print(f"  --> 采样阶段出现错误: {e}")

    # 训练结束，保存最终模型
    weights_path = os.path.join(models_dir, "cgan_generator_latest.pth")
    torch.save(generator.state_dict(), weights_path)
    
    # 额外保存一下最终判别器（可选）
    disc_weights_path = os.path.join(models_dir, "cgan_discriminator_latest.pth")
    torch.save(discriminator.state_dict(), disc_weights_path)
    
    writer.close()
    print(f"\n训练完成！最终生成器权重已保存: {weights_path}")
    print(f"TensorBoard日志已保存完成，可通过命令查看: tensorboard --logdir={log_dir}")

if __name__ == "__main__":
    main()