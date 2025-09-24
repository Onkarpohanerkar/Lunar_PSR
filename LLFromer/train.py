# train.py - LLFormer training for 256x256 patch, batch 1, AMP enabled
# Displays PSNR and SSIM for each validation image per epoch

import os
import torch
import random
import numpy as np
import time
from tqdm import tqdm

from torch import nn, optim
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from torch.cuda.amp import autocast, GradScaler

# ----------------------------
# LLFormer imports
# ----------------------------
from .model.LLFormer import LLFormer
from .transform.data_RGB import get_training_data, get_validation_data2
from .utils import network_parameters
from .warmup_scheduler import GradualWarmupScheduler

# ----------------------------
# PSNR and SSIM helper functions
# ----------------------------
def torchPSNR(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return torch.tensor(100.0)
    psnr = 20 * torch.log10(1.0 / torch.sqrt(mse))
    return psnr

def torchSSIM(img1, img2):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    mu_x = img1.mean()
    mu_y = img2.mean()
    sigma_x = ((img1 - mu_x) ** 2).mean()
    sigma_y = ((img2 - mu_y) ** 2).mean()
    sigma_xy = ((img1 - mu_x) * (img2 - mu_y)).mean()
    ssim = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / ((mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2))
    return ssim

# ----------------------------
# Reproducibility
# ----------------------------
torch.backends.cudnn.benchmark = True
random.seed(1234)
np.random.seed(1234)
torch.manual_seed(1234)
torch.cuda.manual_seed_all(1234)

# ----------------------------
# Configuration
# ----------------------------
Train = {
    'TRAIN_DIR': r'D:\new\LLFormer\data\train',
    'VAL_DIR': r'D:\new\LLFormer\data\val',
    'TRAIN_PS': 256,
    'VAL_PS': 256,
    'SAVE_DIR': r'D:\new\LLFormer\results',
    'VAL_AFTER_EVERY': 1,
    'RESUME': False
}

OPT = {
    'BATCH': 1,
    'LR_INITIAL': 2e-4,
    'LR_MIN': 1e-6,
    'EPOCHS': 10
}

GPU = [0]
MODEL_MODE = 'LLFormer'

# ----------------------------
# Build model
# ----------------------------
print("==> Building LLFormer model...")
model_restored = LLFormer(inp_channels=3, out_channels=3,
                          dim=16, num_blocks=[2,4,8,16],
                          num_refinement_blocks=2, heads=[1,2,4,8],
                          ffn_expansion_factor=2.66, bias=False,
                          LayerNorm_type='WithBias', attention=True,
                          skip=False)

p_number = network_parameters(model_restored)
print(f"Number of parameters: {p_number}")
model_restored.cuda()

os.environ["CUDA_VISIBLE_DEVICES"] = ','.join([str(i) for i in GPU])
device_ids = list(range(torch.cuda.device_count()))
if len(device_ids) > 1:
    model_restored = nn.DataParallel(model_restored, device_ids=device_ids)

# ----------------------------
# Optimizer and Scheduler
# ----------------------------
optimizer = optim.Adam(model_restored.parameters(), lr=OPT['LR_INITIAL'], betas=(0.9,0.999), eps=1e-8)
warmup_epochs = 3
scheduler_cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, OPT['EPOCHS'] - warmup_epochs, eta_min=OPT['LR_MIN'])
scheduler = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=warmup_epochs, after_scheduler=scheduler_cosine)
scheduler.step()

# ----------------------------
# Loss and AMP
# ----------------------------
Charloss = nn.SmoothL1Loss()
scaler = GradScaler()

# ----------------------------
# Data
# ----------------------------
print("==> Loading datasets...")
train_dataset = get_training_data(Train['TRAIN_DIR'], {'patch_size': Train['TRAIN_PS']})
train_loader = DataLoader(train_dataset, batch_size=OPT['BATCH'], shuffle=True, num_workers=0, drop_last=False)

val_dataset = get_validation_data2(Train['VAL_DIR'], {'patch_size': Train['VAL_PS']})
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)

# ----------------------------
# Save directories
# ----------------------------
model_dir = os.path.join(Train['SAVE_DIR'], MODEL_MODE, 'models')
os.makedirs(model_dir, exist_ok=True)
log_dir = os.path.join(Train['SAVE_DIR'], MODEL_MODE, 'log')
os.makedirs(log_dir, exist_ok=True)
writer = SummaryWriter(log_dir=log_dir)

# ----------------------------
# Training Loop
# ----------------------------
best_psnr, best_ssim = 0, 0
start_epoch = 1
total_start_time = time.time()

for epoch in range(start_epoch, OPT['EPOCHS']+1):
    model_restored.train()
    epoch_loss = 0
    for i, data in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}")):
        optimizer.zero_grad()
        target = data[0].cuda()
        input_ = data[1].cuda()
        with autocast():
            restored = model_restored(input_)
            loss = Charloss(restored, target)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        epoch_loss += loss.item()
        torch.cuda.empty_cache()

    avg_loss = epoch_loss / len(train_loader)

    # ----------------------------
    # Validation
    # ----------------------------
    psnr_list, ssim_list = [], []
    if epoch % Train['VAL_AFTER_EVERY'] == 0:
        model_restored.eval()
        with torch.no_grad():
            for idx, val_data in enumerate(val_loader):
                target = val_data[0].cuda()
                input_ = val_data[1].cuda()
                h, w = target.shape[2], target.shape[3]
                restored = model_restored(input_)
                restored = restored[:, :, :h, :w]
                for res, tar in zip(restored, target):
                    psnr = torchPSNR(res, tar)
                    ssim = torchSSIM(res, tar)
                    psnr_list.append(psnr)
                    ssim_list.append(ssim)
                    print(f"Epoch {epoch} - Val Sample {idx+1} | PSNR: {psnr:.4f}, SSIM: {ssim:.4f}")

        psnr_val = torch.stack(psnr_list).mean().item()
        ssim_val = torch.stack(ssim_list).mean().item()

        # Save best models
        if psnr_val > best_psnr:
            best_psnr = psnr_val
            torch.save({'epoch': epoch, 'state_dict': model_restored.state_dict(),
                        'optimizer': optimizer.state_dict()},
                       os.path.join(model_dir, "model_bestPSNR.pth"))
        if ssim_val > best_ssim:
            best_ssim = ssim_val
            torch.save({'epoch': epoch, 'state_dict': model_restored.state_dict(),
                        'optimizer': optimizer.state_dict()},
                       os.path.join(model_dir, "model_bestSSIM.pth"))

    scheduler.step()
    torch.save({'epoch': epoch, 'state_dict': model_restored.state_dict(), 'optimizer': optimizer.state_dict()},
               os.path.join(model_dir, "model_latest.pth"))

    # ----------------------------
    # Epoch Summary
    # ----------------------------
    print(f"\n===== Epoch [{epoch}/{OPT['EPOCHS']}] Summary =====")
    print(f"Train Loss: {avg_loss:.4f}")
    print(f"Average Validation PSNR: {psnr_val:.4f}")
    print(f"Average Validation SSIM: {ssim_val:.4f}")
    print("="*50)

    writer.add_scalar('train/loss', avg_loss, epoch)
    writer.add_scalar('val/PSNR', psnr_val, epoch)
    writer.add_scalar('val/SSIM', ssim_val, epoch)

total_time = (time.time() - total_start_time)/3600
print(f"Total training time: {total_time:.2f} hours")
writer.close()
