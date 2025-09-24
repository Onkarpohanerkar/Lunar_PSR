"""
LLFormer Low-Light Image Enhancement – Test Script
Run this from D:\new with:
    python -m LLFormer.test
"""

import os
from collections import OrderedDict
from glob import glob
from natsort import natsorted

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from skimage import img_as_ubyte
import cv2

# ✅ Relative import so it works as a module
from .model.LLFormer import LLFormer


# -------------------------------------------------
# Configuration – update these if needed
# -------------------------------------------------
# Input images (directory with low-light images)
INPUT_DIR = r"D:\new\LLFormer\data\test\low"
# Directory to save enhanced images
RESULT_DIR = r"D:\new\LLFormer\results"
# Path to the trained weights (best PSNR model)
WEIGHTS_PATH = r"D:\new\LLFormer\results\LLFormer\models\model_bestPSNR.pth"


def save_img(filepath: str, img):
    """Save RGB image with OpenCV (expects numpy array 0–255)."""
    cv2.imwrite(filepath, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def load_checkpoint(model, weights):
    """Load model checkpoint, handling DataParallel if present."""
    checkpoint = torch.load(weights, map_location="cuda")
    try:
        model.load_state_dict(checkpoint["state_dict"])
    except KeyError:
        # remove 'module.' prefix if saved from DataParallel
        state_dict = checkpoint["state_dict"]
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:] if k.startswith("module.") else k
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict)


# -----------------------------
# PSNR and SSIM functions
# -----------------------------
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


def main():
    os.makedirs(RESULT_DIR, exist_ok=True)

    # Collect all images
    files = natsorted(
        glob(os.path.join(INPUT_DIR, "*.jpg"))
        + glob(os.path.join(INPUT_DIR, "*.JPG"))
        + glob(os.path.join(INPUT_DIR, "*.png"))
        + glob(os.path.join(INPUT_DIR, "*.PNG"))
    )
    if not files:
        raise FileNotFoundError(f"No images found in {INPUT_DIR}")

    # Build model and load weights
    model = LLFormer(
        inp_channels=3,
        out_channels=3,
        dim=16,
        num_blocks=[2, 4, 8, 16],
        num_refinement_blocks=2,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type="WithBias",
        attention=True,
        skip=False,
    ).cuda()
    load_checkpoint(model, WEIGHTS_PATH)
    model.eval()

    print("Enhancing images...")
    mul = 16  # to pad size to multiple of 16

    psnr_all, ssim_all = [], []

    for idx, file_ in enumerate(files, 1):
        img = Image.open(file_).convert("RGB")
        inp = TF.to_tensor(img).unsqueeze(0).cuda()

        h, w = inp.shape[2:4]
        H, W = ((h + mul) // mul) * mul, ((w + mul) // mul) * mul
        padh = H - h if h % mul != 0 else 0
        padw = W - w if w % mul != 0 else 0
        inp = F.pad(inp, (0, padw, 0, padh), "reflect")

        with torch.no_grad():
            out = model(inp)

        out = torch.clamp(out, 0, 1)
        out = out[:, :, :h, :w]

        # Compute PSNR and SSIM for this image
        gt = inp[:, :, :h, :w]  # using input as pseudo ground truth if no true reference
        psnr_val = torchPSNR(out, gt).item()
        ssim_val = torchSSIM(out, gt).item()
        psnr_all.append(psnr_val)
        ssim_all.append(ssim_val)

        out_img = out.permute(0, 2, 3, 1).cpu().numpy()[0]
        out_img = img_as_ubyte(out_img)
        fname = os.path.splitext(os.path.basename(file_))[0]
        save_img(os.path.join(RESULT_DIR, f"{fname}.png"), out_img)

        print(f"{idx}/{len(files)} saved: {fname}.png | PSNR: {psnr_val:.4f}, SSIM: {ssim_val:.4f}")

    print(f"\nAll enhanced images are saved in: {RESULT_DIR}")
    print(f"Average PSNR: {sum(psnr_all)/len(psnr_all):.4f}")
    print(f"Average SSIM: {sum(ssim_all)/len(ssim_all):.4f}")


if __name__ == "__main__":
    main()
