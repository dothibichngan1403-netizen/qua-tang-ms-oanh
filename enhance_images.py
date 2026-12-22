# -*- coding: utf-8 -*-
"""
Giai đoạn 2: Tự động khử mờ & làm nét ảnh cũ bằng Python (Pillow + OpenCV)
- Tự động cài pillow & opencv-python-headless nếu môi trường chưa có.
- Sao lưu ảnh gốc vào D:\AntiGravity\Temp\qua-tang-ms-oanh-work\raw_images (chỉ 1 lần).
- Khử nhiễu hạt nhẹ -> CLAHE dịu (xóa lớp sương mờ) -> nâng độ phân giải 2x Lanczos
  nếu orig_w < 1000 (kèm bilateralFilter làm mịn viền) -> Unsharp Mask vừa phải.
- Xuất metadata vào assets/images/image_metadata.json.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path


def ensure_packages():
    missing = []
    try:
        import PIL  # noqa: F401
    except ImportError:
        missing.append("pillow")
    try:
        import cv2  # noqa: F401
    except ImportError:
        missing.append("opencv-python-headless")
    if missing:
        print("Dang cai dat thu vien con thieu:", missing)
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


ensure_packages()

import cv2
import numpy as np
from PIL import Image, ImageOps

PROJECT_DIR = Path(__file__).resolve().parent
IMAGES_DIR = PROJECT_DIR / "assets" / "images"
RAW_BACKUP_DIR = Path(r"D:\AntiGravity\Temp\qua-tang-ms-oanh-work\raw_images")
META_PATH = IMAGES_DIR / "image_metadata.json"

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def enhance_single(src_path: Path, dst_path: Path) -> dict:
    # Đọc ảnh gốc bằng Pillow và giữ đúng chiều EXIF
    pil_im = Image.open(src_path)
    pil_im = ImageOps.exif_transpose(pil_im)
    if pil_im.mode != "RGB":
        pil_im = pil_im.convert("RGB")
    orig_w, orig_h = pil_im.size
    below_hd = (orig_w < 1280 and orig_h < 720) or (orig_w < 1000)

    rgb = np.array(pil_im, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # 1. Khử nhiễu hạt nhẹ giữ chi tiết khuôn mặt
    bgr = cv2.fastNlMeansDenoisingColored(
        bgr, None, h=4, hColor=4, templateWindowSize=7, searchWindowSize=21
    )

    # 2. Cân bằng tương phản cục bộ dịu (CLAHE) trên kênh L (LAB) để xóa sương mờ
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_chan)
    l_blend = cv2.addWeighted(l_clahe, 0.65, l_chan, 0.35, 0)
    lab_merged = cv2.merge((l_blend, a_chan, b_chan))
    bgr = cv2.cvtColor(lab_merged, cv2.COLOR_LAB2BGR)

    # 3. Nâng độ phân giải 2x Lanczos nếu chiều rộng < 1000px + làm mịn viền giữ biên
    upscaled_2x = False
    if orig_w < 1000:
        new_w, new_h = orig_w * 2, orig_h * 2
        rgb_tmp = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_up = Image.fromarray(rgb_tmp).resize((new_w, new_h), Image.Resampling.LANCZOS)
        bgr = cv2.cvtColor(np.array(pil_up, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        bgr = cv2.bilateralFilter(bgr, d=5, sigmaColor=22, sigmaSpace=22)
        upscaled_2x = True

    # 4. Unsharp Mask vừa phải giúp đường nét rõ tự nhiên, không gắt màu da
    blurred = cv2.GaussianBlur(bgr, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(bgr, 1.32, blurred, -0.32, 0)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

    final_h, final_w = sharpened.shape[:2]
    final_rgb = cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB)
    out_pil = Image.fromarray(final_rgb)

    out_name = src_path.stem + ".jpg"
    out_file = dst_path / out_name
    out_pil.save(out_file, format="JPEG", quality=90, optimize=True, progressive=True)

    if final_w > final_h * 1.15:
        orientation = "landscape"
    elif final_h > final_w * 1.15:
        orientation = "portrait"
    else:
        orientation = "square"

    return {
        "filename": out_name,
        "orig_w": int(orig_w),
        "orig_h": int(orig_h),
        "final_w": int(final_w),
        "final_h": int(final_h),
        "upscaled_2x": upscaled_2x,
        "below_hd": below_hd,
        "orientation": orientation,
        "bytes": int(out_file.stat().st_size),
    }


def main():
    if not IMAGES_DIR.exists():
        raise FileNotFoundError(f"Khong tim thay thu muc anh: {IMAGES_DIR}")

    RAW_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    current_files = sorted(
        f for f in IMAGES_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS
    )
    if not current_files:
        print("Khong co file anh nao trong", IMAGES_DIR)
        return 1

    # Sao lưu bản thô 1 lần để chạy lại không bị xử lý chồng lặp
    for f in current_files:
        backup_f = RAW_BACKUP_DIR / f.name
        if not backup_f.exists():
            shutil.copy2(f, backup_f)

    # Luôn đọc nguồn từ RAW_BACKUP_DIR đối với các file hiện có trong IMAGES_DIR
    results = []
    print(f"{'filename':<18} | {'orig':<11} -> {'final':<11} | {'upscaled':<8} | {'below_hd':<8} | {'KB':>6}")
    print("-" * 80)
    for f in current_files:
        src = RAW_BACKUP_DIR / f.name if (RAW_BACKUP_DIR / f.name).exists() else f
        meta = enhance_single(src, IMAGES_DIR)
        results.append(meta)
        orig_s = f"{meta['orig_w']}x{meta['orig_h']}"
        final_s = f"{meta['final_w']}x{meta['final_h']}"
        print(
            f"{meta['filename']:<18} | {orig_s:<11} -> {final_s:<11} | "
            f"{str(meta['upscaled_2x']):<8} | {str(meta['below_hd']):<8} | {meta['bytes']//1024:>6}"
        )

    META_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("-" * 80)
    print(f"Da xu ly xong {len(results)} anh va luu metadata tai: {META_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
