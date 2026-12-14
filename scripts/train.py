# pyrefly: ignore [missing-import]
from ultralytics import YOLO
# pyrefly: ignore [missing-import]
import torch
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.logger import logger

# Mutlak yol vererek Ultralytics'in global runs_dir ayarini devre disi birakiyoruz.
RUNS_DIR = os.path.join(ROOT_DIR, "runs")
DATA_YAML = os.path.join(ROOT_DIR, "datasets", "data.yaml")

def main():
    if not torch.cuda.is_available():
        logger.critical("CUDA bulunamadı! Eğitim iptal edildi.")
        return

    gpu_name = torch.cuda.get_device_name(0)
    logger.info(f"GPU Algılandı: {gpu_name}. Eğitim başlıyor!")

    model = YOLO("yolov8s.pt")

    try:
        # datasets/ altindaki aktif el tespiti veri setiyle egitim yapilir.
        model.train(
            data=DATA_YAML,
            epochs=50,
            imgsz=640,
            batch=8,          # 6GB VRAM (RTX 4050) icin guvenli batch boyutu
            device=0,
            amp=False,        # Kucuk veri setlerinde NaN loss onlemek icin kapali
            lr0=0.001,        # Stabil ogrenme orani
            cache=True,
            workers=4,
            optimizer="AdamW",
            project=RUNS_DIR, # Mutlak yol - global runs_dir ayarini devre disi birakir
            name="el_modelim_v1",
            patience=15,      # 15 epoch boyunca iyilesme olmazsa erken durdurur
            verbose=True
        )
        logger.info("Eğitim tamamlandı!")
        logger.info(f"En iyi model: {os.path.join(RUNS_DIR, 'el_modelim_v1', 'weights', 'best.pt')}")

    except torch.cuda.OutOfMemoryError:
        logger.error("[M-03] VRAM yetersiz! batch değerini 8'e düşür ve tekrar dene.")
    except Exception as e:
        logger.error(f"Eğitim hatası: {e}")

if __name__ == "__main__":
    main()
