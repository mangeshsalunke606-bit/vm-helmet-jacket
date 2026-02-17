import yaml
import torch
from ultralytics import YOLO
from pathlib import Path


# ─────────────────────────────────────────────
#  CONFIGURATION  –  edit these values if needed
# ─────────────────────────────────────────────
DATA_YAML   = r"D:\Vm_helmet_jacket\data\data.yaml"
MODEL_NAME  = "yolov8n.pt"    # yolov8n / yolov8s / yolov8m / yolov8l / yolov8x
EPOCHS      = 100              # total training epochs
IMG_SIZE    = 640              # input image size
BATCH_SIZE  = 8                # lowered for CPU; use 16 if you have a GPU
WORKERS     = 2                # keep low on Windows/CPU
PROJECT_DIR = r"D:\Vm_helmet_jacket\runs"
RUN_NAME    = "helmet_jacket_v1"
DEVICE      = "0" if torch.cuda.is_available() else "cpu"
PATIENCE    = 20               # early-stop if no improvement for N epochs
# ─────────────────────────────────────────────


def verify_data_yaml(yaml_path: str) -> dict:
    """
    Reads data.yaml, checks required keys, and verifies
    that every image folder actually exists on disk.
    """
    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"data.yaml not found:\n  {yaml_path}")

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    for key in ("train", "val", "nc", "names"):
        if key not in cfg:
            raise ValueError(f"data.yaml is missing required key: '{key}'")

    print("\n✅ data.yaml loaded:")
    print(f"   Classes : {cfg['nc']}")
    print(f"   Names   : {cfg['names']}")

    for split in ("train", "val", "test"):
        if split not in cfg:
            continue
        folder = Path(str(cfg[split]).replace("/", "\\"))
        ok = "✅" if folder.exists() else "❌  NOT FOUND"
        print(f"   {split:<5}  : {folder}  {ok}")
        if not folder.exists():
            raise FileNotFoundError(
                f"\nFolder missing: {folder}\n"
                f"Fix the '{split}' path in  {yaml_path}"
            )
    return cfg


def train():
    print("\n" + "="*56)
    print("  YOLOv8 – Helmet & Jacket Detection  |  Training")
    print("="*56)

    # 1. Verify dataset ───────────────────────────────────
    verify_data_yaml(DATA_YAML)

    # 2. Device info ──────────────────────────────────────
    if DEVICE != "cpu":
        name = torch.cuda.get_device_name(int(DEVICE))
        vram = torch.cuda.get_device_properties(int(DEVICE)).total_memory / 1e9
        print(f"\n🖥️  GPU : {name}  ({vram:.1f} GB VRAM)")
    else:
        print("\n⚠️  Running on CPU – training will be slow.")
        print("   Tip: Reduce EPOCHS to 20-30 for a quick test run on CPU.")

    # 3. Load base model ──────────────────────────────────
    print(f"\n📦 Loading base model : {MODEL_NAME}")
    model = YOLO(MODEL_NAME)

    # 4. Train ────────────────────────────────────────────
    print(f"\n🚀 Starting training for {EPOCHS} epochs …\n")

    results = model.train(
        data         = DATA_YAML,
        epochs       = EPOCHS,
        imgsz        = IMG_SIZE,
        batch        = BATCH_SIZE,
        workers      = WORKERS,
        device       = DEVICE,
        project      = PROJECT_DIR,
        name         = RUN_NAME,
        patience     = PATIENCE,
        save         = True,
        exist_ok     = True,
        pretrained   = True,
        optimizer    = "AdamW",
        lr0          = 0.001,
        lrf          = 0.01,
        momentum     = 0.937,
        weight_decay = 0.0005,
        warmup_epochs= 3,
        cos_lr       = True,
        augment      = True,
        mosaic       = 1.0,
        mixup        = 0.1,
        copy_paste   = 0.1,
        degrees      = 10.0,
        translate    = 0.1,
        scale        = 0.5,
        fliplr       = 0.5,
        flipud       = 0.0,
        verbose      = True,
        plots        = True,
    )

    # 5. Validate ─────────────────────────────────────────
    print("\n📊 Running validation …")
    metrics = model.val(data=DATA_YAML, device=DEVICE)

    print("\n✅ Validation Results:")
    print(f"   mAP50    : {metrics.box.map50:.4f}")
    print(f"   mAP50-95 : {metrics.box.map:.4f}")
    print(f"   Precision: {metrics.box.mp:.4f}")
    print(f"   Recall   : {metrics.box.mr:.4f}")

    best = Path(PROJECT_DIR) / RUN_NAME / "weights" / "best.pt"
    print(f"\n💾 Best weights → {best}")

    return results, metrics


def predict(image_path: str, conf: float = 0.25):
    """
    Run inference with the trained model.
    Call this after training finishes.
    """
    best = Path(PROJECT_DIR) / RUN_NAME / "weights" / "best.pt"
    if not best.exists():
        print("⚠️  best.pt not found – train the model first.")
        return

    model = YOLO(str(best))
    results = model.predict(
        source   = image_path,
        conf     = conf,
        save     = True,
        project  = PROJECT_DIR,
        name     = "inference",
        exist_ok = True,
    )

    for r in results:
        print(f"\nDetections in {image_path}:")
        for box in r.boxes:
            cls_name = model.names[int(box.cls[0])]
            confidence = float(box.conf[0])
            coords = [round(v, 1) for v in box.xyxy[0].tolist()]
            print(f"  {cls_name:<15}  conf={confidence:.2f}  bbox={coords}")

    return results


# ─────────────────────────────────────────────
if __name__ == "__main__":
    train_results, val_metrics = train()

    # Uncomment to run inference on an image after training:
    # predict(r"D:\Vm_helmet_jacket\data\test\images\your_image.jpg")

    print("\n🎉 Done!")
    print(f"   Results : {Path(PROJECT_DIR) / RUN_NAME}")
    print(f"   Weights : {Path(PROJECT_DIR) / RUN_NAME / 'weights' / 'best.pt'}")