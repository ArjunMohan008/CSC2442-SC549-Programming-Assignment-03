"""
YOLO Training Script for Player Detection
Player Tracking in Sports Videos

This script trains YOLOv8 on the cricket player detection dataset.
Supports both GPU (CUDA) and CPU training.

Usage:
    python train_yolo.py --epochs 50 --batch 8
    python train_yolo.py --epochs 30 --batch 4 --device cpu
"""

import argparse
import torch
from pathlib import Path
from ultralytics import YOLO


def train_model(data_yaml, epochs=50, batch=8, imgsz=640, device=None, name='cricket_player_detection'):
    """
    Train YOLOv8 model on player detection dataset.
    
    Args:
        data_yaml: Path to data.yaml configuration
        epochs: Number of training epochs
        batch: Batch size (reduce if OOM error)
        imgsz: Image size for training
        device: 'cuda', 'cpu', or None (auto-detect)
        name: Experiment name
    
    Returns:
        Training results
    """
    # Auto-detect device
    if device is None:
        device = '0' if torch.cuda.is_available() else 'cpu'
    
    print("=" * 60)
    print("SC549: YOLOv8 Player Detection Training")
    print("=" * 60)
    print(f"\n📊 Configuration:")
    print(f"   Dataset: {data_yaml}")
    print(f"   Epochs: {epochs}")
    print(f"   Batch size: {batch}")
    print(f"   Image size: {imgsz}")
    print(f"   Device: {device}")
    
    if device != 'cpu':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("   ⚠️  Training on CPU - this will be slow!")
    
    # Load pre-trained model
    model = YOLO('yolov8s.pt')
    print(f"\n✅ Loaded YOLOv8s (11.2M parameters)")
    
    # Train
    print("\n🚀 Starting training...\n")
    
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        name=name,
        patience=10,
        device=device,
        workers=0,  # Set to 0 to avoid numpy multiprocessing issues
        
        # Data augmentation
        augment=True,
        mosaic=1.0,
        mixup=0.1,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10,
        translate=0.1,
        scale=0.5,
        flipud=0.0,
        fliplr=0.5,
        
        verbose=True
    )
    
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)
    
    # Find best model
    best_model = Path(f'runs/detect/{name}/weights/best.pt')
    if best_model.exists():
        print(f"\n📁 Best model saved to: {best_model}")
        
        # Validate and print metrics
        model = YOLO(str(best_model))
        metrics = model.val(data=str(data_yaml))
        
        print(f"\n📊 Validation Metrics:")
        print(f"   mAP@0.5:      {metrics.box.map50:.4f}")
        print(f"   mAP@0.5:0.95: {metrics.box.map:.4f}")
        print(f"   Precision:    {metrics.box.mp:.4f}")
        print(f"   Recall:       {metrics.box.mr:.4f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8 for player detection')
    parser.add_argument('--data', type=str, default='../dataset/data.yaml',
                        help='Path to data.yaml')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs (default: 50)')
    parser.add_argument('--batch', type=int, default=8,
                        help='Batch size (default: 8, reduce if OOM)')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Image size (default: 640)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device: cuda, cpu, or auto-detect')
    parser.add_argument('--name', type=str, default='cricket_player_detection',
                        help='Experiment name')
    
    args = parser.parse_args()
    
    # Resolve data path
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = Path(__file__).parent / args.data
    
    if not data_path.exists():
        print(f"❌ Dataset config not found: {data_path}")
        print("   Please run organize_dataset.py first!")
        return
    
    train_model(
        data_yaml=data_path,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        name=args.name
    )


if __name__ == '__main__':
    main()
