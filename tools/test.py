import argparse
import mmcv
import os
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model

def parse_args():
    parser = argparse.ArgumentParser(description='Debug Test Script')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--eval', type=str, nargs='+', help='eval metrics')
    args = parser.parse_args()
    return args

def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    
    print("🔍 [DEBUG] 正在初始化数据集...")
    dataset = build_dataset(cfg.data.test)
    
    print(f"🔍 [DEBUG] 数据集加载完成，总帧数: {len(dataset)}")

    # ---------------------------------------------------------
    # 强制将 workers 设为 0，这能让报错直接显示在终端
    # ---------------------------------------------------------
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=0,  # 强制单进程调试
        dist=False,
        shuffle=False
    )
    print("🔍 [DEBUG] DataLoader 已就绪 (单进程模式)")

    print("🔍 [DEBUG] 正在构建模型并加载权重...")
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')

    model = MMDataParallel(model, device_ids=[0])
    
    print("🚀 [DEBUG] 开始推理循环...")
    # 如果这一步卡住，说明是模型推理或数据增强 Pipeline 的问题
    outputs = single_gpu_test(model, data_loader)

    print("\n✅ [DEBUG] 推理完成，开始评估...")
    if args.eval:
        dataset.evaluate(outputs, metric=args.eval)

if __name__ == '__main__':
    main()