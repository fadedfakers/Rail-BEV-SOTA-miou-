import numpy as np
import torch
from torch.utils.data import Dataset
import pickle
import os
import cv2  # 用于栅格化绘制
from mmdet3d.datasets.builder import DATASETS
from mmdet3d.datasets.pipelines import Compose

@DATASETS.register_module()
class SOSDaRDataset(Dataset):
    def __init__(self, 
                 data_root, 
                 ann_file, 
                 pipeline, 
                 classes=None, 
                 modality=None,
                 box_type_3d='LiDAR',
                 filter_empty_gt=True,
                 test_mode=False,
                 **kwargs):
        
        super().__init__()
        self.data_root = data_root
        self.ann_file = ann_file
        self.test_mode = test_mode
        self.modality = modality
        self.box_type_3d = box_type_3d
        self.filter_empty_gt = filter_empty_gt
        
        if classes is None:
            self.CLASSES = ['car', 'pedestrian', 'obstacle']
        else:
            self.CLASSES = classes

        # 加载数据索引
        self.data_infos = self.load_annotations(ann_file)
        self.flag = np.zeros(len(self.data_infos), dtype=np.uint8)
        
        if pipeline is not None:
            self.pipeline = Compose(pipeline)

        # BEV 评估参数配置
        self.bev_range = [-50, -50, 50, 50]  # [x_min, y_min, x_max, y_max]
        self.bev_res = 0.2  # 分辨率：0.2米/像素
        self.line_width = 3  # 绘制线条时的像素宽度（容错范围）

    def load_annotations(self, ann_file):
        with open(ann_file, 'rb') as f:
            data = pickle.load(f)
        return data

    def get_ann_info(self, index):
        info = self.data_infos[index]
        # 兼容不同格式的标注提取
        annos = info.get('annos', {})
        return dict(
            gt_bboxes_3d=annos.get('gt_bboxes_3d', None),
            gt_labels_3d=annos.get('gt_labels_3d', None),
            gt_poly_3d=annos.get('gt_poly_3d', []) # 预期是 list of [N, 3] tensors
        )

    def _prepare_data(self, index):
        info = self.data_infos[index]
        # 路径加固：确保使用绝对路径
        full_lidar_path = os.path.join(self.data_root, info['lidar_path'])
        
        input_dict = dict(
            sample_idx=info['sample_idx'],
            pts_filename=full_lidar_path,
            lidar_path=full_lidar_path,
            img_prefix=None,
            sweeps=[],
            timestamp=0,
            # 基础 Meta 信息补充
            img_shape=(0, 0, 3),
            ori_shape=(0, 0, 3),
            pad_shape=(0, 0, 3),
            scale_factor=1.0,
            img_fields=[]
        )
        
        # 注入标注（如果是训练或评估模式）
        ann_info = self.get_ann_info(index)
        input_dict.update(ann_info)

        try:
            return self.pipeline(input_dict)
        except Exception:
            return None

    def __len__(self):
        return len(self.data_infos)

    def __getitem__(self, idx):
        while True:
            data = self._prepare_data(idx)
            if data is None:
                idx = self._rand_another(idx)
                continue
            return data

    def _rand_another(self, idx):
        return np.random.randint(0, len(self.data_infos))

    # ==========================================================
    # [核心评估逻辑] BEV 栅格化 mIoU
    # ==========================================================
    def evaluate(self, results, metric='mIoU', logger=None, **kwargs):
        """
        results: 模型推理输出的列表
        """
        print("\n" + "="*50)
        print("🚀 开始进行 BEV 栅格化轨道几何评估 (mIoU)...")
        
        ious = []
        # 计算 BEV 画布尺寸
        canvas_h = int((self.bev_range[3] - self.bev_range[1]) / self.bev_res)
        canvas_w = int((self.bev_range[2] - self.bev_range[0]) / self.bev_res)

        for i in range(len(results)):
            # 1. 提取真值
            gt_polys = self.get_ann_info(i).get('gt_poly_3d', [])
            
            # 2. 提取预测值 (根据模型输出格式调整，假设为 'pts_rail')
            # 某些模型输出在 'pts_rail' 字段，请根据你的 model head 检查
            pred_polys = results[i].get('pts_rail', [])

            if len(gt_polys) == 0:
                continue

            # 3. 绘制掩码
            gt_mask = self._rasterize(gt_polys, canvas_h, canvas_w)
            pred_mask = self._rasterize(pred_polys, canvas_h, canvas_w)

            # 4. 计算 IoU
            intersection = np.logical_and(gt_mask, pred_mask).sum()
            union = np.logical_or(gt_mask, pred_mask).sum()
            
            iou = intersection / (union + 1e-6)
            ious.append(iou)

            if i % 500 == 0:
                print(f"进度: [{i}/{len(results)}] | 当前平均 IoU: {np.mean(ious):.4f}")

        miou = np.mean(ious) if ious else 0
        print("\n" + "📊 评估报告:")
        print(f"--- Final Rail BEV mIoU: {miou:.4f} ---")
        print("="*50 + "\n")
        
        return {'mIoU': miou}

    def _rasterize(self, polys, h, w):
        """将 3D 点投影到 BEV 像素坐标并绘制线"""
        mask = np.zeros((h, w), dtype=np.uint8)
        for poly in polys:
            if isinstance(poly, torch.Tensor):
                poly = poly.cpu().numpy()
            
            # 只取 X, Y 坐标
            pts = poly[:, :2]
            
            # 映射到像素坐标: (world_coord - min_coord) / res
            # 注意：OpenCV (x,y) 对应画布的 (col, row)
            pixel_pts = (pts - [self.bev_range[0], self.bev_range[1]]) / self.bev_res
            pixel_pts = pixel_pts.astype(np.int32)
            
            # 绘制折线
            for j in range(len(pixel_pts) - 1):
                cv2.line(mask, 
                         tuple(pixel_pts[j]), 
                         tuple(pixel_pts[j+1]), 
                         color=1, 
                         thickness=self.line_width)
        return mask