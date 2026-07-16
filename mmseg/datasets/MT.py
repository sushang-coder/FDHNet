# Copyright (c) OpenMMLab. All rights reserved.
import torch
import os.path as osp
import numpy as np
from io import BytesIO
from PIL import Image
import mmengine.fileio as fileio
from mmengine.structures import PixelData
from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset


@DATASETS.register_module()
class MTDataset(BaseSegDataset):
    """Pascal VOC dataset.

    Args:
        split (str): Split txt file for Pascal VOC.
    """
    METAINFO = dict(
        classes=('background', 'blowhole', 'break', 'crack', 'fray', 'uneven'),
        palette=[[0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0],
                 [0, 0, 128], [128, 0, 128]],
    )

    def __init__(self,
                 ann_file,
                 edge_dir,
                 img_suffix='.jpg',
                 seg_map_suffix='.png',
                 edge_suffix='.png',
                 reduce_zero_label=False,
                 **kwargs) -> None:

        # 初始化边缘标签配置
        self.edge_dir = edge_dir
        self.edge_suffix = edge_suffix

        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            ann_file=ann_file,
            reduce_zero_label=reduce_zero_label,
            **kwargs)

        assert fileio.exists(self.data_prefix['img_path'],
                             self.backend_args) and osp.isfile(self.ann_file)
        assert fileio.exists(self.edge_dir, self.backend_args), f"AuxiliaryGT目录不存在: {self.edge_dir}"

    def prepare_data(self, idx):
        # 1. 执行所有数据增强，获取标准结果
        results = super().prepare_data(idx)
        data_info = self.get_data_info(idx)
        data_sample = results['data_samples']

        # 2. 加载辅助标签
        img_name = osp.splitext(osp.basename(data_info['img_path']))[0]
        aux_path = osp.join(self.edge_dir, img_name + self.edge_suffix)

        img_bytes = fileio.get(aux_path)
        aux_img = Image.open(BytesIO(img_bytes)).convert('L')

        # 获取主标签尺寸 (张量格式: [1, H, W])
        gt_tensor = data_sample.gt_sem_seg.data
        target_h, target_w = gt_tensor.shape[1:]  # 正确解包

        # 3. 强制缩放辅助标签到统一尺寸
        aux_img = aux_img.resize((target_w, target_h), Image.NEAREST)

        # 4. 绑定到SegDataSample
        aux_map = torch.from_numpy(np.array(aux_img) > 127).float()
        data_sample.gt_aux_map = PixelData(data=aux_map.unsqueeze(0))

        return results

