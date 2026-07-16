# Copyright (c) OpenMMLab. All rights reserved.
import math

import numpy as np
import torch
import torch.nn as nn
from mmcv.cnn import ConvModule, build_norm_layer
import torch.nn.functional as F
from mmcv.cnn.bricks.transformer import FFN
from mmengine.model import BaseModule

from mmseg.registry import MODELS
from ..utils import resize
from .decode_head import BaseDecodeHead
from ..backbones.MECViT import MECAttention, StarReLU
from .psp_head import PPM
from sklearn.cluster import KMeans

from mmseg.models.decode_heads import FCNHead
from mmseg.models.losses import CrossEntropyLoss, DiceLoss


@MODELS.register_module()
class EdgeAuxiliaryHead(FCNHead):
    """边缘辅助头"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.loss_bce = nn.BCEWithLogitsLoss()
        self.loss_dice = nn.MSELoss()

    def forward(self, inputs):
        out = super().forward(inputs)
        # 上采样到标签尺寸 512x512
        out = F.interpolate(out, size=(512, 512), mode='bilinear', align_corners=False)
        return out

    def loss(self, inputs, batch_data_samples, train_cfg=None):
        # 1. 模型输出 [B, 1, 512, 512]
        seg_logits = self.forward(inputs)

        # 2. 读取辅助标签，转为 float 类型
        aux_targets = [ds.gt_aux_map.data.squeeze(0) for ds in batch_data_samples]
        aux_targets = torch.stack(aux_targets).float().to(seg_logits.device)
        # 形状匹配 [B, 1, 512, 512]
        aux_targets = aux_targets.unsqueeze(1)

        # 3. 原生损失计算
        losses = dict()
        losses['aux_loss_bce'] = self.loss_bce(seg_logits, aux_targets)
        losses['aux_loss_dice'] = self.loss_dice(torch.sigmoid(seg_logits), aux_targets)

        return losses

@MODELS.register_module()
class CDFAHead(BaseDecodeHead):
    def __init__(self, pool_scales=(1, 2, 3, 6), **kwargs):
        super().__init__(input_transform='multiple_select', **kwargs)
        # di Module
        # self.di_module = DecoupleLayer(512, 512)
        self.ch = self.in_channels[0]

        self.dconv1 = dilated_conv(self.in_channels[0], self.ch)
        self.dconv2 = dilated_conv(self.in_channels[1], self.ch)
        self.dconv3 = dilated_conv(self.in_channels[2], self.ch)
        self.dconv4 = dilated_conv(self.in_channels[3], self.ch)

        self.wavelet1 = HaarWaveletConv(self.ch)
        self.wavelet2 = HaarWaveletConv(self.ch)
        self.wavelet3 = HaarWaveletConv(self.ch)
        self.wavelet4 = HaarWaveletConv(self.ch)

        self.hyper1 = HyperACE(self.ch)
        self.hyper2 = HyperACE(self.ch)
        # self.fusion_k = CrossLevelGate(channels_list=[self.ch, self.ch, self.ch, self.ch])
        # self.fusion_v = CrossLevelGate(channels_list=[self.ch, self.ch, self.ch, self.ch])

        # self.wb = WBQGBlock(self.ch)
        self.cv = CBR(self.ch * 2, self.ch)

        # self.fu_4 = SimFusion_4in(self.ch*4, self.ch)
        # self.att = Attention(self.ch)
        self.inj1 = InjectionMultiSum_Auto_pool(self.ch, self.ch)
        self.inj2 = InjectionMultiSum_Auto_pool(self.ch, self.ch)
        self.inj3 = InjectionMultiSum_Auto_pool(self.ch, self.ch)
        self.inj4 = InjectionMultiSum_Auto_pool(self.ch, self.ch)

        # decode
        self.decode = decoder_block(self.ch*4, self.channels)

    def psp_forward(self, inputs):
        """Forward function of PSP module."""
        x = inputs[-1]
        psp_outs = [x]
        psp_outs.extend(self.psp_modules(x))
        psp_outs = torch.cat(psp_outs, dim=1)
        output = self.bottleneck(psp_outs)

        return output

    def _forward_feature(self, inputs):
        inputs = self._transform_inputs(inputs)

        # f = self.psp_forward(inputs)
        # f = self.di_module(inputs[-1])
        x1 = self.dconv1(inputs[0])
        x2 = self.dconv2(inputs[1])
        x3 = self.dconv3(inputs[2])
        x4 = self.dconv4(inputs[3])

        k1, v1 = self.wavelet1(x1)
        k2, v2 = self.wavelet2(x2)
        k3, v3 = self.wavelet3(x3)
        k4, v4 = self.wavelet4(x4)

        # k =self.fusion_k([k1, k2, k3, k4])
        # v = self.fusion_v([v1, v2, v3, v4])
        k = self.hyper1([k1, k2, k3, k4])
        v = self.hyper2([v1, v2, v3, v4])

        # q = self.fu_4([x4, x3, x2, x1]).permute(0, 2, 3, 1)
        # q = self.att(q, q, q).permute(0, 3, 1, 2)

        # al = self.wb(x1, k, v)
        al = self.cv(torch.cat([k, v], dim=1))
        f1 = self.inj1(x1, al)
        f2 = self.inj2(x2, al)
        f3 = self.inj3(x3, al)
        f4 = self.inj4(x4, al)


        out = self.decode(f1, f2, f3, f4)


        # f4_up = resize(x1, size=inputs[2].shape[2:], mode='nearest')
        # f3 = f4_up + x2
        # f3_up = resize(f3, size=inputs[1].shape[2:], mode='nearest')
        # f2 = f3_up + x3
        # f2_up = resize(f2, size=inputs[0].shape[2:], mode='nearest')
        # f1 = f2_up + x4


        return out

    def forward(self, inputs):
        """Forward function."""
        output = self._forward_feature(inputs)
        output = self.cls_seg(output)
        return output


class SimFusion_4in(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.avg_pool = nn.functional.adaptive_avg_pool2d
        self.cv = CBR(c1, c2,1, 0)

    def forward(self, x):
        x_l, x_m, x_s, x_n = x
        B, C, H, W = x_n.shape
        output_size = np.array([H, W])

        if torch.onnx.is_in_onnx_export():
            self.avg_pool = onnx_AdaptiveAvgPool2d

        x_l = self.avg_pool(x_l, output_size)
        x_m = self.avg_pool(x_m, output_size)
        x_s = self.avg_pool(x_s, output_size)
        # x_n = F.interpolate(x_n, size=(H, W), mode='bilinear', align_corners=False)

        out = torch.cat([x_l, x_m, x_s, x_n], 1)
        out = self.cv(out)
        return out

def onnx_AdaptiveAvgPool2d(x, output_size):
    stride_size = np.floor(np.array(x.shape[-2:]) / output_size).astype(np.int32)
    kernel_size = np.array(x.shape[-2:]) - (output_size - 1) * stride_size
    avg = nn.AvgPool2d(kernel_size=list(kernel_size), stride=list(stride_size))
    x = avg(x)
    return x


class InjectionMultiSum_Auto_pool(nn.Module):
    def __init__(
            self,
            inp: int,
            oup: int,
            norm_cfg=dict(type='BN', requires_grad=True),
            activations=None,
            global_inp=None,
    ) -> None:
        super().__init__()
        self.norm_cfg = norm_cfg

        if not global_inp:
            global_inp = inp

        self.local_embedding = ConvModule(inp, oup, kernel_size=1, norm_cfg=self.norm_cfg, act_cfg=None)
        self.global_embedding = ConvModule(global_inp, oup, kernel_size=1, norm_cfg=self.norm_cfg, act_cfg=None)
        self.global_act = ConvModule(global_inp, oup, kernel_size=1, norm_cfg=self.norm_cfg, act_cfg=None)
        self.act = h_sigmoid() #StarReLU()

    def forward(self, x_l, x_g):
        '''
        x_g: global features
        x_l: local features
        '''
        B, C, H, W = x_l.shape
        g_B, g_C, g_H, g_W = x_g.shape
        use_pool = H < g_H

        local_feat = self.local_embedding(x_l)

        global_act = self.global_act(x_g)
        global_feat = self.global_embedding(x_g)

        if use_pool:
            avg_pool = get_avg_pool()
            output_size = np.array([H, W])

            sig_act = avg_pool(global_act, output_size)
            global_feat = avg_pool(global_feat, output_size)

        else:
            sig_act = F.interpolate(self.act(global_act), size=(H, W), mode='bilinear', align_corners=False)
            global_feat = F.interpolate(global_feat, size=(H, W), mode='bilinear', align_corners=False)

        out = local_feat * sig_act + global_feat
        return out

def get_avg_pool():
    if torch.onnx.is_in_onnx_export():
        avg_pool = onnx_AdaptiveAvgPool2d
    else:
        avg_pool = nn.functional.adaptive_avg_pool2d
    return avg_pool

class decoder_block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.c1 = CBR(in_c, out_c, kernel_size=1, padding=0)
        # self.attention = MECAttention(out_c)

    def forward(self, x1, x2, x3, x4):
        x = x1.shape[2:]
        x2 = F.interpolate(input=x2, size=x, mode="bilinear")
        x3 = F.interpolate(input=x3, size=x, mode="bilinear")
        x4 = F.interpolate(input=x4, size=x, mode="bilinear")

        x = torch.cat([x1, x2, x3, x4], dim=1)
        x = self.c1(x)
        # x = self.attention(x.permute(0, 2, 3, 1))
        return x

class CBR(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3, padding=1, dilation=1, stride=1, act=True):
        super().__init__()
        self.act = act

        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size, padding=padding, dilation=dilation, bias=False, stride=stride),
            nn.BatchNorm2d(out_c)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        if self.act == True:
            x = self.relu(x)
        return x


class dilated_conv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)

        self.c1 = nn.Sequential(CBR(in_c, out_c, kernel_size=1, padding=0), channel_attention(out_c))
        self.c2 = nn.Sequential(CBR(in_c, out_c, kernel_size=(3, 3), padding=6, dilation=6), channel_attention(out_c))
        self.c3 = nn.Sequential(CBR(in_c, out_c, kernel_size=(3, 3), padding=12, dilation=12), channel_attention(out_c))
        self.c4 = nn.Sequential(CBR(in_c, out_c, kernel_size=(3, 3), padding=18, dilation=18), channel_attention(out_c))
        self.c5 = CBR(out_c * 4, out_c, kernel_size=3, padding=1, act=False)
        self.c6 = CBR(in_c, out_c, kernel_size=1, padding=0, act=False)
        self.sa = spatial_attention()

    def forward(self, x):
        x1 = self.c1(x)
        x2 = self.c2(x)
        x3 = self.c3(x)
        x4 = self.c4(x)
        xc = torch.cat([x1, x2, x3, x4], axis=1)
        xc = self.c5(xc)
        xs = self.c6(x)
        x = self.relu(xc + xs)
        x = self.sa(x)
        return x


class spatial_attention(nn.Module):
    def __init__(self, kernel_size=7):
        super(spatial_attention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x0 = x  # [B,C,H,W]
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return x0 * self.sigmoid(x)


class channel_attention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(channel_attention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x0 = x
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return x0 * self.sigmoid(out)


class HaarWaveletConv(nn.Module):
    def __init__(self, in_channels, grad=False):
        super(HaarWaveletConv, self).__init__()
        self.in_channels = in_channels

        self.haar_weights = torch.ones(4, 1, 2, 2)
        # h
        self.haar_weights[1, 0, 0, 1] = -1
        self.haar_weights[1, 0, 1, 1] = -1
        # v
        self.haar_weights[2, 0, 1, 0] = -1
        self.haar_weights[2, 0, 1, 1] = -1
        # d
        self.haar_weights[3, 0, 1, 0] = -1
        self.haar_weights[3, 0, 0, 1] = -1

        self.haar_weights = torch.cat([self.haar_weights] * self.in_channels, 0)
        self.haar_weights = nn.Parameter(self.haar_weights)
        self.haar_weights.requires_grad = grad
        # self.ad = AnisotropicDiffusion()
        # self.gs = AdaptiveGaussian()
        self.filter = spatial_attention()
        self.gate = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 4, in_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        B, _, H, W = x.size()
        x = F.pad(x, [0, 1, 0, 1], value=0)
        out = F.conv2d(x, self.haar_weights, bias=None, stride=1, groups=self.in_channels) / 4.0
        out = out.reshape([B, self.in_channels, 4, H, W])
        out = torch.transpose(out, 1, 2)
        out = out.reshape([B, self.in_channels * 4, H, W])

        # a (approximation): 低频信息，图像的平滑部分，代表了图像的整体结构。
        # h (horizontal): 水平方向的高频信息，捕捉水平方向上的边缘或变化。
        # v (vertical): 垂直方向的高频信息，捕捉垂直方向上的边缘或变化。
        # d (diagonal): 对角线方向的高频信息，捕捉对角线方向上的边缘或纹理。
        a, h, v, d = out.chunk(4, 1)
        # gate = self.gate(a)
        # a = self.ad(a)
        b = self.filter(h+v+d)

        # 低频，高频
        return a, b

class WBQGBlock(BaseModule):
    def __init__(self,
                 dims,
                 num_heads=8,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN'),
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)

        self.norm1 = build_norm_layer(norm_cfg, dims)[1]
        self.attn = Attention(dims, num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop_rate,
                              proj_drop=drop_path_rate)

        self.norm2 = build_norm_layer(norm_cfg, dims)[1]
        self.ffn = FFN(
            embed_dims=dims,
            feedforward_channels=dims * 4,
            num_fcs=2,
            ffn_drop=drop_rate,
            dropout_layer=dict(type='DropPath', drop_prob=drop_path_rate),
            act_cfg=act_cfg,
            add_identity=True,
            init_cfg=None)

        # self.wavelet = HaarWaveletConv(dims)
        # self.ad = AnisotropicDiffusion()
        # self.gs = AdaptiveGaussian()

    def forward(self, xq, xk, xv):
        xq = xq.permute(0, 2, 3, 1)
        # xk, xv = self.wavelet(xkv)
        # xk = self.ad(xk)
        # xv = self.gs(xv)
        xk = xk.permute(0, 2, 3, 1)
        xv = xv.permute(0, 2, 3, 1)

        identity = xq
        x = self.attn(xq, xk, xv)
        x = self.norm1(x)

        x = x + identity

        identity = x
        x = self.ffn(x, identity=identity)
        x = self.norm2(x)

        return x.permute(0, 3, 1, 2)


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, xq, xk, xv):
        B, H, W, C = xq.size()
        N = H * W
        q = self.q(xq).reshape(B, N, self.num_heads,
                               C // self.num_heads).permute(0, 2, 1, 3)
        k = self.k(xk).reshape(B, N, self.num_heads,
                               C // self.num_heads).permute(0, 2, 1, 3)
        v = self.v(xv).reshape(B, N, self.num_heads,
                               C // self.num_heads).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        # mask = torch.sigmoid(attn.mean(dim=1))  # [B, N, N]
        # mask = mask.view(B, H, W, H, W)
        # mask = mask.mean(dim=(3, 4))  # [B, W, H, W] → 调整后为 [B, H, W]
        # mask = mask.unsqueeze(1)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, H, W, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CrossLevelGate(nn.Module):
    def __init__(self, channels_list):
        super().__init__()
        self.channels = channels_list
        # 自适应权重生成
        self.weight_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels_list[0] * len(channels_list), channels_list[0] * len(channels_list), 1),
            nn.Softmax(dim=1)
        )
        # 特征对齐卷积（输入通道数可能不同）
        self.align_convs = nn.ModuleList([
           nn.Conv2d(c, channels_list[0], 1, 1) for c in channels_list
        ])

    def forward(self, features):
        """
        输入特征顺序：分辨率从高到低 [512x512, 256x256, 128x128, 64x64]
        目标：将所有特征上采样到最高分辨率（512x512）并融合
        """

        aligned_feats = []
        max_level_size = features[0].shape[2:]  # 最高分辨率（如512）

        for idx, (feat, conv) in enumerate(zip(features, self.align_convs)):
            aligned = F.interpolate(
                conv(feat),
                size=max_level_size,  # 直接指定目标尺寸
                mode='bilinear',
                align_corners=False
            )
            aligned_feats.append(aligned)

        concat_feats = torch.cat(aligned_feats, dim=1)
        weights = self.weight_net(concat_feats)  # [B, N, 1, 1]
        weights = weights.view(weights.size(0), len(self.channels), self.channels[0], 1, 1)

        # 加权融合
        fused = sum(w * feat for w, feat in zip(weights.unbind(1), aligned_feats))
        return fused

class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=4):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction),
            nn.ReLU(),
            nn.Linear(channel // reduction, channel),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 3, padding=1)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        max_val, _ = torch.max(x, dim=1, keepdim=True)
        y = torch.cat([avg, max_val], dim=1)
        y = self.conv(y).sigmoid()
        return x * y

class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class AdaHyperedgeGen(nn.Module):
    def __init__(self, node_dim, num_hyperedges, num_heads=4, dropout=0.1, context="both"):
        super().__init__()
        self.num_heads = num_heads
        self.num_hyperedges = num_hyperedges
        self.head_dim = node_dim // num_heads
        self.context = context

        self.prototype_base = nn.Parameter(torch.Tensor(self.num_hyperedges, node_dim))
        nn.init.xavier_uniform_(self.prototype_base)
        if context in ("mean", "max"):
            self.context_net = nn.Linear(node_dim, self.num_hyperedges * node_dim)
        elif context == "both":
            self.context_net = nn.Linear(2 * node_dim, self.num_hyperedges * node_dim)
        else:
            raise ValueError(
                f"Unsupported context '{context}'. "
                "Expected one of: 'mean', 'max', 'both'."
            )

        self.pre_head_proj = nn.Linear(node_dim, node_dim)

        self.dropout = nn.Dropout(dropout)
        self.scaling = math.sqrt(self.head_dim)

        # 对比度约束超参数
        self.beta = nn.Parameter(torch.tensor(0.1))  # 方差抑制系数（可学习）
        self.lambda_ = nn.Parameter(torch.tensor(0.05))  # 约束权重系数（可学习）
        self.A_prev = None  # 上一轮超边关联矩阵（初始化用K-means）

    # 缺陷感知局部对比度约束计算
    def cal_local_contrast(self, X):
        """
        缺陷感知局部对比度约束
        X: [B, N, D] 节点特征（N=H×W，D=节点维度）
        返回：C [B, N, M] 局部对比度约束矩阵
        """
        B, N, D = X.shape
        M = self.num_hyperedges

        assert M > 0, f"超边数M必须>0，当前值：{M}"
        assert N > M, f"节点数N({N})必须大于超边数M({M})"
        # 步骤1：计算每个节点的灰度均值μ_i和方差σ_i（特征均值近似灰度）
        mu_i = X.mean(dim=-1)  # [B, N] 节点灰度均值
        sigma_i = X.var(dim=-1)  # [B, N] 节点灰度方差

        # 步骤2：初始化上一轮关联矩阵A_prev（基于节点灰度均值的K-means聚类）
        if self.A_prev is None or self.A_prev.shape != (B, N, M):
            self.A_prev = torch.zeros(B, N, M, device=X.device, dtype=X.dtype)
            for b_idx in range(B):
                mu_batch = mu_i[b_idx].cpu().detach().numpy().reshape(-1, 1)
                try:
                    from sklearn.cluster import KMeans
                    kmeans = KMeans(n_clusters=M, random_state=0, n_init=5).fit(mu_batch)
                    labels = kmeans.labels_
                except Exception as e:
                    print(f"K-means聚类失败，降级为均匀分配：{e}")
                    labels = np.arange(N) % M

                labels = torch.from_numpy(labels).to(X.device)
                self.A_prev[b_idx] = F.one_hot(labels.long(), num_classes=M).float()

        # 步骤3：计算超边m的动态灰度均值
        mu_i_expand = mu_i.unsqueeze(-1)  # [B, N, 1]
        mu_m = torch.bmm(self.A_prev.transpose(1, 2), mu_i_expand).squeeze(-1)  # [B, M]
        mu_m_expand = mu_m.unsqueeze(1).expand(B, N, M)  # 扩展为[B, N, M]
        mu_i_expand = mu_i_expand.expand(B, N, M)  # 扩展为[B, N, M]

        # 步骤4：计算分子（L2范数平方）和分母
        diff = mu_i_expand - mu_m_expand  # [B, N, M]
        numerator = torch.sum(diff ** 2, dim=-1, keepdim=True)  # [B, N, 1]
        numerator = numerator.expand(B, N, M)  # 扩展为[B, N, M]
        denominator = 1 + self.beta * sigma_i.unsqueeze(-1)  # [B, N, 1]
        denominator = denominator.expand(B, N, M)

        # 最终维度校验
        assert numerator.shape == (B, N, M), f"分子维度错误：{numerator.shape} vs 期望{(B, N, M)}"
        assert denominator.shape == (B, N, M), f"分母维度错误：{denominator.shape} vs 期望{(B, N, M)}"
        C = numerator / denominator  # [B, N, M] 最终对比度约束
        return C

    def forward(self, X):
        B, N, D = X.shape
        # 输入维度校验
        assert X.ndim == 3, f"输入X必须是3维[B,N,D]，当前维度：{X.ndim}"
        assert D == self.prototype_base.shape[1], f"节点维度不匹配：{D} vs {self.prototype_base.shape[1]}"

        if self.context == "mean":
            context_cat = X.mean(dim=1)
        elif self.context == "max":
            context_cat, _ = X.max(dim=1)
        else:
            avg_context = X.mean(dim=1)
            max_context, _ = X.max(dim=1)
            context_cat = torch.cat([avg_context, max_context], dim=-1)
        prototype_offsets = self.context_net(context_cat).view(B, self.num_hyperedges, D)
        prototypes = self.prototype_base.unsqueeze(0) + prototype_offsets

        X_proj = self.pre_head_proj(X)
        X_heads = X_proj.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        proto_heads = prototypes.view(B, self.num_hyperedges, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        X_heads_flat = X_heads.reshape(B * self.num_heads, N, self.head_dim)
        proto_heads_flat = proto_heads.reshape(B * self.num_heads, self.num_hyperedges, self.head_dim).transpose(1, 2)

        logits = torch.bmm(X_heads_flat, proto_heads_flat) / self.scaling
        logits = logits.view(B, self.num_heads, N, self.num_hyperedges).mean(dim=1)

        # # 融合缺陷感知局部对比度约束
        # C = self.cal_local_contrast(X)  # 计算对比度约束
        # logits = logits + self.lambda_ * C
        #
        # # 生成最终关联矩阵
        # logits = self.dropout(logits)
        # self.A_prev = F.softmax(logits, dim=1).detach()  # 更新上一轮关联矩阵
        # return F.softmax(logits, dim=1)

        logits = self.dropout(logits)

        return F.softmax(logits, dim=1)


class AdaHGConv(nn.Module):
    def __init__(self, embed_dim, num_hyperedges=8, num_heads=4, dropout=0.1, context="both"):
        super().__init__()
        self.edge_generator = AdaHyperedgeGen(embed_dim, num_hyperedges, num_heads, dropout, context)
        self.edge_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU()
        )
        self.node_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU()
        )

    def forward(self, X):
        A = self.edge_generator(X)

        He = torch.bmm(A.transpose(1, 2), X)
        He = self.edge_proj(He)

        X_new = torch.bmm(A, He)
        X_new = self.node_proj(X_new)

        # return X_new
        return X_new + X



class AdaHGComputation(nn.Module):
    def __init__(self, embed_dim, num_hyperedges=16, num_heads=8, dropout=0.1, context="both"):
        super().__init__()
        self.embed_dim = embed_dim
        self.hgnn = AdaHGConv(
            embed_dim=embed_dim,
            num_hyperedges=num_hyperedges,
            num_heads=num_heads,
            dropout=dropout,
            context=context
        )

    def forward(self, x):
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        tokens = self.hgnn(tokens)
        x_out = tokens.transpose(1, 2).view(B, C, H, W)
        return x_out


class C3AH(nn.Module):
    def __init__(self, c1, c2, e=1.0, num_hyperedges=8, context="both"):
        super().__init__()
        c_ = int(c2 * e)
        assert c_ % 16 == 0, "Dimension of AdaHGComputation should be a multiple of 16."
        num_heads = c_ // 16
        # self.cv1 = CBR(c1, c_, kernel_size=1, padding=0)
        # self.cv2 = CBR(c1, c_, kernel_size=1, padding=0)
        self.m = AdaHGComputation(embed_dim=c_,
                                  num_hyperedges=num_hyperedges,
                                  num_heads=num_heads,
                                  dropout=0.1,
                                  context=context)
        # self.cv3 = CBR(2 * c_, c2, kernel_size=1, padding=0)
        # self.ffn = Mlp(c_, c_ * 4)

    def forward(self, x):
        # return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))
        # from Startup import draw_heatmap
        # draw_heatmap(x[0])
        return self.m(x)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class FuseModule(nn.Module):
    def __init__(self, c_in):
        super(FuseModule, self).__init__()
        self.conv_out = CBR(4 * c_in, c_in, kernel_size=1, padding=0)

    def forward(self, x):
        level_size = x[1].shape[2:]  # 256x256
        aligned_feats = []
        for idx, feat in enumerate(x):
            aligned = F.interpolate(
                feat,
                size=level_size,  # 直接指定目标尺寸
                mode='bilinear',
                align_corners=False
            )
            aligned_feats.append(aligned)
        x_cat = torch.cat(aligned_feats, dim=1)
        out = self.conv_out(x_cat)
        return out


class HyperACE(nn.Module):
    def __init__(self, c1, num_hyperedges=8, e1=1, e2=1, context="both"):
        super().__init__()
        self.c = int(c1 * e1)
        self.cv1 = CBR(c1, 3 * self.c, kernel_size=1, padding=0)
        self.cv2 = CBR(4 * self.c, c1, kernel_size=1, padding=0)
        self.fuse = FuseModule(c1)
        self.branch1 = C3AH(self.c, self.c, e2, num_hyperedges, context)
        # self.branch2 = C3AH(self.c, self.c, e2, num_hyperedges, context)
        # 缺陷感知约束新增：缺陷掩码提取层（从WFID高频特征生成)
        self.defect_mask_extractor = nn.Sequential(
            CBR(c1, 1, kernel_size=1, padding=0),  # 压缩为单通道掩码
            nn.Sigmoid()  # 归一化到0-1，代表缺陷概率
        )

    def forward(self, X):
        x = self.fuse(X)
        # y = list(self.cv1(x).chunk(3, 1))
        # out1 = self.branch1(y[1])
        # out2 = self.branch2(y[1])
        # y[1] = out1
        # y.append(out2)
        # return self.cv2(torch.cat(y, 1))
        y1 = self.branch1(x)
        # y2 = y1 + self.branch2(y1)
        return y1


class FullPAD_Tunnel(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Parameter(torch.tensor(0.0))
    def forward(self, x):
        out = x[0] + self.gate * x[1]
        return out