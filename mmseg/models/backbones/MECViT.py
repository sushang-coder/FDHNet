# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Tuple, Union

import torch
import torch.nn as nn
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
from mmengine.model import BaseModule
from timm.layers import DropPath
from torch import Tensor
import torch.nn.functional as F
from torch.onnx.symbolic_caffe2 import nchw2nhwc

from mmseg.utils import ConfigType, OptMultiConfig, OptConfigType

from mmseg.registry import MODELS
from ..utils import make_divisible, make_round, build_norm_layer
from .base_backbone import BaseBackbone


@MODELS.register_module()
class MECViT(BaseBackbone):

    arch_settings = {
        'P5': [[32, 64, False], [64, 128, False],
               [128, 256, True], [256, None, True]],
    }

    def __init__(self,
                 arch: str = 'P5',
                 last_stage_out_channels: int = 512,
                 plugins: Union[dict, List[dict]] = None,
                 deepen_factor: float = 1.0,
                 widen_factor: float = 1.0,
                 input_channels: int = 3,
                 depths=[2, 2, 6, 2],
                 res_scale_init_values=[None, None, 1.0, 1.0],
                 out_indices: Tuple[int] = (1, 2, 3, 4),
                 frozen_stages: int = -1,
                 norm_cfg=dict(type='LN2d', eps=1e-6),
                 act_cfg=dict(type='GELU'),
                 # norm_cfg: ConfigType = dict(
                 #     type='BN', momentum=0.03, eps=0.001),
                 # act_cfg: ConfigType = dict(type='SiLU', inplace=True),
                 norm_eval: bool = False,
                 init_cfg: OptMultiConfig = None):
        self.arch_settings[arch][-1][1] = last_stage_out_channels
        self.depth = depths
        self.res_scale_init_values = res_scale_init_values
        self.cur = 0

        super().__init__(
            self.arch_settings[arch],
            deepen_factor,
            widen_factor,
            input_channels=input_channels,
            out_indices=out_indices,
            plugins=plugins,
            frozen_stages=frozen_stages,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            norm_eval=norm_eval,
            init_cfg=init_cfg)

    def build_stem_layer(self) -> nn.Module:
        """Build a stem layer."""
        # return ConvModule(
        #     self.input_channels,
        #     make_divisible(self.arch_setting[0][0], self.widen_factor),
        #     kernel_size=3,
        #     stride=2,
        #     padding=1,
        #     norm_cfg=self.norm_cfg,
        #     act_cfg=self.act_cfg)
        return nn.Sequential(
            nn.Conv2d(
                self.input_channels,
                make_divisible(self.arch_setting[0][0], self.widen_factor),
                kernel_size=3,
                stride=2,
                padding=1),
            build_norm_layer(self.norm_cfg, make_divisible(self.arch_setting[0][0], self.widen_factor)),
            # StarReLU(),
        )

    def build_stage_layer(self, stage_idx: int, setting: list) -> list:
        """Build a stage layer.

        Args:
            stage_idx (int): The index of a stage layer.
            setting (list): The architecture setting of a stage layer.
        """
        in_channels, out_channels, att = setting

        in_channels = make_divisible(in_channels, self.widen_factor)
        out_channels = make_divisible(out_channels, self.widen_factor)
        stage = []
        # downsample_layer = ConvModule(
        #     in_channels,
        #     out_channels,
        #     kernel_size=3,
        #     stride=2,
        #     padding=1,
        #     norm_cfg=self.norm_cfg,
        #     act_cfg=self.act_cfg)
        # conv_layer = nn.Sequential(
        #     nn.Conv2d(
        #         in_channels,
        #         out_channels,
        #         kernel_size=3,
        #         stride=2),
        #     build_norm_layer(self.norm_cfg, out_channels),
        # )
        downsample_layer = nn.Sequential(
            build_norm_layer(self.norm_cfg, in_channels),
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1),
            # build_norm_layer(self.norm_cfg, out_channels),
            # StarReLU(),
        )
        stage.append(downsample_layer)
        nchw=NCHWtoNHWC()
        stage.append(nchw)
        dp_rates = [x.item() for x in torch.linspace(0, 0., sum(self.depth))]
        csp_layer = nn.Sequential(
                *[MetaFormerBlock(
            out_channels,
            att,
            drop_path=dp_rates[self.cur + j],
            res_scale_init_values=self.res_scale_init_values[stage_idx-1]
        )for j in range(self.depth[stage_idx-1])]
        )
        self.cur += self.depth[stage_idx-1]
        # csp_layer = MECAttention(out_channels)
        stage.append(csp_layer)
        nhwc=NHWCtoNCHW()
        stage.append(nhwc)
        # self.cur+=self.depth[stage_idx-1]
        return stage

    def init_weights(self):
        """Initialize the parameters."""
        if self.init_cfg is None:
            for m in self.modules():
                if isinstance(m, torch.nn.Conv2d):
                    # In order to be consistent with the source code,
                    # reset the Conv2d initialization parameters
                    m.reset_parameters()
        else:
            super().init_weights()


class MECViTStage(BaseModule):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            use_att: bool = False,
            expand_ratio: float = 0.5,
            num_blocks: int = 1,
            conv_cfg: OptConfigType = None,
            norm_cfg: ConfigType = dict(type='BN', momentum=0.03, eps=0.001),
            act_cfg: ConfigType = dict(type='SiLU', inplace=True),
            init_cfg: OptMultiConfig = None) -> None:
        super().__init__(init_cfg=init_cfg)

        self.mid_channels = int(out_channels * expand_ratio)
        self.main_conv = ConvModule(
            in_channels,
            2 * self.mid_channels,
            1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        self.final_conv = ConvModule(
            (2 + num_blocks) * self.mid_channels,
            out_channels,
            1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)

        self.blocks = nn.ModuleList(
            MECViTBlock(
                self.mid_channels, use_att=use_att) for _ in range(num_blocks))


    def forward(self, x: Tensor) -> Tensor:
        """Forward process."""
        x_main = self.main_conv(x)
        x_main = list(x_main.split((self.mid_channels, self.mid_channels), 1))
        x_main.extend(blocks(x_main[-1]) for blocks in self.blocks)
        return self.final_conv(torch.cat(x_main, 1))


class MECViTBlock(nn.Module):

    def __init__(self, dim, use_att=False):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        self.mlp = Mlp(dim)
        self.mixer = MECAttention(dim) if use_att else SepConv(dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        x = x + self.mixer(self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
        x = x + self.mlp(self.norm(x.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        return x


class SepConv2(nn.Module):
    def __init__(self, dim, expansion_ratio=4, bias=False, **kwargs):
        super().__init__()
        med_channels = int(expansion_ratio * dim)
        self.dwconv1 = nn.Conv2d(dim, dim, 3, 1, 1, bias=bias, groups=dim)
        # self.norm = nn.BatchNorm2d(dim)
        self.pwconv1 = nn.Conv2d(dim, med_channels, 1, 1, bias=bias)
        self.dwconv2 = nn.Conv2d(
            med_channels, med_channels, 3, 1, 1, groups=med_channels, bias=bias)  # depthwise conv
        self.act = StarReLU()
        self.pwconv2 = nn.Conv2d(med_channels, dim, 1, 1, bias=bias)

    def forward(self, x):
        x = self.dwconv1(x.permute(0, 3, 1, 2))
        # x = self.norm(x)
        x = self.pwconv1(x)
        x = self.dwconv2(x)
        x = self.act(x)
        x = self.pwconv2(x)
        return x.permute(0, 2, 3, 1)

class SepConv(nn.Module):
    r"""
    Inverted separable convolution from MobileNetV2: https://arxiv.org/abs/1801.04381.
    """

    def __init__(self, dim, expansion_ratio=2,
                act2_layer=nn.Identity,
                 bias=False, kernel_size=7, padding=3,
                 **kwargs, ):
        super().__init__()
        med_channels = int(expansion_ratio * dim)
        self.pwconv1 = nn.Linear(dim, med_channels, bias=bias)
        self.act1 = StarReLU()
        self.dwconv = nn.Conv2d(
            med_channels, med_channels, kernel_size=kernel_size,
            padding=padding, groups=med_channels, bias=bias)  # depthwise conv
        self.act2 = act2_layer()
        self.pwconv2 = nn.Linear(med_channels, dim, bias=bias)

    def forward(self, x):
        x = self.pwconv1(x)
        x = self.act1(x)
        x = x.permute(0, 3, 1, 2)
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.act2(x)
        x = self.pwconv2(x)
        return x

class MECAttention(nn.Module):
    def __init__(self, dim, num_heads=8, attn_ratio=0.5, drop=0.):
        super().__init__()
        self.dim = dim
        self.pdim = dim//2
        self.qdim = self.dim - self.pdim

        self.num_heads = num_heads
        self.head_dim = self.pdim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim ** -0.5
        nh_kd = self.key_dim * num_heads
        h = self.pdim + nh_kd * 2
        self.qkv = Conv(self.pdim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(self.pdim, self.pdim, 3, 1, g=self.pdim, act=False)
        self.attn_drop = nn.Dropout(drop)

        # Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.CA_fc = nn.Sequential(
            nn.Conv2d(self.qdim, self.qdim // 16, 1, 1, bias=False),
            # nn.ReLU(inplace=True),
            StarReLU(),
            nn.Conv2d(self.qdim // 16, self.qdim, 1, 1, bias=False),
            nn.Sigmoid(),
        )

        # Pixel Attention
        self.PA_conv = nn.Conv2d(self.qdim, self.qdim, kernel_size=1, bias=False)
        self.PA_bn = nn.BatchNorm2d(self.qdim)
        self.sigmoid = nn.Sigmoid()

        # Spatial Attention
        self.rate = [1, 6, 12, 18]
        self.SA_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.qdim, self.qdim, 3, stride=1, padding=rate, dilation=rate),
                # nn.ReLU(inplace=True),
                StarReLU(),
                nn.BatchNorm2d(self.qdim)
            ) for rate in self.rate
        ])
        self.SA_out_conv = nn.Conv2d(len(self.rate) * self.qdim, self.qdim, 1)

    def PA(self, x):
        attn = self.PA_conv(x)
        attn = self.PA_bn(attn)
        attn = self.sigmoid(attn)
        return x * attn

    def CA(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x)
        y = self.CA_fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

    def SA(self, x):
        sa_outs = [block(x) for block in self.SA_blocks]
        sa_out = torch.cat(sa_outs, dim=1)
        sa_out = self.SA_out_conv(sa_out)
        return sa_out

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        B, C, H, W = x.shape
        N = H * W
        x1, x2 = torch.split(x, [self.pdim, self.qdim], dim=1)
        qkv = self.qkv(x1)
        q, k, v = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )
        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x1 = (v @ attn.transpose(-2, -1)).view(B, self.pdim, H, W) + self.pe(v.reshape(B, self.pdim, H, W))
        # x1 = (v @ attn.transpose(-2, -1)).view(B, self.pdim, H, W)

        pa = self.PA(x2)
        ca = self.CA(x2)
        pa_ca = torch.softmax(pa @ ca.transpose(-2, -1), dim=-1)
        sa = self.SA(x2)
        x2 = pa_ca @ sa

        x = self.proj(torch.cat([x1, x2], dim=1))
        return x.permute(0, 2, 3, 1)

class MECAttention2(nn.Module):
    def __init__(self, dim, num_heads=8, attn_ratio=0.5, drop=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim ** -0.5
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)
        self.attn_drop = nn.Dropout(drop)

        self.proj2 = Conv(dim, dim, 1, act=False)
        self.norm = nn.BatchNorm2d(dim)

        # Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.CA_fc = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, 1, bias=False),
            # nn.ReLU(inplace=True),
            StarReLU(),
            nn.Conv2d(dim // 16, dim, 1, 1, bias=False),
            nn.Sigmoid(),
        )

        # Pixel Attention
        self.PA_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.PA_bn = nn.BatchNorm2d(dim)
        self.sigmoid = nn.Sigmoid()

        # Spatial Attention
        self.rate = [1, 6, 12, 18]
        self.SA_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, dim, 3, stride=1, padding=rate, dilation=rate),
                # nn.ReLU(inplace=True),
                StarReLU(),
                nn.BatchNorm2d(dim)
            ) for rate in self.rate
        ])
        self.SA_out_conv = nn.Conv2d(len(self.rate) * dim, dim, 1)

    def PA(self, x):
        attn = self.PA_conv(x)
        attn = self.PA_bn(attn)
        attn = self.sigmoid(attn)
        return x * attn

    def CA(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x)
        y = self.CA_fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

    def SA(self, x):
        sa_outs = [block(x) for block in self.SA_blocks]
        sa_out = torch.cat(sa_outs, dim=1)
        sa_out = self.SA_out_conv(sa_out)
        return sa_out

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        B, C, H, W = x.shape
        N = H * W
        # x1, x2 = torch.split(x, [self.pdim, self.qdim], dim=1)
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )
        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x1 = (v @ attn.transpose(-2, -1)).view(B, self.dim, H, W) + self.pe(v.reshape(B, self.dim, H, W))
        # x1 = (v @ attn.transpose(-2, -1)).view(B, self.pdim, H, W)
        x1 = self.proj(x1)

        pa = self.PA(x1)
        ca = self.CA(x1)
        pa_ca = torch.softmax(pa @ ca.transpose(-2, -1), dim=-1)
        sa = self.SA(x1)
        x2 = pa_ca @ sa
        x2 = self.norm(self.proj2(x2)) + x1

        return x2.permute(0, 2, 3, 1)

class Attention(nn.Module):
    """
    Vanilla self-attention from Transformer: https://arxiv.org/abs/1706.03762.
    Modified from timm.
    """

    def __init__(self, dim, head_dim=32, num_heads=8, qkv_bias=False,
                 attn_drop=0., proj_drop=0., proj_bias=False, **kwargs):
        super().__init__()

        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        self.num_heads = num_heads if num_heads else dim // head_dim
        if self.num_heads == 0:
            self.num_heads = 1

        self.attention_dim = self.num_heads * self.head_dim

        self.qkv = nn.Linear(dim, self.attention_dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(self.attention_dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, H, W, C = x.shape
        N = H * W
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, H, W, self.attention_dim)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class Mlp(nn.Module):
    """ MLP as used in MetaFormer models, eg Transformer, MLP-Mixer, PoolFormer, MetaFormer baslines and related networks.
    Mostly copied from timm.
    """

    def __init__(self, dim, mlp_ratio=4, out_features=None, drop=0., bias=False, **kwargs):
        super().__init__()
        in_features = dim
        out_features = out_features or in_features
        hidden_features = int(mlp_ratio * in_features)

        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = StarReLU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class StarReLU(nn.Module):
    """
    StarReLU: s * relu(x) ** 2 + b
    """

    def __init__(self, scale_value=1.0, bias_value=0.0,
                 scale_learnable=True, bias_learnable=True,
                 mode=None, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.relu = nn.ReLU(inplace=inplace)
        self.scale = nn.Parameter(scale_value * torch.ones(1),
                                  requires_grad=scale_learnable)
        self.bias = nn.Parameter(bias_value * torch.ones(1),
                                 requires_grad=bias_learnable)

    def forward(self, x):
        return self.scale * self.relu(x) ** 2 + self.bias


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))

class MetaFormerBlock(nn.Module):
    """
    Implementation of one MetaFormer block.
    """

    def __init__(self, dim, att,
                 mlp=Mlp,
                 drop=0., drop_path=0.,
                 layer_scale_init_value=None, res_scale_init_values=None
                 ):
        super().__init__()

        self.norm1 = LayerNormWithoutBias(dim)
        self.token_mixer = MECAttention(dim=dim, drop=drop) if att else SepConv(dim=dim, drop=drop)
        # self.token_mixer = Attention(dim=dim) if att else SepConv(dim=dim, drop=drop)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.layer_scale1 = Scale(dim=dim, init_value=layer_scale_init_value) \
            if layer_scale_init_value else nn.Identity()
        self.res_scale1 = Scale(dim=dim, init_value=res_scale_init_values) \
            if res_scale_init_values else nn.Identity()

        self.norm2 = LayerNormWithoutBias(dim)
        self.mlp = mlp(dim=dim, drop=drop)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.layer_scale2 = Scale(dim=dim, init_value=layer_scale_init_value) \
            if layer_scale_init_value else nn.Identity()
        self.res_scale2 = Scale(dim=dim, init_value=res_scale_init_values) \
            if res_scale_init_values else nn.Identity()

    def forward(self, x):
        x = self.res_scale1(x) + \
            self.layer_scale1(
                self.drop_path1(
                    self.token_mixer(self.norm1(x))
                )
            )
        x = self.res_scale2(x) + \
            self.layer_scale2(
                self.drop_path2(
                    self.mlp(self.norm2(x))
                )
            )
        return x

class Scale(nn.Module):
    """
    Scale vector by element multiplications.
    """

    def __init__(self, dim, init_value=1.0, trainable=True):
        super().__init__()
        self.scale = nn.Parameter(init_value * torch.ones(dim), requires_grad=trainable)

    def forward(self, x):
        return x * self.scale

class LayerNormWithoutBias(nn.Module):
    """
    Equal to partial(LayerNormGeneral, bias=False) but faster,
    because it directly utilizes otpimized F.layer_norm
    """

    def __init__(self, normalized_shape, eps=1e-6, **kwargs):
        super().__init__()
        self.eps = eps
        self.bias = None
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        return F.layer_norm(x, self.normalized_shape, weight=self.weight, bias=self.bias, eps=self.eps)

class NCHWtoNHWC(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.permute(0, 2, 3, 1)

class NHWCtoNCHW(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.permute(0, 3, 1, 2)