_base_ = [
    '../_base_/models/lraspp_m-v3-d8.py', '../_base_/datasets/mt.py',
    '../_base_/default_runtime.py', '../_base_/schedules/schedule_200epoch.py'
]
norm_cfg = dict(type='SyncBN', eps=0.001, requires_grad=True)
crop_size = (512, 512)
data_preprocessor = dict(size=crop_size)
model = dict(
    data_preprocessor=data_preprocessor,
    pretrained='open-mmlab://contrib/mobilenet_v3_small',
    backbone=dict(
        type='MobileNetV3',
        arch='small',
        out_indices=(1, 3, 8, 12),
        norm_cfg=norm_cfg),
    # decode_head = dict(
    # type='LRASPPHead',
    # in_channels=(16, 16, 576),
    # in_index=(0, 1, 2),
    # channels=128,
    # input_transform='multiple_select',
    # dropout_ratio=0.1,
    # num_classes=6,
    # norm_cfg=norm_cfg,
    # act_cfg=dict(type='ReLU'),
    # align_corners=False,
    # loss_decode=dict(
    #     type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0))

    decode_head = dict(
        type='PSPHead',
        in_channels=[576],
        channels=512,
        pool_scales=(1, 2, 3, 6),
        dropout_ratio=0.1,
        num_classes=6,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    auxiliary_head = dict(
        type='FCNHead',
        in_channels=576,
        in_index=2,
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=6,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4)),
)

# model = dict(
#     data_preprocessor=data_preprocessor,
#     pretrained='open-mmlab://contrib/mobilenet_v3_large')

# Re-config the data sampler.
train_dataloader = dict(batch_size=16, num_workers=4)
val_dataloader = dict(batch_size=1, num_workers=4)
test_dataloader = val_dataloader

