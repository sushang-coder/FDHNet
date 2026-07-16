_base_ = [
    '../_base_/models/upernet_convmata.py', '../_base_/datasets/mt.py',
    '../_base_/default_runtime.py', '../_base_/schedules/schedule_200epoch.py'
]
crop_size = (512, 512)
data_preprocessor = dict(size=crop_size)
model = dict(
    data_preprocessor=data_preprocessor,
    backbone=dict(
        type='ConvNeXt',
        arch='tiny',
        out_indices=[0, 1, 2, 3],
        drop_path_rate=0.4,
        gap_before_final_norm=False,
        # use_grn=False,
        # init_cfg=dict(
        #     type='Pretrained', checkpoint=checkpoint_file,
        #     prefix='backbone.')
        ),
    decode_head=dict(
        in_channels=[64, 128, 256, 512],
        num_classes=6,
    ),
    auxiliary_head=dict(in_channels=256, num_classes=6),
    test_cfg=dict(mode='slide', crop_size=crop_size, stride=(341, 341)),
)

optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW', lr=0.0001, betas=(0.9, 0.999), weight_decay=0.01),
)

# param_scheduler = [
#     dict(
#         type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500),
#     dict(
#         type='PolyLR',
#         power=1.0,
#         begin=1500,
#         end=160000,
#         eta_min=0.0,
#         by_epoch=False,
#     )
# ]

# By default, models are trained on 8 GPUs with 2 images per GPU
train_dataloader = dict(batch_size=4)
val_dataloader = dict(batch_size=1)
test_dataloader = val_dataloader
