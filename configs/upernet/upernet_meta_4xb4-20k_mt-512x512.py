_base_ = [
    '../_base_/models/upernet_convmata.py',
    '../_base_/datasets/mt.py', '../_base_/default_runtime.py',
    '../_base_/schedules/schedule_200epoch.py'
]
crop_size = (512, 512)
data_preprocessor = dict(size=crop_size)
model = dict(
    data_preprocessor=data_preprocessor,
    decode_head=dict(num_classes=6),
    auxiliary_head=dict(num_classes=6))

optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW', lr=0.00006, betas=(0.9, 0.999), weight_decay=0.01),
)


