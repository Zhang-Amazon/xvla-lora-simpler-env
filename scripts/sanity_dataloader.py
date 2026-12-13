"""阶段4收尾验证：用官方 X-VLA dataloader 加载我们生成的 meta json，检查样本格式。"""
import sys
sys.path.insert(0, '/home/zx/vla_project/X-VLA-main')
import numpy as np
import torch

from datasets import create_dataloader

dl = create_dataloader(
    batch_size=4,
    metas_path='/home/zx/vla_project/X-VLA-main/BridgeData/bridge_train_meta.json',
    num_actions=30,
    training=True,
    action_mode='ee6d',
)

it = iter(dl)
batch = next(it)
print('keys:', list(batch.keys()))
for k, v in batch.items():
    if torch.is_tensor(v):
        print(f'  {k}: shape={tuple(v.shape)} dtype={v.dtype}')
    else:
        print(f'  {k}: {v if not hasattr(v, "__len__") else type(v)}')

img = batch['image_input']
print('\nimage_input stats: min=%.3f max=%.3f mean=%.3f' % (img.min(), img.max(), img.mean()))
act = batch['action']
print('action[:, :3] abs mean:', act[..., :3].abs().mean().item())
print('action[..., 9] (grip) unique-ish:', act[..., 9].unique()[:6].tolist())
print('proprio[:, :3] sample:', batch['proprio'][:, :3])
print('image_mask:', batch['image_mask'])
print('domain_id:', batch['domain_id'])
print('instructions:', batch['language_instruction'])

# 再取一个batch确认无限迭代稳定
b2 = next(it)
print('\nsecond batch ok, actions shape:', tuple(b2['action'].shape))
print('SANITY_OK')
