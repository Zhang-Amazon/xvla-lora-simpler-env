"""阶段8b：从已转换的 HDF5 中构造任务聚焦子集（spoon/towel/eggplant/basket/plate/pan/pot/carrot），
不重新解码视频，仅生成 meta json。"""
import os, json
import numpy as np
import pandas as pd
import h5py

ROOT = '/home/zx/vla_project/X-VLA-main/bridgedatav2_val'
OUT = '/home/zx/vla_project/X-VLA-main/BridgeData'
HDF5_DIR = os.path.join(OUT, 'hdf5')

tasks = pd.read_parquet(f'{ROOT}/meta/tasks.parquet').reset_index()
tasks.columns = ['task', 'task_index']
tid2task = dict(zip(tasks['task_index'], tasks['task']))

df = pd.read_parquet(f'{ROOT}/data/chunk-000/file-000.parquet', columns=['episode_index', 'task_index'])
ep2task = df.groupby('episode_index')['task_index'].agg(lambda x: int(x.iloc[0]))

KEYS = ['spoon', 'towel', 'cloth', 'napkin', 'eggplant', 'basket', 'plate', 'pan', 'pot', 'carrot']
def relevant(ep):
    s = tid2task[ep2task[ep]].lower()
    return any(k in s for k in KEYS)

eps = [e for e in sorted(ep2task.index) if os.path.exists(os.path.join(HDF5_DIR, f'ep_{e:06d}.h5')) and relevant(e)]
print('task-focused episodes:', len(eps))
rng = np.random.RandomState(0)
rng.shuffle(eps)
n_val = max(1, int(len(eps) * 0.1))
val, train = eps[:n_val], eps[n_val:]

def make_meta(es):
    return {
        "dataset_name": "Bridge",
        "datalist": [os.path.join(HDF5_DIR, f'ep_{e:06d}.h5') for e in es],
        "language_instruction_key": "instruction",
        "observation_key": ["obs/camera0"],
    }

json.dump(make_meta(train), open(os.path.join(OUT, 'bridge_train_meta_v3.json'), 'w'), indent=2)
json.dump(make_meta(val), open(os.path.join(OUT, 'bridge_val_meta_v3.json'), 'w'), indent=2)
print(f'train={len(train)} val={len(val)}')
print('DONE')
