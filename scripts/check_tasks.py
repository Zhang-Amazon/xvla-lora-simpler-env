import os
import pandas as pd
import numpy as np

ROOT = '/home/zx/vla_project/X-VLA-main/bridgedatav2_val'

# --- tasks ---
tasks = pd.read_parquet(f'{ROOT}/meta/tasks.parquet')
tasks = tasks.reset_index()
tasks.columns = ['task', 'task_index'] if list(tasks.columns[:2]) != ['task', 'task_index'] else tasks.columns
print('total tasks:', len(tasks))

# --- episodes meta ---
ep_dir = f'{ROOT}/meta/episodes'
print('episodes dir sample:', sorted(os.listdir(ep_dir))[:5])
p = os.path.join(ep_dir, sorted(os.listdir(ep_dir))[0])
files = sorted(os.listdir(p))
print('inside first file-dir:', files[:5])
epmeta = pd.read_parquet(os.path.join(p, files[0]))
print('episodes meta columns:', list(epmeta.columns))
print(epmeta.head(3).to_string())

# --- global action gripper values & task distribution ---
import pyarrow.parquet as pq
chunk_dir = f'{ROOT}/data/chunk-000'
pf = os.path.join(chunk_dir, 'file-000.parquet')
df = pq.read_table(pf).to_pandas()
print('\nfile-000 rows:', len(df), 'episodes:', df.episode_index.nunique())

# task distribution over episodes in this file
ep2task = df.groupby('episode_index')['task_index'].agg(lambda x: x.iloc[0])
counts = ep2task.value_counts()
print('\ntop 15 tasks (episode count) in file-000:')
tid2task = dict(zip(tasks['task_index'], tasks['task']))
for tid, c in counts.head(15).items():
    print(f'  [{tid}] {tid2task.get(tid)}: {c}')

# spoon / eggplant related
for kw in ['spoon', 'eggplant']:
    sub = tasks[tasks['task'].str.contains(kw, case=False, na=False)]
    print(f'\n--- {kw} tasks ---')
    for _, r in sub.iterrows():
        n_ep = (ep2task == r['task_index']).sum()
        n_fr = (df['task_index'] == r['task_index']).sum()
        print(f"  [{r['task_index']}] {r['task']}: episodes_in_file000={n_ep}, frames={n_fr}")

# gripper semantics
a = np.stack(df['action'].values)
print('\naction[:,6] unique:', np.unique(a[:, 6])[:10], '... counts of -1/1:',
      int((a[:, 6] < 0).sum()), int((a[:, 6] > 0).sum()))

# video layout
vdir = f'{ROOT}/videos'
print('\nvideo keys:', os.listdir(vdir))
vk = os.listdir(vdir)[0]
print('videos/%s/chunk-000 files:' % vk, sorted(os.listdir(f'{vdir}/{vk}/chunk-000'))[:5])
