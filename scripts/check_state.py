import pandas as pd, numpy as np

df = pd.read_parquet('/home/zx/vla_project/X-VLA-main/bridgedatav2_val/data/chunk-000/file-000.parquet')
eps = df.groupby('episode_index').size().sort_values(ascending=False)
ep = eps.index[0]
d = df[df.episode_index == ep].sort_values('frame_index')
s = np.stack(d['state'].values)
a = np.stack(d['action'].values)
print('episode', ep, 'len', len(d))
print('state[:3]:')
print(np.round(s[:3], 4))
print('state min per dim:', np.round(s.min(0), 3))
print('state max per dim:', np.round(s.max(0), 3))
print('action[:3]:')
print(np.round(a[:3], 4))
ds = s[1:, :3] - s[:-1, :3]
for i in range(3):
    c = np.corrcoef(a[:-1, i], ds[:, i])[0, 1]
    print(f'corr(action[{i}], dstate[{i}]): {c:.4f}  mean|a|={np.abs(a[:-1, i]).mean():.4f}  mean|ds|={np.abs(ds[:, i]).mean():.4f}')
dsr = s[1:, 3:6] - s[:-1, 3:6]
for i in range(3):
    c = np.corrcoef(a[:-1, 3 + i], dsr[:, i])[0, 1]
    print(f'corr(action[{3 + i}], dstate[{3 + i}]): {c:.4f}')
print('state[:,6] unique (rounded):', np.round(np.unique(np.round(s[:, 6], 2))[:12], 2))
print('action[:,6] unique (rounded):', np.round(np.unique(np.round(a[:, 6], 2))[:12], 2))
print('state euler min/max:', np.round(s[:, 3:6].min(0), 3), np.round(s[:, 3:6].max(0), 3))
