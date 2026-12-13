"""
阶段8：在原有 599 条桥数据子集基础上扩充训练集，复用已转换的 HDF5，仅转换新增轨迹。
输出 bridge_train_meta_v2.json / bridge_val_meta_v2.json（不覆盖原 meta）。
"""
import os, io, json, subprocess, random
import numpy as np
import pandas as pd
import h5py
import cv2

ROOT = '/home/zx/vla_project/X-VLA-main/bridgedatav2_val'
OUT = '/home/zx/vla_project/X-VLA-main/BridgeData'
HDF5_DIR = os.path.join(OUT, 'hdf5')
TARGET_TOTAL = 1350
VAL_RATIO = 0.1
SEED = 0

random.seed(SEED)
np.random.seed(SEED)

tasks = pd.read_parquet(f'{ROOT}/meta/tasks.parquet').reset_index()
tasks.columns = ['task', 'task_index']
tid2task = dict(zip(tasks['task_index'], tasks['task']))

epmeta = pd.read_parquet(f'{ROOT}/meta/episodes/chunk-000/file-000.parquet')
df = pd.read_parquet(f'{ROOT}/data/chunk-000/file-000.parquet',
                     columns=['state', 'action', 'episode_index', 'frame_index', 'task_index'])
ep2task = df.groupby('episode_index')['task_index'].agg(lambda x: int(x.iloc[0]))
eplength = epmeta.set_index('episode_index')['length']

# 已有划分（从旧 meta 读取）
def eps_from_meta(name):
    d = json.load(open(os.path.join(OUT, name)))
    return [int(os.path.basename(p).split('_')[1].split('.')[0]) for p in d['datalist']]

old_train = eps_from_meta('bridge_train_meta.json')
old_val = eps_from_meta('bridge_val_meta.json')
old_all = set(old_train) | set(old_val)
print(f'old train={len(old_train)} val={len(old_val)}', flush=True)

# 新增候选：优先所有与 SimplerEnv-WidowX 任务相关的轨迹，再随机补足
def text_of(ep):
    return tid2task[ep2task[ep]].lower()

# 优先级 A：与评测任务最接近（eggplant / spoon+towel）
rel_a = [e for e in ep2task.index if e not in old_all and (
    'eggplant' in text_of(e) or ('spoon' in text_of(e) and
    any(k in text_of(e) for k in ['towel', 'cloth', 'napkin'])))]
# 优先级 B：同属桌面抓放（towel/basket/plate/pan/pot/carrot）
rel_b = [e for e in ep2task.index if e not in old_all and e not in set(rel_a) and any(
    k in text_of(e) for k in ['towel', 'cloth', 'napkin', 'basket', 'plate', 'pan', 'pot', 'carrot'])]
print(f'priority A={len(rel_a)} B={len(rel_b)}', flush=True)

all_eps = sorted(ep2task.index.tolist())
rest = [e for e in all_eps if e not in old_all and e not in set(rel_a) and e not in set(rel_b)]
random.shuffle(rest)

# 目标：train 1215 / val 135（共 1350）
n_target_val = int(TARGET_TOTAL * VAL_RATIO)
n_target_train = TARGET_TOTAL - n_target_val
n_new_needed = (n_target_train - len(old_train)) + (n_target_val - len(old_val))
# A 全收，B 最多 400 条，其余随机补足
random.shuffle(rel_a); random.shuffle(rel_b)
cand = rel_a + rel_b[:400] + rest
cand = cand[:max(0, n_new_needed)]
print(f'selected new={len(cand)}', flush=True)

new_train, new_val = [], []
n_rel_val = max(1, int(len(cand) * VAL_RATIO))
new_val += cand[:n_rel_val]
new_train += cand[n_rel_val:]
print(f'planned new train={len(new_train)} val={len(new_val)}', flush=True)
train_sel = old_train + new_train
val_sel = old_val + new_val
print(f'total train={len(train_sel)} val={len(val_sel)}', flush=True)


def decode_episode_frames(video_path, t0, t1, expected):
    cmd = ['ffmpeg', '-v', 'error', '-ss', f'{t0:.3f}', '-to', f'{t1:.3f}',
           '-i', video_path, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    raw = subprocess.run(cmd, capture_output=True).stdout
    n = len(raw) // (256 * 256 * 3)
    if n == 0:
        return None
    frames = np.frombuffer(raw[:n * 256 * 256 * 3], np.uint8).reshape(n, 256, 256, 3)
    if n >= expected:
        idx = np.round(np.linspace(0, n - 1, expected)).astype(int)
        frames = frames[idx]
    else:
        pad = np.repeat(frames[-1:], expected - n, axis=0)
        frames = np.concatenate([frames, pad], 0)
    return frames


def write_episode_h5(ep):
    out_path = os.path.join(HDF5_DIR, f'ep_{ep:06d}.h5')
    if os.path.exists(out_path):
        return True
    d = df[df.episode_index == ep].sort_values('frame_index')
    T = len(d)
    if T < 12:
        return False
    state = np.stack(d['state'].values).astype(np.float32)
    action = np.stack(d['action'].values).astype(np.float32)
    action[:, 6] = (action[:, 6] >= 0.5).astype(np.float32)
    proprio = state[:, :6]
    instruction = tid2task[int(d['task_index'].iloc[0])]
    m = epmeta[epmeta.episode_index == ep].iloc[0]
    vfile = int(m['videos/image/file_index'])
    t0, t1 = float(m['videos/image/from_timestamp']), float(m['videos/image/to_timestamp'])
    video_path = f'{ROOT}/videos/image/chunk-000/file-{vfile:03d}.mp4'
    frames = decode_episode_frames(video_path, t0, t1, T)
    if frames is None:
        return False
    with h5py.File(out_path, 'w') as f:
        f.create_dataset('proprio', data=proprio)
        f.create_dataset('action', data=action)
        dt = h5py.special_dtype(vlen=np.uint8)
        img_ds = f.create_dataset('obs/camera0', (T,), dtype=dt)
        for i in range(T):
            ok, buf = cv2.imencode('.jpg', cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 92])
            img_ds[i] = np.frombuffer(buf.tobytes(), np.uint8)
        f.create_dataset('instruction',
                         data=np.frombuffer(instruction.encode('utf-8'), np.uint8).tobytes())
    return True


def convert(eps, name):
    ok = []
    for i, ep in enumerate(eps):
        if write_episode_h5(ep):
            ok.append(ep)
        if (i + 1) % 50 == 0:
            print(f'{name}: {i+1}/{len(eps)} done', flush=True)
    return ok


new_train_ok = convert(new_train, 'new_train')
new_val_ok = convert(new_val, 'new_val')
train_ok = [e for e in train_sel if os.path.exists(os.path.join(HDF5_DIR, f'ep_{e:06d}.h5'))]
val_ok = [e for e in val_sel if os.path.exists(os.path.join(HDF5_DIR, f'ep_{e:06d}.h5'))]
print(f'final train={len(train_ok)} val={len(val_ok)}', flush=True)


def make_meta(eps):
    return {
        "dataset_name": "Bridge",
        "datalist": [os.path.join(HDF5_DIR, f'ep_{e:06d}.h5') for e in eps],
        "language_instruction_key": "instruction",
        "observation_key": ["obs/camera0"],
    }

with open(os.path.join(OUT, 'bridge_train_meta_v2.json'), 'w') as f:
    json.dump(make_meta(train_ok), f, indent=2)
with open(os.path.join(OUT, 'bridge_val_meta_v2.json'), 'w') as f:
    json.dump(make_meta(val_ok), f, indent=2)
print('meta v2 written')
print('DONE')
