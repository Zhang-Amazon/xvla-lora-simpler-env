"""
阶段4：将 bridgedatav2_val (LeRobot v3.0) 转换为 X-VLA BridgeHandler 要求的 HDF5 格式，
并按任务语义选取子集、划分 train/val、生成训练 meta json。

BridgeHandler (datasets/domain_handler/simulations.py) 期望每个 HDF5 文件:
  /proprio [T, >=6]  xyz(3) + euler_xyz(3)          <- LeRobot state[:, :6]
  /action  [T, ...]  最后一列是夹爪, 1=张开(open)     <- LeRobot action, 第6列二值化
  /obs/camera0 [T]   每帧 JPEG 字节                  <- 从 mp4 解码
  /instruction       标量字符串(该轨迹语言指令)        <- tasks.parquet

输出:
  BridgeData/hdf5/ep_XXXXXX.h5
  BridgeData/bridge_train_meta.json
  BridgeData/bridge_val_meta.json
  阶段4_数据检查报告.md (统计信息)
"""
import os, io, json, subprocess, random
import numpy as np
import pandas as pd
import h5py
import cv2

ROOT = '/home/zx/vla_project/X-VLA-main/bridgedatav2_val'
OUT = '/home/zx/vla_project/X-VLA-main/BridgeData'
HDF5_DIR = os.path.join(OUT, 'hdf5')
os.makedirs(HDF5_DIR, exist_ok=True)
REPORT = os.path.join(OUT, '阶段4_数据检查报告.md')

TARGET_TOTAL = 600          # 训练+验证总轨迹数（课程要求 500-1000）
VAL_RATIO = 0.1
SEED = 0

random.seed(SEED)
np.random.seed(SEED)

# ---------- 1. 读元数据 ----------
tasks = pd.read_parquet(f'{ROOT}/meta/tasks.parquet').reset_index()
tasks.columns = ['task', 'task_index']
tid2task = dict(zip(tasks['task_index'], tasks['task']))

epmeta = pd.read_parquet(f'{ROOT}/meta/episodes/chunk-000/file-000.parquet')
print('episodes meta:', epmeta.shape)

df = pd.read_parquet(f'{ROOT}/data/chunk-000/file-000.parquet',
                     columns=['state', 'action', 'episode_index', 'frame_index', 'task_index'])
print('data frames:', len(df))

ep2task = df.groupby('episode_index')['task_index'].agg(lambda x: int(x.iloc[0]))
eplength = epmeta.set_index('episode_index')['length']

# ---------- 2. 按任务语义选子集 ----------
def eps_of(pred):
    tids = [tid for tid, s in tid2task.items() if pred(s.lower())]
    eps = ep2task[ep2task.isin(tids)].index.tolist()
    return eps

spoon_towel = eps_of(lambda s: 'spoon' in s and ('towel' in s or 'cloth' in s or 'napkin' in s))
eggplant = eps_of(lambda s: 'eggplant' in s and any(k in s for k in ['pot', 'pan', 'plate', 'rack', 'sink', 'burner', 'stove']))
print(f'spoon+towel/cloth/napkin: {len(spoon_towel)} eps')
print(f'eggplant+container: {len(eggplant)} eps')

# 打乱后按类别比例划分 train/val，再补足到 TARGET_TOTAL
def split(lst):
    lst = sorted(lst)
    random.shuffle(lst)
    n_val = max(1, int(len(lst) * VAL_RATIO))
    return lst[n_val:], lst[:n_val]

train_sel, val_sel = [], []
for pool in (spoon_towel, eggplant):
    tr, va = split(pool)
    train_sel += tr
    val_sel += va

n_rest = TARGET_TOTAL - len(train_sel) - len(val_sel)
used = set(train_sel) | set(val_sel)
all_eps = sorted(ep2task.index.tolist())
fill_pool = [e for e in all_eps if e not in used]
random.shuffle(fill_pool)
fill = fill_pool[:n_rest]
tr, va = split(fill)
train_sel += tr
val_sel += va
print(f'train={len(train_sel)}  val={len(val_sel)}')

# ---------- 3. 解码视频 + 写 HDF5 ----------
def decode_episode_frames(video_path, t0, t1, expected):
    """用 ffmpeg 解码 [t0, t1] 的帧, 返回 uint8 [N,H,W,3]; 帧数与 expected 对齐"""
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
    else:  # 不足则末帧补齐
        pad = np.repeat(frames[-1:], expected - n, axis=0)
        frames = np.concatenate([frames, pad], 0)
    return frames

def write_episode_h5(ep):
    d = df[df.episode_index == ep].sort_values('frame_index')
    T = len(d)
    if T < 12:  # 太短的轨迹训练窗口不够
        return None
    state = np.stack(d['state'].values).astype(np.float32)
    action = np.stack(d['action'].values).astype(np.float32)
    # 夹爪二值化: >=0.5 视为张开(1=open, 与 BridgeHandler 约定一致)
    action[:, 6] = (action[:, 6] >= 0.5).astype(np.float32)
    proprio = state[:, :6]
    instruction = tid2task[int(d['task_index'].iloc[0])]

    m = epmeta[epmeta.episode_index == ep].iloc[0]
    vfile = int(m['videos/image/file_index'])
    t0, t1 = float(m['videos/image/from_timestamp']), float(m['videos/image/to_timestamp'])
    video_path = f'{ROOT}/videos/image/chunk-000/file-{vfile:03d}.mp4'
    frames = decode_episode_frames(video_path, t0, t1, T)
    if frames is None:
        return None

    out_path = os.path.join(HDF5_DIR, f'ep_{ep:06d}.h5')
    if os.path.exists(out_path):
        return T
    with h5py.File(out_path, 'w') as f:
        f.create_dataset('proprio', data=proprio)
        f.create_dataset('action', data=action)
        dt = h5py.special_dtype(vlen=np.uint8)
        img_ds = f.create_dataset('obs/camera0', (T,), dtype=dt)
        for i in range(T):
            ok, buf = cv2.imencode('.jpg', cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 92])
            img_ds[i] = np.frombuffer(buf.tobytes(), np.uint8)
        f.create_dataset('instruction', data=np.frombuffer(instruction.encode('utf-8'), np.uint8).tobytes())
    return T

stats = {'train': [], 'val': []}
for split_name, eps in (('train', train_sel), ('val', val_sel)):
    for i, ep in enumerate(eps):
        T = write_episode_h5(ep)
        if T is not None:
            stats[split_name].append(ep)
        if (i + 1) % 50 == 0:
            print(f'{split_name}: {i+1}/{len(eps)} done', flush=True)

# 去掉转换失败的
train_ok, val_ok = stats['train'], stats['val']
print(f'converted: train={len(train_ok)} val={len(val_ok)}')

# ---------- 4. 生成 meta json ----------
def make_meta(eps):
    return {
        "dataset_name": "Bridge",
        "datalist": [os.path.join(HDF5_DIR, f'ep_{e:06d}.h5') for e in eps],
        "language_instruction_key": "instruction",
        "observation_key": ["obs/camera0"],
    }

with open(os.path.join(OUT, 'bridge_train_meta.json'), 'w') as f:
    json.dump(make_meta(train_ok), f, indent=2)
with open(os.path.join(OUT, 'bridge_val_meta.json'), 'w') as f:
    json.dump(make_meta(val_ok), f, indent=2)
print('meta jsons written')

# ---------- 5. 统计报告 ----------
def summarize(eps):
    tasks_c = {}
    lens = []
    for e in eps:
        t = tid2task[ep2task[e]]
        tasks_c[t] = tasks_c.get(t, 0) + 1
        lens.append(int(eplength[e]))
    return tasks_c, lens

lines = ['# 阶段4：数据检查与 train/val 划分报告\n']
lines.append(f'- 源数据：`bridgedatav2_val`（LeRobot v3.0，14260 条轨迹 / 510795 帧 / 2920 种语言指令，5Hz，WidowX250）')
lines.append(f'- `state` 7 维 = 基座系 EE 位姿 xyz(3)+euler(3)+夹爪，已用"动作≈状态增量"数值验证（相关系数 0.65-0.71，量级吻合）')
lines.append(f'- `action` 7 维 = EE 增量 xyz(3)+euler增量(3)+夹爪，夹爪通道已二值化（1=张开，符合官方 BridgeHandler 约定）\n')
lines.append(f'## 子集选择（共 {len(train_ok)+len(val_ok)} 条轨迹，目标 600）\n')
lines.append('| 类别 | 筛选条件 | train | val |')
lines.append('|---|---|---|---|')
st, _ = summarize(train_ok)
sv, _ = summarize(val_ok)
n_spoon_tr = sum(c for t, c in st.items() if 'spoon' in t)
n_spoon_va = sum(c for t, c in sv.items() if 'spoon' in t)
n_egg_tr = sum(c for t, c in st.items() if 'eggplant' in t)
n_egg_va = sum(c for t, c in sv.items() if 'eggplant' in t)
n_other_tr = len(train_ok) - n_spoon_tr - n_egg_tr
n_other_va = len(val_ok) - n_spoon_va - n_egg_va
lines.append(f'| T1 相关 | spoon + towel/cloth/napkin | {n_spoon_tr} | {n_spoon_va} |')
lines.append(f'| T2 相关 | eggplant + 容器/灶台 | {n_egg_tr} | {n_egg_va} |')
lines.append(f'| 随机补充 | 全数据集随机（保持多样性）| {n_other_tr} | {n_other_va} |')
lt, lens_t = summarize(train_ok)
lv, lens_v = summarize(val_ok)
lines.append(f'\n- train 轨迹平均长度：{np.mean(lens_t):.1f} 帧（{np.mean(lens_t)/5:.1f} s）；val：{np.mean(lens_v):.1f} 帧')
lines.append(f'- 划分方式：按轨迹（episode）划分，train/val = 90/10，随机种子 {SEED}，无帧级泄漏')
lines.append(f'- 输出：`~/vla_project/X-VLA-main/BridgeData/hdf5/ep_XXXXXX.h5`（官方 BridgeHandler 兼容格式）')
lines.append(f'- meta：`BridgeData/bridge_train_meta.json`、`BridgeData/bridge_val_meta.json`（peft_train.py 的 --train_metas_path 用法）')
with open(REPORT, 'w') as f:
    f.write('\n'.join(lines) + '\n')
print('report written')
print('DONE')
