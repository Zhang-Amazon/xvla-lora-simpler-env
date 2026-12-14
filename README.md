# VLA 轻量微调与 SimplerEnv 闭环评测（B 类）

本仓库是复旦大学机器学习课程 B 类（工程实践型）项目的代码、配置、日志与结果。
任务是用公开 VLA 模型 **X-VLA-WidowX** 完成一次完整链路：BridgeData V2 数据处理 →
LoRA 轻量微调 → 独立进程加载 Base / Final → SimplerEnv 闭环评测 → 训练前后对比。

核心结论：在绝对末端控制接口上，**动作接口（soft prompt + 动作头）不能随手放开**。
R1 激进更新把 B-SimplerScore 从 90.0 拉到 40.0；R3 冻结接口、只训练主干 LoRA，
两轮合并恢复到 87.5（T1 20/20、T2 15/20），与 Base 的 90.0 相差 2.5 pp。

---

## 1. 仓库结构

```text
.
├── README.md
├── LICENSE                      # Apache-2.0
├── NOTICE                       # 上游项目归属
├── .gitignore
├── requirements.txt
├── train.sh                     # Final（R3）训练入口
├── evaluate.py                  # 评测入口（调用官方 WidowX client）
├── checkpoint_link.txt          # Final 权重位置、基座与加载方式
├── configs/
│   ├── r3_lora_only.yaml        # Final
│   ├── r1_aggressive.yaml       # 失败消融
│   └── r2_gentle.yaml           # 开发对比
├── train/peft_train.py          # 官方脚本 + 两个 LR scale 参数
├── serve/deploy.py              # 官方推理服务
├── eval/
│   ├── client_spoon.py          # 官方 client + start_id / num_episodes / 5 fps
│   └── client_eggplant.py
├── scripts/
│   ├── convert_bridge_hdf5.py   # LeRobot v3.0 → BridgeHandler HDF5（599 条）
│   ├── convert_bridge_hdf5_v2.py# 扩充到 1350 条
│   ├── make_task_focused_meta.py
│   ├── make_eval_seeds.py       # 生成初始状态清单
│   ├── build_results_csv.py     # 汇总 episodes.csv / results.csv
│   ├── val_loss.py              # 验证损失（Final 选点）
│   ├── check_state.py           # state/action 语义核验
│   ├── check_tasks.py           # 指令分布统计
│   ├── sanity_dataloader.py     # 官方 dataloader 端到端校验
│   └── run_formal_eval.sh       # 正式评测的原始批跑脚本
├── data/
│   ├── episodes.csv             # 80 条逐 episode（含异常/seed/初始状态）
│   ├── results.csv              # 按 run/task 汇总
│   ├── results_summary.csv      # B-SimplerScore 总表
│   ├── eval_seeds.csv           # 预注册初始状态清单（0–23）
│   ├── raw/                     # client 原始 JSONL
│   ├── sample.png               # 数据样本可视化
│   ├── success_rate.png
│   └── per_state_matrix.png
├── logs/
│   ├── train_r3.log             # Final 训练日志
│   ├── train_r1.log             # R1 失败消融日志
│   ├── train_r2.log             # R2 开发对比日志
│   ├── val_loss_r3.json
│   └── val_loss_r1.json
└── videos/
    ├── representative/          # 4 个代表性片段
    ├── base/{spoon,eggplant}/   # Base 20 个
    ├── final/{spoon,eggplant}/  # Final 第二轮 20 个
    └── r1/{spoon,eggplant}/     # R1 消融 20 个

docs/                            # 环境、评测协议、数据与训练的单独说明
```

---

## 2. 环境

- 系统：Windows 11 + WSL2（Ubuntu 22.04），Python 3.10.22
- GPU：RTX 4070 Laptop，8 GB；CUDA 13.0（torch 2.14.1+cu130）
- 关键包：transformers 4.51.3、peft 0.17.1、accelerate 1.2.1、sapien 2.2.2
- SimplerEnv：`255isWhite/SimplerEnv` 的 main 分支；子模块 `ManiSkill2_real2sim`
  锁定到 commit `54ae2e0`。该版本包含绝对末端控制模式
  `arm_pd_ee_target_base_pose_gripper_pd_joint_pos`。
- X-VLA：`https://github.com/2toinf/X-VLA`，本仓库在 commit
  `e43cebae92628eb667f4c8b273bffd85e0127c0f` 的代码上验证。

WSL2 下有两个与模型能力无关、但会阻断评测的工程问题：

1. **SAPIEN 渲染**：NVIDIA 不向 WSL2 暴露 Vulkan/EGL，lavapipe 不支持
   `VK_KHR_external_semaphore_fd`。对 `sapien.libs` 下的 `libkuafu-*.so` 与
   `libsapien.so` 做等长字符串替换为该扩展的替代名，单进程离屏渲染即可工作。
2. **绝对末端控制**：X-VLA 输出基座系绝对位姿（`frame=base`，`use_delta=False`）。
   如果环境按增量解释，机械臂第一步会扎入桌面。用
   `grep control_mode SimplerEnv/simpler_env/utils/env/env_builder.py` 核对控制模式；
   必须是上面的 `arm_pd_ee_target_base_pose_gripper_pd_joint_pos`。

依赖安装：

```bash
conda create -n XVLA python=3.10 -y
conda activate XVLA
pip install -r requirements.txt
# SimplerEnv（含子模块）
git clone --depth 1 --recurse-submodules --shallow-submodules \
  https://github.com/255isWhite/SimplerEnv.git
cd SimplerEnv/ManiSkill2_real2sim && pip install -e . && cd .. && pip install -e .
```

---

## 3. 数据

### 3.1 来源与规模

- 数据集：**BridgeData V2**，本地为 LeRobot v3.0 格式的 `bridgedatav2_val` 子集。
- 规模：14,260 条轨迹、510,795 帧、2,920 种语言指令。
- 机器人/频率/图像：WidowX-250，5 Hz，256×256 RGB。
- 许可：数据卡标注 Apache-2.0。仅用于离线训练；正式评测在 SimplerEnv 中进行，
  训练轨迹与评测初始状态没有重叠。

### 3.2 子集与划分

全量数据中 95% 的指令与本次两个评测任务无关，因此按语义筛选并补充随机子集：

| 类别 | 筛选条件 | train | val |
|---|---|---:|---:|
| T1 相关 | spoon + towel/cloth/napkin | 62 | 6 |
| T2 相关 | eggplant + 容器/灶台 | 134 | 21 |
| 随机补充 | 其余桌面抓放任务 + 随机采样 | 1,021 | 106 |
| **合计** | — | **1,217** | **133** |

- 总计 1,350 条；按**完整轨迹**划分，train/val = 90/10，随机种子 0；
  同一轨迹的相邻帧不会跨集合。
- 训练样本：官方 dataloader 以 30 步动作块切分窗口。验证集为 11,640 个窗口
  （133 条轨迹，`logs/val_loss_r3.json`）；按同一构造规则估算，训练集 1,217 条
  轨迹约 10.6 万个窗口。
- R1 失败消融使用第一轮 599 条子集（541 train / 58 val，验证 4,940 个窗口）。
- 这是一个有偏子集（1350/14260），结论不能外推到全量 BridgeData V2。

### 3.3 字段与动作语义

每个 HDF5 轨迹包含：

| 字段 | 形状 | 含义 |
|---|---|---|
| `proprio` | `[T, 6]` | 基座系 EE 位姿：xyz(3) + euler_xyz(3) |
| `action` | `[T, 7]` | EE 增量 xyz(3) + euler 增量(3) + 夹爪；夹爪 1=张开 |
| `obs/camera0` | `[T]` | 每帧 JPEG 字节（256×256 RGB） |
| `instruction` | 标量 | 该轨迹的语言指令 |

- 位置单位为米，旋转为弧度；夹爪按官方 BridgeHandler 约定二值化（1 表示张开）。
- 输入映射：HDF5 中的 JPEG 字节解码为 256×256 RGB，由 `XVLAProcessor` 做图像
  归一化；`instruction` 经同一 processor 编码为语言 token；7 维 `action` 作为
  30 步动作块的监督目标，前 6 维为基座系 EE 位姿增量，第 7 维为夹爪目标。
- 用相邻帧 state 差分与 action 做数值核验：6 维运动分量相关系数 0.65–0.71，
  量级一致，确认 state 前 6 维是基座系 EE 位姿，无需额外运动学换算。
- 归一化沿用模型自带 processor，并与 `meta/stats.json` 核对；未额外引入统计量。
- 样本可视化见 `data/sample.png`（episode 651，第 8 帧，指令
  “Put eggplant into pot.”）。

### 3.4 转换与校验

`scripts/convert_bridge_hdf5.py` 将 LeRobot parquet + mp4 转为官方 BridgeHandler
兼容的 `ep_XXXXXX.h5`；`convert_bridge_hdf5_v2.py` 在已转换的 599 条基础上扩充到
1,350 条。两个脚本顶部的 `ROOT` / `OUT` 需改为本机路径。转换后运行
`sanity_dataloader.py`，确认 action `(30,20)`、proprio `(20,)`、图像与掩码维度
均能被官方 dataloader 正常读取。

---

## 4. 训练

### 4.1 三组配置

所有组共用同一数据管线与同一 LoRA 结构：`r=8`、`alpha=16`、`target_modules=all-linear`、
`bias=none`，`modules_to_save` 为 `soft_prompt_hub`、`action_encoder`、`action_decoder`。
批大小 1，fp32，AdamW(0.9, 0.95)。

"仅 LoRA"不等于"只调语言模型"：`all-linear` 在 Florence2 主干上命中三个组件，
逐键解析 `adapter_model.safetensors` 得到下表（LoRA 合计 8,028,160，约占 891M 的 0.90%）。

| 组件 | 被替换的线性层 | LoRA 参数 | 占 LoRA |
|---|---|---:|---:|
| DaViT 视觉塔 | 12 个 block 的 channel/spatial 注意力 qkv、proj 与 FFN | 3,080,192 | 38.4% |
| Florence2 语言 encoder | 12 层的 q/k/v/out_proj 与 fc1/fc2 | 1,769,472 | 22.0% |
| Soft-Prompted Transformer | 24 层的 qkv、attn.proj、fc1、fc2 | 3,145,728 | 39.2% |
| 跨模态投影 | `vlm_proj`、`aux_visual_proj` | 32,768 | 0.4% |

W、bias、LayerNorm、embedding 不更新；q/k/v 全部带 LoRA，更新量为
`(alpha/r)·B(Ax) = 2·B(Ax)`。动作接口由 `modules_to_save` 全量保存，
R1/R2 训练、R3 用 `--head_lr_scale 0 --soft_lr_scale 0` 冻结，
故 11.87M = 8.03M LoRA + 3.84M 接口。

| 项目 | R1 激进 | R2 温和接口 | R3 仅主干（Final） |
|---|---|---|---|
| 数据 | 599 条 | 1,350 条 | 1,350 条 |
| 可训练模块 | LoRA + soft prompt + 动作头 | 同 R1 | 仅 LoRA |
| 学习率 | 1e-4 | 2e-5 | 5e-5 |
| 步数 / 冻结 | 5000 / 前 1000 | 1500 / 前 500 | 1000 / 不冻结 |
| 调度 | 恒定 | 余弦衰减 | 恒定 |
| 可训练参数 | 11.87M（1.33%） | 同 R1 | 11.87M（接口 0） |

`train/peft_train.py` 是官方脚本，仅新增 `--head_lr_scale` 与 `--soft_lr_scale`
两个参数（默认 1.0，不改变原行为）；其余训练逻辑、数据管线与 LoRA 配置未改。
R3 用 `--head_lr_scale 0 --soft_lr_scale 0` 冻结动作接口。

### 4.2 资源与日志

- R3：1000 步约 4 分钟，峰值显存约 6 GB。
- R1：5000 步约 19 分钟，峰值显存约 6 GB。
- 完整日志：`logs/train_r3.log`、`logs/train_r1.log`、`logs/train_r2.log`。
- 可训练参数：`11,868,760 / 891,351,216 = 1.3315%`。

### 4.3 Final checkpoint 选择

选择规则在正式评测前确定，并且**只使用开发初始状态 10–19**：

1. 先看 T2 开发成功率（更难、更能区分模型）；
2. 成功数相同时，取验证损失更低的 checkpoint。

| 配置 | checkpoint | 开发 T2 |
|---|---|---:|
| Base | — | 9/10；重跑 10/10 |
| R1 激进 | ckpt-2000 | 5/10 |
| R2 温和接口 | ckpt-250 / ckpt-1500 | 3/10 / 5/10 |
| R3 仅主干 | ckpt-200 / ckpt-1000 | 9/10 / 9/10 |

R3 的 ckpt-200 与 ckpt-1000 开发成功率相同，取验证损失更低的 **ckpt-1000**
（0.8040 对 0.8523，11,640 个验证窗口）。`logs/val_loss_r3.json` 为原始记录。
`logs/val_loss_r1.json` 是 R1 的选点记录（ckpt-5000），**不是 Final**。

### 4.4 Final checkpoint 下载与校验

| 项目 | 内容 |
|---|---|
| 文件 | `ckpt-1000.zip`（PEFT LoRA adapter，42 MB） |
| 发布页 | https://github.com/Zhang-Amazon/xvla-lora-simpler-env/releases/tag/v1.0 |
| 直接下载 | https://github.com/Zhang-Amazon/xvla-lora-simpler-env/releases/download/v1.0/ckpt-1000.zip |
| SHA256 | `4fe9b501f63c98162ee355ef019f5ef8f94e994c5ae63dae30b0e9865bf943fe` |
| 基座 | `2toINF/X-VLA-WidowX`（约 891M） |
| 基座代码 | `https://github.com/2toinf/X-VLA`，commit `e43cebae92628eb667f4c8b273bffd85e0127c0f` |

解压与加载：

```bash
unzip ckpt-1000.zip
python serve/deploy.py   --model_path /path/to/X-VLA-WidowX   --LoRA_path /path/to/ckpt-1000   --host 127.0.0.1 --port 8001 --output_dir ./logs_final
```

`adapter_config.json` 里的 `base_model_name_or_path` 记录的是训练机本地路径，加载时
以 `--model_path` 为准；`modules_to_save` 中的三个接口模块在 R3 中冻结，保存的是
基座权重。完整说明见 `checkpoint_link.txt`。

---

## 5. 闭环评测

### 5.1 任务与协议

| 编号 | SimplerEnv 任务 | 说明 |
|---|---|---|
| T1 | `widowx_spoon_on_towel` | 把勺子放到毛巾上 |
| T2 | `widowx_put_eggplant_in_basket` | 把茄子放入篮子 |

- 控制频率 5 Hz；单 episode 最大 1200 控制步；超时按失败记录。
- 成功判定使用 SimplerEnv **环境原生** success 信号（`env.step()` 的 `done`），
  并与视频文件名中的成功标记交叉核对；`done` 本身不等于成功。
- 无人工动作干预；不筛除失败 episode；不只保存成功结果。
- 动作适配：模型输出 30×20 动作块，client 每次取 10 步执行；动作后处理为
  位置 + 6D 旋转转 Euler + 夹爪阈值（T1 0.7、T2 0.8）。
- Base / Final / R1 使用同一初始状态、同一 client 代码、同一评测参数。

### 5.2 初始状态与隔离

- 正式评测：T1、T2 各 10 个预先确定的初始状态，`episode_id` 0–9。
- 开发/调参/选点：`episode_id` 10–19；20–23 预留未使用。
- 完整清单见 `data/eval_seeds.csv`，重建方式为
  `env.reset(options={"obj_init_options": {"episode_id": id}})`。
- 正式状态在选点完成前不参与任何决策；没有根据结果增删状态。
- 模型端未额外设置采样随机种子（官方 `deploy.py` 默认推理配置）；环境侧以
  `episode_id` 作为初始化标识，`env_seed` 记为 `default`。

### 5.3 运行命令

```bash
# 1) Base 服务（终端 1）
python deploy.py --model_path /path/to/X-VLA-WidowX \
  --host 127.0.0.1 --port 8000 --output_dir ./logs_base

# 2) Final 服务（终端 2，独立进程、不同端口/输出目录）
python deploy.py --model_path /path/to/X-VLA-WidowX \
  --LoRA_path /path/to/ckpt-1000 \
  --host 127.0.0.1 --port 8001 --output_dir ./logs_final

# 3) 评测（终端 3；T1/T2 各 10 个正式状态）
python evaluate.py --task T1 --episodes 10 --start-id 0 \
  --server-port 8000 --output-dir ./logs_base/t1
python evaluate.py --task T2 --episodes 10 --start-id 0 \
  --server-port 8000 --output-dir ./logs_base/t2
python evaluate.py --task T1 --episodes 10 --start-id 0 \
  --server-port 8001 --output-dir ./logs_final/t1
python evaluate.py --task T2 --episodes 10 --start-id 0 \
  --server-port 8001 --output-dir ./logs_final/t2
```

`deploy.py` 用 `./logs/info.json` 做单实例锁，同时跑 Base/Final 时必须给不同的
`--output_dir` 和端口。`eval/client_*.py` 相对官方版本的改动只有：视频 5 fps、
结尾定格 1 秒、增加 `--start_id/--num_episodes`；动作与成功判定逻辑未改。

---

## 6. 结果

### 6.1 主结果

| 模型 / 设置 | T1 勺子 | T2 茄子 | B-SimplerScore | 变化 |
|---|---:|---:|---:|---:|
| Base | 10/10（100%） | 8/10（80%） | **90.0** | — |
| Final（R3）第一轮 | 10/10（100%） | 7/10（70%） | 85.0 | −5.0 pp |
| Final（R3）第二轮 | 10/10（100%） | 8/10（80%） | 90.0 | 0.0 pp |
| Final（R3）两轮合并 | 20/20（100%） | 15/20（75%） | **87.5** | −2.5 pp |
| R1 消融（激进，ckpt-5000） | 7/10（70%） | 1/10（10%） | 40.0 | −50.0 pp |

两轮使用同一 checkpoint、同一组正式初始状态与相同评测参数；第二轮为完整留存视频
的一次重复。逐 episode 明细见 `data/episodes.csv`，汇总见 `data/results.csv` 与
`data/results_summary.csv`。

### 6.2 统计口径

- 单任务成功率 = 成功数 / 评测数 × 100%；B-SimplerScore =（T1 + T2）/ 2。
- 95% Wilson 区间：Base T1 10/10 [72.2, 100]%；Final 合并 T1 20/20 [83.9, 100]%；
  Base T2 8/10 [49.0, 94.3]%；Final 合并 T2 15/20 [53.1, 88.8]%。
- 2.5 pp 的差异远小于单次 10 episode 约 ±1 个 episode 的波动，统计上不可区分；
  结论只支持“新 Final 没有出现 R1 那样的系统性退化”，不支持“超过 Base”。

### 6.3 执行效率

- 成功 episode 约 30–35 步，按 5 Hz 约 6–7 秒；失败 episode 跑满 1200 步，约 4 分钟。
- Base T1/T2 控制步数中位数 32/30；Final 两轮合并 34/34.5；R1 为 508/1200。
- R1 的 12 次失败全部为 1200 步超时，说明策略仍在输出动作，而不是接口错误导致的
  立即终止。

---

## 7. 代表性视频

`videos/representative/` 提供 4 个片段，覆盖两个任务、Base/Final 与成功/失败：

| 文件 | 任务 | 设置 | 结果 |
|---|---|---|---|
| `01_Base_T1_E0_成功.mp4` | T1 | Base，初始状态 E0 | 成功 |
| `02_Final_T1_E2_成功.mp4` | T1 | Final，E2 | 成功（56 步） |
| `03_Final_T2_E6_成功_26步.mp4` | T2 | Final，E6 | 成功（26 步） |
| `04_Final_T2_E2_失败_1200步.mp4` | T2 | Final，E2 | 失败（1200 步超时） |

`videos/base/`、`videos/final/`、`videos/r1/` 另存完整 60 段录像：Base 20 段、
Final 第二轮 20 段、R1 消融 20 段。视频为 5 fps 真实速率，结尾定格 1 秒。
Final 第一轮只保留了逐 episode 步数（见 `data/episodes.csv`），未留存视频。

---

## 8. 复现步骤

以下命令从本仓库根目录开始，`REPO=$(pwd)` 记录仓库位置。

```bash
REPO=$(pwd)

# 0) 基座代码：放在与本仓库同级的 X-VLA/
git clone https://github.com/2toinf/X-VLA.git ../X-VLA
git -C ../X-VLA checkout e43cebae92628eb667f4c8b273bffd85e0127c0f

# 1) 把本仓库的补丁与入口放进 X-VLA
cp train/peft_train.py serve/deploy.py train.sh evaluate.py ../X-VLA/
cp -r eval ../X-VLA/
cd ../X-VLA

# 2) 数据：先把两个转换脚本顶部的 ROOT/OUT 改成本机路径
python "$REPO/scripts/convert_bridge_hdf5.py"
python "$REPO/scripts/convert_bridge_hdf5_v2.py"

# 3) 训练 Final（R3，仅主干 LoRA）
MODEL=/path/to/X-VLA-WidowX META=BridgeData/bridge_train_meta_v2.json OUT=runnings/bridge_lora_only bash train.sh

# 4) 选点：开发状态 10-19 上跑 T2，再比较验证损失
PYTHONPATH=. python "$REPO/scripts/val_loss.py" --base "$MODEL"   --ckpt-dir runnings/bridge_lora_only --ckpts ckpt-200 ckpt-1000   --val-meta BridgeData/bridge_val_meta_v2.json   --out runnings/bridge_lora_only/val_loss_r3.json

# 5) 评测：按 5.3 节启动 Base/Final 两个服务，再运行 evaluate.py
```

数据转换脚本顶部的 `ROOT` / `OUT` 需按本机路径填写；`scripts/run_*.sh` 是实际训练与
评测使用的原始批跑脚本，可作为端口和进程管理的参考。

## 9. 已知限制

1. 每组只训练一个随机种子，未做多 seed 重复。
2. 每任务每轮 10 个 episode；Final 重复两轮，但 87.5 与 90.0 的差异在统计上仍不可
   区分，Base 也只有一轮正式评测。
3. 训练子集是语义筛选的有偏子集（1350/14260），不能外推到全量 BridgeData V2。
4. R3 只评估了 ckpt-200 与 ckpt-1000 两个点，未对 LoRA rank、学习率与步数做完整网格。
5. 离线数据与仿真评测存在域差异；CPU 软件渲染的视觉细节可能与官方 GPU 渲染不同。
6. 官方 95.8% 取自 best rollout，且官方注明 SimplerEnv 存在不可控随机性；本文 90.0
   与官方的对比只能作为参考。

---

## 10. 参考链接

- X-VLA 代码：https://github.com/2toinf/X-VLA
- X-VLA 论文：https://arxiv.org/abs/2510.10274
- 基座 checkpoint：https://huggingface.co/2toINF/X-VLA-WidowX
- SimplerEnv fork：https://github.com/255isWhite/SimplerEnv
- SimplerEnv 论文：https://arxiv.org/abs/2405.05941
- BridgeData V2：https://rail-berkeley.github.io/bridgedata/
