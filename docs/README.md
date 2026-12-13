# 复现材料索引

本目录把作业要求的复现信息从代码仓库中单独抽出，便于评阅时快速核对。完整内容仍以
根目录 `README.md` 为准。

| 文件 | 内容 |
|---|---|
| `环境与版本.md` | 操作系统、Python、依赖、GPU、X-VLA 与 SimplerEnv 版本、两个工程修复 |
| `评测协议.md` | 任务、初始状态、隔离方式、控制频率、最大步数、成功判定、动作适配、运行命令 |
| `数据与训练.md` | 数据来源与规模、子集与划分、字段与动作语义、三组训练配置、选点规则 |

## 最短复现路径

以下命令从**本仓库根目录**开始；`REPO=$(pwd)` 记录仓库位置。权重从根 README
4.4 节的 Release 链接下载。

```bash
REPO=$(pwd)

# 1) 环境
conda create -n XVLA python=3.10 -y && conda activate XVLA
pip install -r requirements.txt

# 2) 基座代码与 overlay
git clone https://github.com/2toinf/X-VLA.git ../X-VLA
git -C ../X-VLA checkout e43cebae92628eb667f4c8b273bffd85e0127c0f
cp train/peft_train.py serve/deploy.py train.sh evaluate.py ../X-VLA/
cp -r eval ../X-VLA/
cd ../X-VLA

# 3) 数据：先把两个脚本顶部的 ROOT/OUT 改成本机路径
python "$REPO/scripts/convert_bridge_hdf5.py"
python "$REPO/scripts/convert_bridge_hdf5_v2.py"

# 4) 训练 Final（R3）
MODEL=/path/to/X-VLA-WidowX \
META=BridgeData/bridge_train_meta_v2.json \
OUT=runnings/bridge_lora_only \
bash train.sh

# 5) 下载并解压 Final 权重，以独立进程启动 Base / Final
#    ckpt-1000.zip 先下载到 $REPO
unzip "$REPO/ckpt-1000.zip"
python serve/deploy.py --model_path "$MODEL" --port 8000 --output_dir ./logs_base
python serve/deploy.py --model_path "$MODEL" \
  --LoRA_path ./ckpt-1000 --port 8001 --output_dir ./logs_final

# 6) 正式评测（T1/T2 各 10 个初始状态）
python evaluate.py --task T1 --episodes 10 --start-id 0 \
  --server-port 8000 --output-dir ./logs_base/t1
python evaluate.py --task T2 --episodes 10 --start-id 0 \
  --server-port 8000 --output-dir ./logs_base/t2
python evaluate.py --task T1 --episodes 10 --start-id 0 \
  --server-port 8001 --output-dir ./logs_final/t1
python evaluate.py --task T2 --episodes 10 --start-id 0 \
  --server-port 8001 --output-dir ./logs_final/t2
```

评测必须在 SimplerEnv 的 WidowX 环境中运行，不能把本目录当作纯离线脚本执行。
