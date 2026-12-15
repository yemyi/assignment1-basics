# CS336 Assignment 1 本地实验日志

本文件记录所有本地可运行的实验（环境：Linux，Python 3.12，NVIDIA RTX 3060 Laptop GPU 6GB，内存 7.6GB）。由于本机没有完整 TinyStories/OpenWebText 数据集与 B200 资源，第 7 节实验采用 `tests/fixtures/tinystories_sample_5M.txt` 的本地小规模替代配置，所有结果都会明确标注配置；未运行的大规模实验另行说明。

## 日志与复现基础设施

- 训练脚本 `cs336_basics/train.py` 会把配置、训练 loss、验证 loss、checkpoint 路径和 wall-clock 时间写入 JSONL 文件；每条记录带 `type` 字段（`config` / `train` / `eval` / `checkpoint` / `finished`）。
- `cs336_basics/experiment_utils.py` 提供：
  - `prepare_dataset`：训练本地 BPE tokenizer、序列化 vocab/merges、流式编码 corpus 并按文档边界切分 train/val `.npy`；
  - `read_jsonl` / `extract_curve` / `summarize_records`：读取日志并提取学习曲线/汇总；
  - `write_loss_svg`：用标准库生成 SVG 学习曲线，避免额外依赖。
- 大型产物（token 数组、checkpoint、tokenizer 文件）保存在被 `.gitignore` 忽略的 `experiments/artifacts/`；小型日志与 SVG 图保存在 `experiments/logs/`、`experiments/figures/` 并纳入 git。

## 本地数据准备（替代配置）

使用 `prepare_dataset` 处理 `tests/fixtures/tinystories_sample_5M.txt`：

| 项目 | 值 |
|---|---:|
| corpus 大小 | 5,242,880 字节 |
| BPE vocab size（含 `<|endoftext|>`） | 1,000 |
| 总 token 数 | 1,654,416 |
| train / val token 数 | 1,489,101 / 165,315 |
| 压缩比 | 3.17 bytes/token |
| BPE 训练 / 编码耗时 | 1.09 s / 2.98 s |
| `<|endoftext|>` token ID | 256 |

## 实验记录

### Local TinyStories learning rate sweep

配置：`d_model=128`、`num_layers=4`、`num_heads=4`、`d_ff=320`、`context_length=128`、`batch_size=32`、500 步、`warmup=25`、cosine 到 500 步、`min_lr=0.1·lr`、AdamW `betas=(0.9,0.95)`、`weight_decay=0.1`、`grad_clip=1.0`、seed 0，设备 RTX 3060。日志位于 `experiments/logs/lr_*.jsonl`，曲线位于 `experiments/figures/lr_sweep_*.svg`。

| lr | 最终 train loss | 最终 val loss | 备注 |
|---:|---:|---:|---|
| 3e-4 | 3.684 | 3.787 | 平稳但慢 |
| 1e-3 | 2.967 | 3.094 | 平稳 |
| 3e-3 | 2.507 | 2.661 | 平稳 |
| **1e-2** | **2.316** | **2.467** | 本地最佳 |
| 3e-2 | 2.527 | 2.672 | 略过冲 |
| 1e-1 | 2.970 | 3.080 | 明显变差 |
| 0.3 | 4.257 | 4.365 | 早期波动 |
| 1 | 4.956 | 5.047 | 强烈振荡 |
| 3 | 5.382 | 5.494 | 峰值阶段发散 |
| 10 | 6.413 | 6.294 | 严重发散（train loss 峰值 50–180） |

所有运行的 wall-clock 约 13–16 s（500 步，RTX 3060）。复现命令使用 `python -m` 调用 `cs336_basics.train.main` 并传入上述超参（见 `writeup.md` 第 7 节）；checkpoint 保存在被忽略的 `experiments/artifacts/checkpoints/lr_*/`。

### Local batch size experiment

固定 `lr=1e-2`、500 步，其余配置同上，日志 `experiments/logs/bs_*.jsonl`，曲线 `experiments/figures/bs_val.svg`、`bs_train.svg`。

| batch size | 最终 train | 最终 val | wall-clock (s) | tokens |
|---:|---:|---:|---:|---:|
| 1 | 3.604 | 3.855 | 11.1 | 64,000 |
| 8 | 3.264 | 3.099 | 9.5 | 512,000 |
| 32 | 2.316 | 2.467 | 13.2 | 2,048,000 |
| 64 | 2.108 | 2.280 | 22.5 | 4,096,000 |
| 128 | 1.976 | 2.177 | 40.6 | 8,192,000 |
| 256 | 1.818 | 2.121 | 76.8 | 16,384,000 |
| 512 | 1.719 | 2.121 | 152.8 | 32,768,000 |

batch 512 在 RTX 3060 6 GB 上可运行，未继续测试更大 batch；固定步数下 batch 增大主要增加处理 token 数，256→512 的验证 loss 收益已饱和而耗时翻倍。

### Local generation baseline

在相同小模型上训练 1,500 步（`batch_size=64`、`lr=1e-2`、`warmup=50`、cosine 到 1,500 步、`seed=0`、RTX 3060），日志 `experiments/logs/gen_baseline.jsonl`，最终 train loss 1.707、val loss 2.066，训练耗时 68.2 s，checkpoint 保存在 `experiments/artifacts/checkpoints/gen_baseline/checkpoint_0001500.pt`，验证曲线 `experiments/figures/gen_baseline_val.svg`。

使用 `temperature=0.8`、`top_p=0.95`、`seed=1`、`max_new_tokens=256` 生成，256 个新 token 达到上限且未生成 EOS；完整文本保存在 `experiments/generated_tinystories.txt`，并在 `writeup.md` 的 Problem (generate) 中讨论流畅度与影响因素。

### Local RMSNorm ablation

通过 `--no-rmsnorm` 移除所有 RMSNorm（block 内 `ln1`/`ln2` 与 `ln_final` 均变为恒等映射），其余配置与 500 步学习率扫相同（`batch_size=32`、`warmup=25`、cosine 500、`weight_decay=0.1`、`grad_clip=1.0`、seed 0）。日志 `experiments/logs/ablate_norm_lr_*.jsonl`，曲线 `experiments/figures/ablate_norm_val.svg`、`ablate_norm_train.svg`。

| lr | 最终 train | 最终 val | 备注 |
|---:|---:|---:|---|
| 1e-4 | 4.824 | 4.935 | 稳定但很慢 |
| 1e-3 | 2.881 | 3.007 | 稳定 |
| 3e-3 | 2.458 | 2.620 | 稳定 |
| 1e-2 | 2.304 | 2.460 | 本地最佳，初始 val=36.51 |
| 3e-2 | NaN | NaN | 约 30 步内发散 |
| 1e-1 | NaN | NaN | 约 10–20 步内发散 |

对比带 RMSNorm 的基线（`lr=0.01` 最终 val 2.467，初始 val 7.01）：最佳 lr 下几乎不差，但高 lr 更易发散，且移除后初始 logits/激活尺度明显更大。

### Local pre-norm vs post-norm ablation

通过 `--post-norm` 将每个 block 改为 `z = RMSNorm(x + MHA(x))`、`y = RMSNorm(z + FFN(z))`（保留最终 RMSNorm），其余配置同上（`batch_size=32`、500 步、seed 0）。日志 `experiments/logs/ablate_postnorm_lr_*.jsonl`，曲线 `experiments/figures/ablate_postnorm_val.svg`。

| 配置 | 最终 train | 最终 val |
|---|---:|---:|
| pre-norm lr=1e-2（基线） | 2.316 | 2.467 |
| post-norm lr=1e-2 | 2.335 | 2.488 |
| post-norm lr=3e-3 | 2.451 | 2.621 |
| post-norm lr=1e-3 | 2.929 | 3.057 |

post-norm 在本地 500 步下保持稳定，但同 lr 略差于 pre-norm，降低 lr 则收敛更慢。

### Local RoPE vs NoPE ablation

通过 `--no-rope` 移除 RoPE 位置编码，其余配置与 500 步基线相同（`batch_size=32`、seed 0）。日志 `experiments/logs/ablate_nope_lr_*.jsonl`，曲线 `experiments/figures/ablate_nope_val.svg`。

| 配置 | 最终 train | 最终 val |
|---|---:|---:|
| RoPE lr=1e-2（基线） | 2.316 | 2.467 |
| NoPE lr=1e-2 | 2.769 | 2.888 |
| NoPE lr=3e-3 | 2.854 | 2.985 |

NoPE 明显差于 RoPE，说明显式位置编码有助于本轮小模型学习。

### Local SwiGLU vs SiLU ablation

使用 `--ffn-type silu --d-ff 512`（`d_ff=4·d_model`；SwiGLU 基线为 `d_ff=320`），参数量分别为 1,043,584 与 1,010,816（差约 3.2%），其余配置同 500 步基线。日志 `experiments/logs/ablate_silu_lr_*.jsonl`，曲线 `experiments/figures/ablate_silu_val.svg`。

| 配置 | 最终 train | 最终 val |
|---|---:|---:|
| SwiGLU lr=1e-2 | 2.316 | 2.467 |
| SiLU lr=1e-2 | 2.345 | 2.494 |
| SiLU lr=3e-3 | 2.550 | 2.690 |

两个 lr 下 SwiGLU 都略微优于参数量匹配的非门控 SiLU，但差距很小。

## 训练循环 smoke test

使用 `cs336_basics.train` 在 CPU 上对 40,000 个字节 token 建了一个极小模型（`vocab_size=256`、`d_model=32`、2 层、4 heads、`context_length=32`、`batch_size=8`），先训练 10 步并保存 checkpoint，然后从 step 10 的 checkpoint 恢复训练到 step 20：train loss 约 5.22 → 4.43，val loss 约 5.63 → 4.48，JSONL 日志记录了 `start_iteration=0` 和 `start_iteration=10` 两次运行，确认 memmap/日志/checkpoint resume 工作正常。

## 汇总与未运行项

| 实验组 | 主要日志 | 主要图表 |
|---|---|---|
| 学习率扫描 | `experiments/logs/lr_*.jsonl` | `lr_sweep_low.svg`、`lr_sweep_high.svg`、`lr_sweep_high_train.svg` |
| Batch size | `experiments/logs/bs_*.jsonl` | `bs_val.svg`、`bs_train.svg` |
| 生成基线 | `experiments/logs/gen_baseline.jsonl` | `gen_baseline_val.svg` |
| RMSNorm ablation | `experiments/logs/ablate_norm_lr_*.jsonl` | `ablate_norm_val.svg`、`ablate_norm_train.svg` |
| Post-norm | `experiments/logs/ablate_postnorm_lr_*.jsonl` | `ablate_postnorm_val.svg` |
| NoPE | `experiments/logs/ablate_nope_lr_*.jsonl` | `ablate_nope_val.svg` |
| SwiGLU vs SiLU | `experiments/logs/ablate_silu_lr_*.jsonl` | `ablate_silu_val.svg` |

未运行项：`main_experiment`（OpenWebText 全量训练）与 `leaderboard`（45 分钟 B200 预算/提交）因本机无 OWT 数据且算力与内存不足未运行；`train_bpe_tinystories`、`train_bpe_expts_owt`、`tokenizer_experiments` 的完整数据结果也在 `writeup.md` 中如实标注为本地 fixture 替代或未运行。
