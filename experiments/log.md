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

（后续实验完成后在对应 Problem 的提交中补充运行配置、曲线和数据。）
