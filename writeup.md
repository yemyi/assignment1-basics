# CS336 Assignment 1 书面题解答

本文件回答 `cs336_assignment1_basics.pdf` 中的书面问题。第 7 节的完整训练实验受本地资源限制，使用仓库自带 fixture 做小规模替代实验；所有未运行的全量实验均如实标注。

## 2.1 Unicode Standard

### Problem (unicode1): Understanding Unicode

(a) `chr(0)` 返回空字符（NULL 控制字符，U+0000）。

(b) 它的 `repr()` 表示为转义形式 `'\x00'`，而 `print()` 输出该控制字符本身，在终端上不显示任何可见字形。

(c) 该字符可以正常出现在 Python 字符串中，拼接等操作不会报错；`print()` 遇到它时不会显示可见内容（在常见终端中表现为被忽略），而 `repr()` 会显式显示 `\x00`。

## 2.2 Unicode Encodings

### Problem (unicode2): Unicode Encodings

(a) UTF-8 对常见字符（ASCII）只需 1 字节，整体比 UTF-16/UTF-32 更紧凑，并且与 ASCII 兼容、没有字节序（endianness）或 BOM 问题；同时它是互联网上占绝对主导地位的编码，能避免同一文本在不同编码间转换带来的歧义。

(b) 反例：输入字节串 `b'\xc3\xa9'`（即 `"é".encode("utf-8")`）。该函数逐字节调用 `bytes([b]).decode("utf-8")`，而 `0xc3` 和 `0xa9` 都只是多字节 UTF-8 字符的组成部分，单独解码会抛出 `UnicodeDecodeError`；原因是 UTF-8 字符可能跨越多个字节，必须把连续字节组合起来再解码，不能逐个字节独立解码。

(c) 例如 `b'\xc3\x28'`：首字节 `0xc3` 表示一个 2 字节 UTF-8 序列，但第二个字节 `0x28` 不是合法的续字节（合法续字节范围是 `0x80`–`0xbf`），因此该字节序列不对应任何 Unicode 字符。

## 2.5 BPE Tokenizer Training

### Problem (train_bpe_tinystories): BPE Training on TinyStories

(a) 本地未下载完整的 TinyStories 数据集，改用仓库自带的 5 MiB 子集 `tests/fixtures/tinystories_sample_5M.txt` 训练 10,000 词表（含 `<|endoftext|>` 特殊 token）：耗时 1.23 s，峰值 RSS 约 46 MB，共学得 9,743 个 merge；词表中最长的 token 是 `b' congratulations'`（16 字节）。它由高频词 `congratulations` 和前面的空格合并而成，在儿童故事语料中反复出现，因此最长 token 是一个完整且常见的英文词是合理的（注意这不是完整 TinyStories 上的 10K 训练结果，完整数据集训练受本机内存与下载限制未运行）。

(b) 用 `cProfile` 对上述本地训练做 profiling，累计耗时最多的是预分词阶段 `_count_pretokens`（约 2.27 s / 3.33 s，约占总时间 68%），主要开销来自 `regex.finditer` 对字符的匹配与逐字符编码；merge 阶段的增量 pair 统计、bucket 维护与堆操作合计约占其余 32%。

### Problem (train_bpe_expts_owt): BPE Training on OpenWebText

(a) 本地没有 OpenWebText 数据，未下载和训练 32,000 词表的 OWT tokenizer，因此无法报告 OWT 词表的最长 token；该实验需要的数据量与内存/时间（讲义参考上限 ≤12 小时、≤100 GB RAM）超出本机本地可运行范围。

(b) 同样由于未运行 OWT 训练，无法给出真实的 TinyStories vs. OpenWebText tokenizer 对比数据；从语料性质预期，OpenWebText 覆盖网页、代码、标点、多种主题与多语言片段，学到的 token 会更偏通用子词/标点和网页模板，而 TinyStories 词表会更偏向重复的儿童故事词组（本地 10K 词表最长 token 为 `' congratulations'` 即体现了这种分布）。

## 2.7 Tokenizer Experiments

### Problem (tokenizer_experiments): Experiments with tokenizers

(a) 本地没有完整的 TinyStories/OWT 数据及对应的 10K/32K 官方 tokenizer，因此改用 5 MiB TinyStories fixture 上训练的 10K 词表 tokenizer 对其中 10 篇文档做本地替代实验：这 10 篇共 10,778 UTF-8 字节，编码为 2,682 个 token，压缩比为 4.02 bytes/token（各文档在 3.62–4.37 之间）；OpenWebText 对应的 32K tokenizer 未运行，无法给出其数值。

(b) 由于没有 OWT 样本与 OWT tokenizer，无法给出真实的跨域压缩比；作为本地分布外现象的参考，用该 TinyStories tokenizer 编码仓库的 `german.txt` 仅得到约 1.98 bytes/token（英语 TinyStories 为 4.02），说明域外文本会被切得更碎、需要更多 token；预期 OWT 样本用 TinyStories tokenizer 也会出现压缩比下降和更多碎片化子词。

(c) 用 `encode_iterable` 流式编码 5,242,880 字节的 TinyStories fixture 耗时 3.24 s，吞吐约 1.62 MB/s（约 392K tokens/s）；按该吞吐估算，编码 825 GB 的 Pile 约需 141.6 小时（本地实测值，受单线程实现与 CPU 影响，不是官方完整 tokenizer 的数值）。

(d) 因为词表大小只有 10,000 或 32,000，所有 token ID 都小于 65,536，可以无损放入无符号 16 位整数（`uint16`）中；相比 `int32`/`int64`，`uint16` 能把大规模 token 序列的磁盘和内存占用减半（甚至降为 1/4），且不会溢出。

## 3.5 Transformer LM Resource Accounting

### Problem (transformer_accounting): Transformer LM resource accounting

本题均使用作业架构（无 bias 的线性层、SwiGLU、RMSNorm、RoPE、独立的输入 embedding 和输出 `lm_head`），forward FLOPs 只统计矩阵乘法，假设单条长度为 `T` 的输入序列（batch size = 1）。符号：`V = vocab_size`，`d = d_model`，`L = num_layers`，`d_ff` 为前馈中间维度，`T = context_length`。

参数数量公式：

- token embedding：`V·d`；输出 `lm_head`：`d·V`；最终 RMSNorm：`d`。
- 每层：Q/K/V/O 四个投影 `4d²`，RMSNorm 的 `ln1`、`ln2` 共 `2d`，SwiGLU 的三个矩阵 `w1/w2/w3` 共 `3·d·d_ff`。
- 总参数：`2Vd + L(4d² + 3d·d_ff + 2d) + d`。

Forward FLOPs（每条长度为 `T` 的序列）：

- 每层 Q/K/V/O 投影：`4 × 2Td² = 8Td²`。
- 每层注意力分数 `QKᵀ`（所有 head 合计）：`2T²d`；注意力权重乘 `V`：`2T²d`；两项合计 `4T²d`。
- 每层 SwiGLU FFN：`w1`、`w3` 各 `2T·d·d_ff`，`w2` 为 `2T·d_ff·d`，合计 `6T·d·d_ff`。
- 输出 `lm_head`：`2T·d·V`。
- 总 FLOPs：`L(8Td² + 4T²d + 6T·d·d_ff) + 2T·d·V`。

(a) GPT-2 XL 配置为 `V=50,257, T=1,024, L=48, d=1,600, num_heads=25, d_ff=4,288`（head 维度为 64）。由上述公式，参数为 `2·50257·1600 + 48(4·1600² + 3·1600·4288 + 2·1600) + 1600 = 1,640,452,800`（约 16.40 亿个可训练参数；RoPE 的 sin/cos buffer 不可训练且不计入）。若每个参数用 float32（4 字节），仅加载模型权重需要 `1,640,452,800 × 4 = 6,561,811,200` 字节，约 6.56 GB（约 6.11 GiB）。

(b) GPT-2 XL 的矩阵乘法清单及 FLOPs（每条 `T=1024` 的序列）：

| 组件（每层，共 48 层） | 矩阵乘法 | 每层 FLOPs | 48 层总 FLOPs | 占完整 forward 比例 |
|---|---|---:|---:|---:|
| Q/K/V/O 投影 | `T×d` 与四个 `d×d` 权重相乘 | 20,971,520,000 | 1,006,632,960,000 | 28.62% |
| 注意力 `QKᵀ` 与 `A·V` | 每个 head 两次 `T×d_k` / `d_k×T`，所有 head 合计 `4T²d` | 6,710,886,400 | 322,122,547,200 | 9.16% |
| SwiGLU FFN | `W1`、`W3`（`T×d`×`d×d_ff`）及 `W2`（`T×d_ff`×`d_ff×d`） | 42,152,755,200 | 2,023,332,249,600 | 57.53% |
| 输出 `lm_head` | `T×d` 与 `d×V` 权重相乘 | — | 164,682,137,600 | 4.68% |
| **合计** | | | **3,516,769,894,400** | **100%** |

即总 forward FLOPs 为 `48 × (8·1024·1600² + 4·1024²·1600 + 6·1024·1600·4288) + 2·1024·1600·50257 = 3,516,769,894,400` FLOPs，约 3.52 TFLOPs。

(c) 占比最大的是 SwiGLU 前馈网络（XL 上约占 forward 矩阵乘法 FLOPs 的 57.53%），其次是 Q/K/V/O 投影（28.62%）；注意力 `QKᵀ` 与 `A·V` 只占约 9.16%，`lm_head` 占约 4.68%。

(d) 对 GPT-2 small/medium/large 同样按上述公式计算（`V=50,257`、`T=1,024`，`d_ff` 取距 `8/3·d` 最近的 64 的倍数：small 为 2,048，medium 为 2,752，large 为 3,392；各层数/`d`/head 按题目给定）：

| 模型 | 总 forward FLOPs | Q/K/V/O 投影 | 注意力 `QKᵀ`+`AV` | SwiGLU FFN | `lm_head` |
|---|---:|---:|---:|---:|---:|
| GPT-2 small（12 层，d=768，12 heads） | 291,648,307,200 | 19.88% | 13.25% | 39.76% | 27.10% |
| GPT-2 medium（24 层，d=1024，16 heads） | 830,172,299,264 | 24.83% | 12.42% | 50.05% | 12.70% |
| GPT-2 large（36 层，d=1280，20 heads） | 1,768,530,903,040 | 27.32% | 10.93% | 54.30% | 7.45% |
| GPT-2 XL（48 层，d=1600，25 heads） | 3,516,769,894,400 | 28.62% | 9.16% | 57.53% | 4.68% |

随着模型变大（层数和 `d_model` 增大，而词表大小和上下文长度固定），FFN 的 FLOPs 占比显著上升（39.76% → 57.53%），Q/K/V/O 投影占比也上升（19.88% → 28.62%）；相反，注意力分数/加权部分的占比逐步下降（13.25% → 9.16%），`lm_head` 的占比大幅下降（27.10% → 4.68%），因为注意力项只随 `T²d` 增长而宽度相关项随 `L·d²` 增长，`lm_head` 只随 `d·V` 增长。

(e) 将 GPT-2 XL 的上下文长度从 1,024 增大到 16,384（16 倍）：线性项（投影、FFN、`lm_head`）随 `T` 变为 16 倍，而注意力 `QKᵀ`/`AV` 随 `T²` 变为 256 倍，因此总 FLOPs 从 3.52 TFLOPs 增加到 `133,577,729,638,400` FLOPs（约 133.58 TFLOPs，约为原来的 38.0 倍）。相对贡献方面，注意力从 9.16% 急升至 61.73%，成为绝对主导；SwiGLU FFN 从 57.53% 降至 24.24%，Q/K/V/O 投影从 28.62% 降至 12.06%，`lm_head` 从 4.68% 降至 1.97%。

## 4.2 SGD Optimizer

### Problem (learning_rate_tuning): Tuning the learning rate

本地用讲义中的 `SGD`（步长 `lr / sqrt(t+1)`）和 `torch.manual_seed(0)`、`weights = torch.nn.Parameter(5 * torch.randn((10, 10)))` 对每个学习率运行 10 个训练迭代：`lr=1e1` 时 loss 稳定下降（约从 26.27 降到 3.53，速度比基准 `lr=1` 快）；`lr=1e2` 时衰减更快，前几步由于步长过大出现振荡后迅速收敛到约 0（约 4 步后 loss 接近 0）；`lr=1e3` 时训练发散，loss 在前几步迅速爆炸到约 `2.4e18`，说明过大的学习率会导致参数更新不稳定并溢出。

## 4.3 AdamW

### Problem (adamw_accounting): Resource accounting for training with AdamW

记 `B = batch_size`，`T = context_length`，`V = vocab_size`，`L = num_layers`，`d = d_model`，`H = num_heads`，并按要求取 `d_ff = (8/3)d`；所有张量为 float32（每元素 4 字节）。

**(a) 峰值内存分解**

参数个数：`P = 2Vd + L(4d² + 3d·d_ff + 2d) + d = 2Vd + L(12d² + 2d) + d`。

| 部分 | 字节表达式 | 说明 |
|---|---:|---|
| 参数（parameters） | `4P` | token embedding、每层 4 个投影 + 2 个 RMSNorm + 3 个 FFN 矩阵、最终 RMSNorm、`lm_head` |
| 梯度（gradients） | `4P` | 每个参数对应一个 float32 梯度 |
| 优化器状态（optimizer state） | `8P` | AdamW 的一阶动量 `m` 与二阶动量 `v` 各 `P` 个 float32（每参数 step 计数量级可忽略） |
| 激活（activations） | `4A`，其中见下 | 前向保留用于反向的激活，随 `B` 线性增长 |
| **总峰值内存** | `16P + 4A` | 参数 + 梯度 + 优化器状态 + 激活 |

激活的元素数 `A` 按题目列出的组件逐项计数：

- 每个 Transformer block：
  - 两个 RMSNorm 输出：`2BTd`；
  - MHA：`Q/K/V` 投影 `3BTd` + `QKᵀ`（`BHT²`）+ softmax（`BHT²`）+ 加权求和 `BTd` + 输出投影 `BTd`，共 `5BTd + 2BHT²`；
  - SwiGLU：`W1` 输出、门控分支 SiLU、逐元素乘积、`W3` 输出各 `BTd_ff`，`W2` 输出 `BTd`，共 `4BTd_ff + BTd`。
  - 每层合计：`8BTd + 4BTd_ff + 2BHT²`。
- 最终 RMSNorm：`BTd`。
- 输出 embedding logits：`BTV`。
- cross-entropy on logits：另需一个 `B×T×V` 概率/log-softmax 激活，即 `BTV`。

因此 `A = L(8BTd + 4BTd_ff + 2BHT²) + BTd + 2BTV`；代入 `d_ff = (8/3)d` 得 `A = B·[L((56/3)Td + 2HT²) + Td + 2TV]`。总峰值内存为：

`M(B) = 16P + 4B·[L((56/3)Td + 2HT²) + Td + 2TV]` 字节。

**(b) 代入 GPT-2 XL**（`V=50257, T=1024, L=48, d=1600, H=25`，`d_ff=(8/3)d`）：

`P = 1,635,537,600`，静态部分 `16P = 26,168,601,600` 字节（约 26.17 GB，其中参数约 6.54 GB、梯度约 6.54 GB、优化器状态约 13.08 GB）；激活每样本 `4A = 16,356,614,144` 字节（约 16.36 GB）。因此

`M(B) ≈ 26.1686 GB + 16.3566 GB × B`（若按 GiB 计：`24.3714 GiB + 15.2333 GiB × B`）。

在 80 GB 显存限制下，`B ≤ (80 - 26.1686) / 16.3566 ≈ 3.29`，故最大可用 batch size 为 **3**（按 80 GiB 计算同样是 3）。

**(c) AdamW 单步 FLOPs**：对每个参数元素，按 Algorithm 1 逐项计数：weight decay `2` 次运算（乘 `lr·wd` 再减）、一阶矩更新 `3` 次（两次乘加）、二阶矩更新 `4` 次（平方、两次乘加）、参数更新 `5` 次（开方、加 `eps`、除、乘 `α_t`、减），共约 `14` FLOPs/参数。因此一步 AdamW 约需 `14P` FLOPs（若预先计算标量系数或不计 `lr·wd` 的乘法，约为 `13P`–`14P`；无论常数如何都是 `O(P)`，远小于前向/反向的 `O(P·T)` 量级）。

**(d) GPT-2 XL 训练时间**：单条 `T=1024` 序列的 forward FLOPs 为

`F_seq = L(24Td² + 4T²d) + 2TdV = 3,506,703,564,800` FLOPs（使用 `d_ff=(8/3)d`）。

batch size 1024 时每步 forward 为 `1024·F_seq`，反向为 forward 的 2 倍，故每训练步为 `3 × 1024 × F_seq` FLOPs。400,000 步总 FLOPs 为

`400,000 × 3 × 1024 × 3,506,703,564,800 = 4.3090 × 10²¹` FLOPs。

H100 在 50% MFU 下的有效吞吐为 `0.5 × 495 TFLOP/s = 247.5 TFLOP/s = 2.475 × 10¹⁴ FLOP/s`，所以总时间为 `4.3090×10²¹ / 2.475×10¹⁴ ≈ 1.741×10⁷ s ≈ 4,836` 小时（约 201.5 天，单卡 H100）。若按 `d_ff=4288` 的精确取整配置计算，约 4,850 小时，差异仅约 0.3%。

## 7 Experiments

本机没有完整 TinyStories/OpenWebText 数据与 B200，以下所有第 7 节实验都使用仓库自带的 5 MiB `tests/fixtures/tinystories_sample_5M.txt` 训练 1,000 词表 tokenizer，并切分为 1,489,101 个训练 token 和 165,315 个验证 token。小模型配置为 `d_model=128`、`4` 层、`4` 个 head、`d_ff=320`、`context_length=128`、`batch_size=32`（约 1.01M 参数）；所有结果都是本地小规模替代，不是作业要求的 17M 模型 / 327M tokens 全量结果，也没有达到官方 1.45 验证 loss 指标。

### Problem (learning_rate): Tune the learning rate

(a) 本地用小模型和 500 步固定预算做了对数网格搜索（`lr ∈ {3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 0.3, 1, 3, 10}`，`warmup=25`、cosine 到 500 步、`min_lr=0.1·lr`、AdamW `weight_decay=0.1`、grad clip 1.0、seed 0）。各次运行的最终验证 loss 如下（曲线见 `experiments/figures/lr_sweep_low.svg` 和 `lr_sweep_high.svg`）：

| lr | 最终 train loss | 最终 val loss |
|---:|---:|---:|
| 3e-4 | 3.684 | 3.787 |
| 1e-3 | 2.967 | 3.094 |
| 3e-3 | 2.507 | 2.661 |
| **1e-2** | **2.316** | **2.467** |
| 3e-2 | 2.527 | 2.672 |
| 1e-1 | 2.970 | 3.080 |
| 0.3 | 4.257 | 4.365 |
| 1 | 4.956 | 5.047 |
| 3 | 5.382 | 5.494 |
| 10 | 6.413 | 6.294 |

搜索策略是先按数量级粗扫，再在最优点附近确认；本地最佳学习率为 `lr=1e-2`，最终验证 loss 为 2.467（受小数据/小模型/500 步预算限制，未达到官方 1.45 指标，不能直接与官方 17M 模型结果比较）。

(b) 更高学习率在 warmup 后的峰值阶段出现明显振荡和发散：`lr=0.3`/`1` 的 loss 长期高于初始值并波动，`lr=3` 在前几十步升到约 20–85，`lr=10` 更是升到约 50–180（远超初始 loss 7.01），之后只是随 cosine 衰减才回落，属于明确的不稳定/发散运行（见 `experiments/figures/lr_sweep_high_train.svg`）。这说明“最佳学习率在稳定边缘”在本地上表现为：`lr=1e-2` 能在 500 步内最快降低验证 loss，而继续增大到 `0.3–1` 后每一步更新过大、优化在最优附近震荡，`≥3` 时梯度更新使参数远离极小值而发散；因此先用较大学习率快速下降、但不能越过稳定边界，是选择最佳学习率的核心权衡。

### Problem (batch_size_experiment): Batch size variations

本地固定 `lr=1e-2`、500 步训练，测试 `batch_size ∈ {1, 8, 32, 64, 128, 256, 512}`（其余配置同上；512 是 6 GB 显存上未 OOM 的最大测试值，未逐一重新调 lr）。结果如下（曲线见 `experiments/figures/bs_val.svg` 与 `bs_train.svg`）：

| batch size | 最终 train loss | 最终 val loss | wall-clock (s) | 处理 token 数 |
|---:|---:|---:|---:|---:|
| 1 | 3.604 | 3.855 | 11.1 | 64,000 |
| 8 | 3.264 | 3.099 | 9.5 | 512,000 |
| 32 | 2.316 | 2.467 | 13.2 | 2,048,000 |
| 64 | 2.108 | 2.280 | 22.5 | 4,096,000 |
| 128 | 1.976 | 2.177 | 40.6 | 8,192,000 |
| 256 | 1.818 | 2.121 | 76.8 | 16,384,000 |
| 512 | 1.719 | 2.121 | 152.8 | 32,768,000 |

在固定 500 步下，增大 batch size 会线性增加处理的 token 数并降低梯度方差，因此从 1 到 256 的验证 loss 明显下降；但 batch 512 相比 256 几乎没有验证 loss 收益（2.1212 vs. 2.1211），而 wall-clock 翻倍，显示存在收益递减。小 batch（尤其 1/8）更新噪声大且在固定步数下见到的数据太少，而大 batch 能更好利用 GPU 并稳定梯度，但通常需要相应调大学习率或增加步数，且受显存上限约束。

### Problem (generate): Generate text

本地用小模型训练 1,500 步（`batch_size=64`、`lr=1e-2`、`warmup=50`、cosine 到 1,500 步、约 12.29M tokens、最终验证 loss 2.066）得到 checkpoint，然后在 `temperature=0.8`、`top_p=0.95`、`seed=1`、`max_new_tokens=256` 下用 CLI（`python -m cs336_basics.generate ... --device cpu`）生成。模型在 256 个新 token 时达到上限且未生成 `<|endoftext|>`（因此满足至少 256 tokens 的交付要求），完整文本如下（含 prompt）：

```text
Once upon a time, there was a little girl named Lily. She had a big, kind umbrella. Her favorite toy lived in the big house. One day, Lily went for a walk in the park. She saw a big tree with a shiny shirt. She was curious and wanted to know what was inside.
Lily walked over to the tree and said, "Hello, Chirpy!" Lily was very happy. She woke up and showed her a pick, small, crying. The big, scary bug was dangerous. She knew it was time to eat dirt.
Lily started to complete her pencil. She had never seen a minute before. She looked around and saw a sharp rock on the floor. She said, "Hello, cat! Do you want to play with me?" Anna nodded and said, "Yes, please!"
Anna nodded. She wanted to touch the rock to make her mom record and smile. She said, "Yes, I love playing with your friends. I
```

本地小模型生成的文本整体上有儿童故事的语气和基本语法（开头几句较流畅），但很快出现语义漂移和不合理的搭配（如树上的 `shiny shirt`、`time to eat dirt`、`complete her pencil`），并在 256 token 处被截断，不能与全量 17M 模型的结果相比。影响生成质量的因素至少包括：（1）模型与数据规模很小（约 1.01M 参数、1,000 词表、5 MiB 语料上约 1,200 万 token 的训练预算，验证 loss 2.07 远高于官方 1.45 目标），导致容量和先验不足；（2）解码的 `temperature=0.8`、`top_p=0.95` 与随机种子控制采样随机性和截断范围，过高温度/过宽 top-p 会放大不连贯，过低则容易重复；（3）上下文长度只有 128，生成 256 个 token 时对早期内容的注意力会因截断而丢失，也造成后文人物/情节不一致。

### Problem (layer_norm_ablation): Remove RMSNorm and train

本地把模型中的所有 RMSNorm（包括 block 内的 `ln1`/`ln2` 与最终 `ln_final`）替换为恒等映射后，仍使用相同小模型和 500 步预算；在原来最佳 `lr=1e-2` 以及多个更低/更高学习率下的结果为（曲线见 `experiments/figures/ablate_norm_val.svg` 和 `ablate_norm_train.svg`）：

| no-rmsnorm lr | 最终 train loss | 最终 val loss | 现象 |
|---:|---:|---:|---|
| 1e-4 | 4.824 | 4.935 | 稳定但收敛很慢 |
| 1e-3 | 2.881 | 3.007 | 稳定，收敛较慢 |
| 3e-3 | 2.458 | 2.620 | 稳定，较慢 |
| **1e-2** | **2.304** | **2.460** | 本地最佳，仍稳定 |
| 3e-2 | NaN | NaN | 约 30 步内爆炸到 NaN（发散） |
| 1e-1 | NaN | NaN | 约 10–20 步内爆炸到 NaN（发散） |

在之前最佳 `lr=1e-2` 下移除 RMSNorm 仍然是稳定的（最终 val 2.460，与带 RMSNorm 的 2.467 几乎相同，但初始 val loss 从 7.01 升到 36.51，说明激活/ logits 尺度显著增大）；然而把 lr 提高到 `3e-2` 或 `1e-1` 时会很快发散到 NaN，而带 RMSNorm 时这些学习率仍能运行，说明 RMSNorm 在本实验中主要是扩大稳定学习率范围、改善优化条件数。降低学习率（3e-3/1e-3/1e-4）确实可以保持稳定，但在固定 500 步下收敛明显变慢，验证 loss 依次变差到 2.620/3.007/4.935。

### Problem (pre_norm_ablation): Implement post-norm and train

本地把 Transformer block 改为 post-norm（`z = RMSNorm(x + MHA(x))`、`y = RMSNorm(z + FFN(z))`，保留最终 RMSNorm），在相同小模型、500 步和多个学习率下训练，并与 pre-norm 基线比较（曲线见 `experiments/figures/ablate_postnorm_val.svg`）：

| 配置 | 最终 train loss | 最终 val loss |
|---|---:|---:|
| pre-norm, lr=1e-2（基线） | 2.316 | 2.467 |
| post-norm, lr=1e-2 | 2.335 | 2.488 |
| post-norm, lr=3e-3 | 2.451 | 2.621 |
| post-norm, lr=1e-3 | 2.929 | 3.057 |

在本机小规模实验中 post-norm 没有出现发散，但相同 lr=1e-2 下的验证 loss（2.488）略差于 pre-norm（2.467），且低 lr 时收敛更慢；这与 pre-norm 通常更易优化、梯度流更直接的经验一致，但本地 500 步的差异较小，不能代表大规模训练下的稳定性差异。

### Problem (no_pos_emb): Implement NoPE

本地通过 `--no-rope` 移除所有 RoPE，保持其他结构不变，在相同 500 步预算下与 RoPE 基线比较（曲线见 `experiments/figures/ablate_nope_val.svg`）：

| 配置 | 最终 train loss | 最终 val loss |
|---|---:|---:|
| RoPE, lr=1e-2（基线） | 2.316 | 2.467 |
| NoPE, lr=1e-2 | 2.769 | 2.888 |
| NoPE, lr=3e-3 | 2.854 | 2.985 |

去掉 RoPE 后验证 loss 明显变差（从 2.467 升到 2.888），说明显式位置信息在本任务上仍然显著有用；虽然带因果 mask 的 decoder-only Transformer 理论上可以通过注意力模式隐式推断位置，但这个小模型在 500 步内未能充分弥补缺失的位置信号。

### Problem (swiglu_ablation): SwiGLU vs. SiLU

本地实现非门控的 `SiLUFeedForward`（`W2(silu(W1 x))`），并按讲义要求取 `d_ff = 4·d_model = 512`，使参数量与默认 SwiGLU（`d_ff=320`）近似匹配：SwiGLU 模型 1,010,816 参数，SiLU 模型 1,043,584 参数（相差约 3%）。相同 500 步预算下结果如下（曲线见 `experiments/figures/ablate_silu_val.svg`）：

| 配置 | 最终 train loss | 最终 val loss |
|---|---:|---:|
| SwiGLU, lr=1e-2（基线） | 2.316 | 2.467 |
| SiLU FFN, lr=1e-2 | 2.345 | 2.494 |
| SiLU FFN, lr=3e-3 | 2.550 | 2.690 |

在近似匹配参数量下，SwiGLU 在本地两个学习率上都略优于非门控 SiLU（lr=1e-2 时 val 2.467 vs. 2.494），差距很小但在 500 步内一致；说明门控分支带来的条件化能力对本任务有一点帮助，但该小规模实验不足以量化论文中更大的差异。

### Problem (experiment_log): Experiment logging

实验日志基础设施包括 `cs336_basics/train.py` 的结构化 JSONL 日志（记录 config、train loss、val loss、checkpoint、finished，含 step 与 wall-clock 时间）、`cs336_basics/experiment_utils.py` 的数据准备/日志读取/汇总/SVG 曲线绘制，以及汇总文档 `experiments/log.md`。所有本地运行的原始日志在 `experiments/logs/*.jsonl`，曲线图在 `experiments/figures/*.svg`，生成文本在 `experiments/generated_tinystories.txt`；大型 checkpoint/token 数组位于 `.gitignore` 忽略的 `experiments/artifacts/`。下表汇总全部本地实验：

| 实验 | 本地配置 | 关键结果 |
|---|---|---|
| BPE 训练 | 5 MiB fixture，vocab 10,000 | 1.23 s，46 MB RSS，最长 token `b' congratulations'` |
| Tokenizer 压缩/吞吐 | 10K 词表，fixture | 4.02 bytes/token；流式 1.62 MB/s（Pile 825GB 约 141.6 h） |
| SGD toy LR | 讲义例子，10 步 | lr=10 慢降，lr=100 快速收敛，lr=1000 发散 |
| Learning rate | 小模型 500 步 | 最佳 lr=1e-2，val 2.467；lr≥3 不稳定 |
| Batch size | 500 步，bs∈{1..512} | bs 增大同 step 下 token 数增加，val 从 3.855 降至 2.121（512 饱和） |
| Generation | 1500 步 checkpoint，temp 0.8/top-p 0.95 | 生成 256 tokens；局部流畅但语义漂移 |
| RMSNorm ablation | 同上 | 移除后 lr=0.01 val 2.460，但初始 val 36.5，lr≥0.03 NaN 发散；低 lr 变慢 |
| Post-norm | 同上 | lr=0.01 val 2.488，略差于 pre-norm |
| NoPE | 同上 | lr=0.01 val 2.888，明显差于 RoPE |
| SwiGLU vs SiLU | d_ff=512 匹配参数 | SwiGLU 2.467 vs. SiLU 2.494（lr=0.01） |

训练脚本 `train.py` 也通过了端到端 smoke test：在 CPU 上用小字节序列训练 20 步，train loss 从约 5.22 降至 4.43、val loss 从 5.63 降至 4.48，保存并在 step 10 的 checkpoint 上成功恢复继续到 step 20，验证了 memmap 数据加载、JSONL 日志、checkpoint 保存/加载和周期性验证。

### Problem (main_experiment): Experiment on OWT

本机未下载 OpenWebText，且 RTX 3060 6 GB / 7.6 GB 内存无法运行官方同架构 327M tokens 的完整训练（更不用说 B200 预算），因此该实验未运行，不报告 OWT 学习曲线或生成文本；从数据性质预期，相同模型和计算预算下 OWT 的验证 loss 会明显高于 TinyStories（网页文本更多样、噪声更大、长尾更重，且 tokenizer 词表更大导致每 token 预测更难），其生成文本也更难流畅。

### Problem (leaderboard): Leaderboard

由于本地没有 OWT 训练数据、也没有 B200 资源完成 45 分钟预算的系统性修改与训练，本项目未运行 leaderboard 实验，也未向 leaderboard 提交结果；不以本地小规模 TinyStories 实验冒充 leaderboard 结果。
