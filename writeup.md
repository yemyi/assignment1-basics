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
