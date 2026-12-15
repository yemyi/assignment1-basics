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
