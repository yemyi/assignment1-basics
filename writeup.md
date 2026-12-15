# CS336 Assignment 1 书面题解答

本文件回答 `cs336_assignment1_basics.pdf` 中的书面问题。第 7 节的完整训练实验受本地资源限制，使用仓库自带 fixture 做小规模替代实验；所有未运行的全量实验均如实标注。

## 2.1 Unicode Standard

### Problem (unicode1): Understanding Unicode

(a) `chr(0)` 返回空字符（NULL 控制字符，U+0000）。

(b) 它的 `repr()` 表示为转义形式 `'\x00'`，而 `print()` 输出该控制字符本身，在终端上不显示任何可见字形。

(c) 该字符可以正常出现在 Python 字符串中，拼接等操作不会报错；`print()` 遇到它时不会显示可见内容（在常见终端中表现为被忽略），而 `repr()` 会显式显示 `\x00`。
