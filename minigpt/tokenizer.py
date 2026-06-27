"""字符级分词器（Character-level Tokenizer）。

用于小型语言模型的简单分词方案：每个唯一字符对应一个 token id。
特别适合名字生成等字符级任务，或作为教学示例理解分词原理。

提供 BOS（序列开始）token 的自动添加和编码/解码接口。
"""

import json
from collections import Counter


class CharTokenizer:
    """字符级分词器。

    编码过程：字符串 -> 字符列表 -> token id 列表
    解码过程：token id 列表 -> 字符列表 -> 字符串

    BOS token 的 id 为 vocab_size - 1，位于所有普通字符之后。

    参数：
        texts: 用于构建词表的文本列表
        add_bos: 是否添加 BOS token
    """

    def __init__(self, texts: list = None, add_bos: bool = True):
        self.add_bos = add_bos
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.vocab_size = 0
        self.bos_id = None

        if texts is not None:
            self.build_vocab(texts)

    def build_vocab(self, texts: list):
        """从文本列表构建字符词表。

        步骤：
        1. 收集所有唯一字符并排序（保证确定性）
        2. 如启用 BOS，为其分配最后一个 id
        """
        chars = sorted(set(''.join(texts)))
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for ch, i in self.char_to_idx.items()}
        self.vocab_size = len(chars)

        if self.add_bos:
            self.bos_id = self.vocab_size
            self.vocab_size += 1

    def encode(self, text: str) -> list:
        """将文本编码为 token id 列表。"""
        return [self.char_to_idx.get(ch, self.bos_id) for ch in text]

    def decode(self, ids: list) -> str:
        """将 token id 列表解码为文本。

        自动跳过 BOS token。
        """
        return ''.join(
            self.idx_to_char.get(i, '')
            for i in ids
            if i != self.bos_id
        )

    def encode_with_bos(self, text: str) -> list:
        """编码文本，自动在开头添加 BOS token。

        训练时使用：帮助模型学习序列起始位置。
        """
        if self.bos_id is not None:
            return [self.bos_id] + self.encode(text)
        return self.encode(text)

    def save(self, path: str):
        """保存分词器配置到 JSON 文件。"""
        data = {
            "add_bos": self.add_bos,
            "char_to_idx": self.char_to_idx,
            "bos_id": self.bos_id,
            "vocab_size": self.vocab_size,
            "idx_to_char": {str(k): v for k, v in self.idx_to_char.items()}
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str):
        """从 JSON 文件加载分词器。"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        tokenizer = cls(add_bos=data["add_bos"])
        tokenizer.char_to_idx = data["char_to_idx"]
        tokenizer.idx_to_char = {int(k): v for k, v in data["idx_to_char"].items()}
        tokenizer.vocab_size = data["vocab_size"]
        tokenizer.bos_id = data["bos_id"]
        return tokenizer


def load_names_dataset(url: str = None, path: str = "names.txt",
                       min_length: int = 2) -> list:
    """加载名字数据集。

    默认从 Makemore 仓库下载英文名字列表（约 32000 个）。
    每行一个名字，自动过滤空行和过短的条目。

    返回：
        名字列表，每个元素为一个小写字符串
    """
    import urllib.request

    if url is None:
        url = ("https://raw.githubusercontent.com/karpathy/makemore/"
               "988aa59/names.txt")

    if not __import__('os').path.exists(path):
        print(f"Downloading names dataset to {path}...")
        urllib.request.urlretrieve(url, path)

    with open(path, 'r', encoding='utf-8') as f:
        names = [line.strip().lower() for line in f
                 if line.strip() and len(line.strip()) >= min_length]

    print(f"Loaded {len(names)} names (min_length={min_length})")
    return names


def prepare_training_data(names: list, tokenizer: CharTokenizer,
                           seq_len: int = 32) -> list:
    """将名字列表转换为固定长度的训练序列。

    每个名字添加 BOS 前缀，并用空格填充至 seq_len。
    如果名字超过 seq_len，则截断。

    返回：
        [(input_ids, target_ids), ...] 列表
        其中 target_ids = input_ids 右移一位（next-token prediction）
    """
    pad_id = tokenizer.char_to_idx.get(' ', 0)
    samples = []

    for name in names:
        ids = tokenizer.encode_with_bos(name)
        if len(ids) > seq_len:
            ids = ids[:seq_len]
        else:
            ids = ids + [pad_id] * (seq_len - len(ids))

        # next-token prediction: 用前 n-1 个 token 预测后 n-1 个
        input_ids = ids[:-1]
        target_ids = ids[1:]
        samples.append((input_ids, target_ids))

    return samples
