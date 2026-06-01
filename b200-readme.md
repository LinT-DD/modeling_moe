# B200 Megatron-LM 使用说明

本文档说明如何在 B200 环境中准备 Megatron-LM 运行环境、下载模型和数据，并把本仓库的 MoE 修改应用到官方 Megatron-LM 代码库。

## 1. 准备 Conda 环境包

环境包只需要下载一次。

```bash
git clone -b megatron-b200-package-incremental https://github.com/LinT-DD/conda.git conda-megatron-b200
cd /ossfs/workspace/conda-megatron-b200-nvcc/megatron-b200-nvcc
cat megatron-b200-nvcc-conda-env.tar.gz.part-* > megatron-b200-nvcc-conda-env.tar.gz
test "$(sha256sum megatron-b200-nvcc-conda-env.tar.gz | cut -d ' ' -f1)" = "$(cut -d ' ' -f1 megatron-b200-nvcc-conda-env.tar.gz.sha256)" && echo OK
```

## 2. 每次重启后恢复环境

```bash
mkdir -p /opt/conda/envs/megatron-b200
tar -xzf /ossfs/workspace/conda-megatron-b200-nvcc/megatron-b200-nvcc/megatron-b200-nvcc-conda-env.tar.gz \
  -C /opt/conda/envs/megatron-b200

/opt/conda/envs/megatron-b200/bin/conda-unpack
conda activate /opt/conda/envs/megatron-b200
```

## 3. 获取 Megatron-LM 修改

本次发布只上传相对官方 Megatron-LM 不同的文本内容。使用时先准备官方 Megatron-LM，再应用发布包里的 patch。

```bash
git clone https://github.com/NVIDIA/Megatron-LM.git
cd Megatron-LM
git apply /path/to/megatron-lm-modeling-moe-v0.1.3.patch
```

如果 patch 应用失败，请确认 Megatron-LM 基线版本与生成 patch 时的版本一致。

## 4. 下载 GLM-4.7-Flash 模型

```bash
pip install -U aistudio-modelhub
modelhub download \
  -mid 33400014 \
  -vid 104200055 \
  -enable-mount \
  -local-path /home/admin/GLM-4.7-Flash
```

## 5. 下载并抽取 Wikipedia 数据

```bash
pip install modelscope datasets
mkdir -p /home/admin/hf-cache /home/admin/wiki-data
export HF_HOME=/home/admin/hf-cache
export HF_DATASETS_CACHE=/home/admin/hf-cache/datasets
export HF_ENDPOINT=https://hf-mirror.com
```

抽取 100k 条文本到 `/home/admin/wiki-data/wiki_text_100k.txt`：

```bash
python - <<'PY'
from datasets import load_dataset

ds = load_dataset(
    "wikimedia/wikipedia",
    "20231101.en",
    split="train",
    streaming=True,
)

out = "/home/admin/wiki-data/wiki_text_100k.txt"
n = 0
with open(out, "w", encoding="utf-8") as f:
    for ex in ds:
        text = ex.get("text", "").strip()
        if not text:
            continue
        f.write(text.replace("\n", " ") + "\n")
        n += 1
        if n >= 100000:
            break

print("saved", n, "docs to", out)
PY
```

## 6. 预处理为 Megatron bin/idx 格式

先把纯文本转成 JSONL：

```bash
python3 - <<'PY'
import json

src = "/home/admin/wiki-data/wiki_text_100k.txt"
dst = "/home/admin/wiki-data/wiki_text_100k.jsonl"

count = 0
with open(src, "r", encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        fout.write(json.dumps({"text": line}, ensure_ascii=False) + "\n")
        count += 1

print(f"Converted {count} lines")
PY
```

再调用 Megatron 预处理脚本：

```bash
python3 /ossfs/workspace/Megatron-LM/tools/preprocess_data.py \
  --input /home/admin/wiki-data/wiki_text_100k.jsonl \
  --output-prefix /home/admin/wiki-data/wiki_text_100k \
  --tokenizer-type HuggingFaceTokenizer \
  --tokenizer-model /home/admin/GLM-4.7-Flash \
  --workers 8 \
  --json-keys text
```
