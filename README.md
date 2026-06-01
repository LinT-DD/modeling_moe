# modeling_moe v0.1.3

这一版本的不同是 `test_2_load_only` 使用原论文的方法和求解器。

本发布包含相对官方 Megatron-LM 不同的文件，不包含完整 Megatron-LM 源码。

## 文件说明

- `megatron/`: 修改过的 Megatron-LM 源码文件。
- `tools/`: 修改过的检查工具。
- `examples/`: 新增或修改过的 B200、H100、GLM 和 Mixtral 运行脚本。
- `test_*.sh`: 顶层测试脚本。
- `b200-readme.md`: B200 环境、模型、数据和预处理使用说明。
- `paper/moe_dispatch_optimization.md`: MoE token 执行位置优化方案文档。
- `megatron-lm-modeling-moe-v0.1.3.patch`: 同一批改动的 patch，方便直接应用到官方 Megatron-LM。

## 使用方式一：直接覆盖差异文件

```bash
git clone https://github.com/NVIDIA/Megatron-LM.git
cd Megatron-LM
cp -r /path/to/modeling_moe_v0.1.3/megatron .
cp -r /path/to/modeling_moe_v0.1.3/tools .
cp -r /path/to/modeling_moe_v0.1.3/examples .
cp /path/to/modeling_moe_v0.1.3/test_*.sh .
```

## 使用方式二：应用 patch

```bash
git clone https://github.com/NVIDIA/Megatron-LM.git
cd Megatron-LM
git apply /path/to/modeling_moe_v0.1.3/megatron-lm-modeling-moe-v0.1.3.patch
```

更多 B200 环境准备和数据预处理步骤见 `b200-readme.md`。
