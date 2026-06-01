# modeling_moe v0.1.3

本发布只包含相对官方 Megatron-LM 不同的文本内容，不包含完整 Megatron-LM 源码。

## 文件说明

- `megatron-lm-modeling-moe-v0.1.3.patch`: Megatron-LM 代码和脚本差异，可用 `git apply` 应用到官方 Megatron-LM。
- `b200-readme.md`: B200 环境、模型、数据和预处理使用说明。
- `moe_dispatch_optimization.md`: MoE token 执行位置优化方案文档。

## 使用方式

```bash
git clone https://github.com/NVIDIA/Megatron-LM.git
cd Megatron-LM
git apply /path/to/megatron-lm-modeling-moe-v0.1.3.patch
```

更多 B200 环境准备和数据预处理步骤见 `b200-readme.md`。
