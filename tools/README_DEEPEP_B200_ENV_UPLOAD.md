# DeepEP B200 Conda Hook Upload

Copy `setup_megatron_b200_deepep_env.sh` to the B200 server and run:

```bash
conda activate megatron-b200
bash setup_megatron_b200_deepep_env.sh /opt/conda/envs/megatron-b200
conda deactivate
conda activate megatron-b200
```

Verify:

```bash
echo $CUDA_HOME
which nvcc
nvcc --list-gpu-arch | grep compute_100
echo $TORCH_CUDA_ARCH_LIST
```

Expected:

```text
/opt/conda/envs/megatron-b200
/opt/conda/envs/megatron-b200/bin/nvcc
compute_100
10.0
```

This only installs conda activation hooks. It does not install or build DeepEP itself.
