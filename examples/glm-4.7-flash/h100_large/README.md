# GLM-4.7-Flash H100 Large Benchmarks

This folder contains longer 8-H100 runs for checking whether planner optimizations become more visible at larger runtime scale.

Compared with the short H100 scripts, these runs keep the same model shape but increase the number of training samples/iterations and save full logs.

## Commands

Run no-replication baseline:

```bash
bash examples/glm-4.7-flash/h100_large/test_0_no_replication_large.sh
```

Run expert-replication-only baseline:

```bash
bash examples/glm-4.7-flash/h100_large/test_1_replication_only_large.sh
```

Run load-only baseline:

```bash
bash examples/glm-4.7-flash/h100_large/test_2_load_only_large.sh
```

Run optimized comm+load:

```bash
bash examples/glm-4.7-flash/h100_large/test_3_comm_load_params_v1_large.sh
```

Run all four sequentially:

```bash
bash examples/glm-4.7-flash/h100_large/run_compare_large.sh
```

## Defaults

- GPUs: `NPUS_PER_NODE=8`
- Sequence length: `SEQ_LENGTH=2048`
- Global batch size: `GLOBAL_BATCH_SIZE=8`
- Train samples: `TRAIN_SAMPLES=1600`
- Expected iterations: `TRAIN_SAMPLES / GLOBAL_BATCH_SIZE = 200`
- Log interval: `LOG_INTERVAL=1`

Override any setting with environment variables, for example:

```bash
TRAIN_SAMPLES=3200 MASTER_PORT=29621 bash examples/glm-4.7-flash/h100_large/test_3_comm_load_params_v1_large.sh
```

## Suggested Analysis

Ignore warmup and compare stable iterations, for example `iter >= 100`:

```bash
python - <<'PY'
import re, statistics, sys
for path in sys.argv[1:]:
    vals=[]
    for line in open(path, errors='ignore'):
        m=re.search(r'iteration\s+(\d+)/\s+\d+.*elapsed time per iteration \(ms\): ([0-9.]+)', line)
        if m:
            it=int(m.group(1)); ms=float(m.group(2))
            if it >= 100:
                vals.append(ms)
    if vals:
        vals=sorted(vals)
        p90=vals[int(0.9*(len(vals)-1))]
        print(path, 'n=', len(vals), 'median=', statistics.median(vals), 'p90=', p90)
PY examples/glm-4.7-flash/h100_large/log/*.log
```
