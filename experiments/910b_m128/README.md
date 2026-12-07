# 910B 单卡 M128 KV 回填复现

用同一组 6 个 131072-token 请求比较整批 decode 和 3+3 decode。模型为 61 层 DeepSeek V3.2 shape-demo，使用 BF16 dummy 权重。两种调度都执行 prefill，在 CPU 锁页内存中保存历史 KV。每个请求在 HBM 中为注意力保留 8192 个 hot 槽和 2048 个 refill 槽，Indexer K 另按全长保存。M128 模板每层每请求指定 128 个 miss，用于测量真实 CPU 到 NPU 回填路径。该实验的验收目标是搬运与同步流程，生成质量需要另行验证。

## 离线准备

源环境为 aarch64、openEuler 24.03 LTS-SP2、Python 3.11.6、CANN 9.0.0、ATB 9.0.0、torch 和 torch_npu 2.9.0、vLLM 和 vLLM-Ascend 0.18.0、transformers 4.57.6。目标机需要一张可用的 910B，能访问兼容的驱动和 CANN 开发头文件。源机本次运行仅 CPU 历史 KV 即分配约 51.47 GiB 锁页内存，需额外预留服务内存。默认 profiler 在源机产生约 504 MiB trace。

1. 把本分支的仓库文件带到目标机，保留根目录的 `model/`。实验子目录内的 tokenizer 文件通过相对链接复用仓库已有的 tokenizer。
2. 预装上述基础运行栈、C++17 的 g++ 和 pybind11 3.0.1。在兼容的联网 aarch64/Python 3.11 环境准备好 `triton-ascend==3.2.0` 的 wheel，例如运行下面第一行，再把 wheelhouse 一并带入目标机。
3. 在目标机执行第二组命令。`setup.sh` 把 Triton 安装到实验自己的 `deps/`，应用源实验的 CANN 头文件兼容修改，并从 `graph_loader.cpp` 编译本机的 `m128_loader.so`。构建、启动和请求均可在目标机离线完成。

```bash
python3 -m pip download --only-binary=:all: --no-deps -d wheelhouse triton-ascend==3.2.0
```

```bash
cd experiments/910b_m128
PIP_NO_INDEX=1 PIP_FIND_LINKS=/absolute/path/to/wheelhouse bash setup.sh
```

## 运行整批 6 和 3+3

在上述实验子目录运行。使用空闲的本机端口 8068，并为每次运行指定新的输出目录名。必须显式指定本地模型路径，原版启动脚本的默认值是源环境路径。

```bash
export DSV32_MODEL_PATH="$PWD/model"
export DSV32_DEMO_CONTEXT=131072 DSV32_MAX_NUM_SEQS=6
export HF_HUB_OFFLINE=1
OUTPUT=128 PROFILE=1 python3 run.py run_128k_b6
python3 analyze.py run_128k_b6
python3 trace_analysis.py run_128k_b6
```

一次启动会捕获整批和拆分两张图。`measure.py` 在同一批请求上交替执行两种模式并采集 trace。`analyze.py` 校验 61 层、请求数、图键、回填描述符计数及 attention 参考结果，输出 `summary.json`。`trace_analysis.py` 从两种模式的设备 trace 提取等待和 SFA 时间，输出 `device_summary.json` 和 `device_layers.csv`。

## 对应源码

| 环节 | 入口 |
|---|---|
| vLLM 插件注册、图捕获和调度 | `dsv32_demo-0.1.dist-info/entry_points.txt`、`demo_patch.py`、`split_ratio.py`、`capacity_metadata.py` |
| 整批与拆分的 Indexer、搬运提交、事件等待、SFA | `dual_batch.py` |
| CPU 历史缓存、HBM 槽位、Planner 与 GraphLoader 的连接 | `hot_io.py` |
| M128 模板、索引重写、回填规划及 promotion | `hot8k_benchmark.py`、`npu_hot8k_selection.py`、`npu_hot8k_plan.py`、`npu_hot8k_promote.py` |
| 后台加载线程、异步 H2D、逐层完成事件 | `graph_loader.cpp` |
| 启动、请求、交替测量和结果分析 | `launch.sh`、`run.py`、`e2e_client.py`、`measure.py`、`analyze.py`、`trace_analysis.py` |
