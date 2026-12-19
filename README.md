# Gaudi2 ×8 DeepSeek-V4.1-Flash-1017 Uncensored FP8 — DeepInfer EP8 Native Replay Deployment & Results

日期：2026-12-17
硬件：8× Intel Gaudi2 HL-225（96 GiB HBM/卡），Gaudi SW 1.24.2-481，Ubuntu 22.04
模型：`DeepSeek-V4.1-Flash-1017-UNCENSORED-FP8`（dealignai uncensored FP8，48 shards，config 同官方 1017）
框架：DeepInfer（Arthurzxy/Gaudi-deepinfer @ `d49eb60`，= wave6 `9cc88f1` 快照）+ 1Cat `e2266e0` native-runtime（bridge/synapse/hcl 补丁）

## 1. 让 EP8 native replay 跑通的关键改动

### 1.1 问题根因
- 作者 `Gaudi-deepinfer` 的 `hpu_native_replay.cpp` 调用 `hcclEp8NativeGraphCreate/Version`（8-rank EP8 collective graph），
  但 1Cat `e2266e0` manifest 的 `hcl.patch` 只实现了 **TP2/TP4** 两套 native phase graph，**没有 Ep8 API**。
- 作者的 Wave 8 native-runtime（`/home/user/work/native-runtime/build-hcl/lib/libhcl.so`, 16591256 B, sha256 `6af40ca1…7968050`）
  未公开发布（GitHub 无 release/tar/LFS，全盘扫描无 Ep8 符号）。

### 1.2 我们做的修补（HCL 源码 + shim）
1. `all_reduce.cpp` `ar_createTp4NativePhaseGraph`：
   - gate `commSize != 4` → 允许 4..8；`/4` → `/commSize`（3 处参数化）
   - **8-rank RS recv 不加 rank 偏移**（DeepInfer Ep8 的 recv 是每 rank `count/8` buffer；1Cat Tp4 约定为满尺寸 recv）
2. `hccl.cpp` `hcclTp4NativeGraphCreate`：commSize 4|8、scaleup==commSize、`count%8`、dtype bf16|fp32|uint8|int32、count 无上限
3. `hpu_native_replay.cpp` shim v3：`hcclEp8NativeGraphCreate` → `hcclTp4NativeGraphCreate`，
   phase 0/1/2 直传，phase2 (AllGather) redop 归一化 `OpNone → Sum`；`hcclEp8NativeGraphVersion() → 1`
4. `hcl_collective_routines.cpp` `replayNativeBatch`：`ranks == 2 || ranks == 4` → 允许 8；phase 契约 `ranks >= 4` 时 0..2
5. `context_manager.cpp`：`getCommSize() == 4` → `>= 4`（DW_REMOTE_RANK 更新）
6. Synapse 源码（6de1f66）：补打 `synapse-bounded-reindex.patch` + `synapse-program-window.patch` 重编 libSynapse
   （`tpc-fuser-state.patch` 与我们源码的 tpc_fuser.cpp 已是等价参数化版，跳过）

### 1.3 验证工具
- 作者 `check_ep8_native_hccl.py`（20 s 级 8 卡 EP8 正确性验证）：
  - RS bf16/fp32（M=6/48/96）与 AG bf16/uint8/int32（M=6..768）bit_exact=true ✓
  - 需 `HCL_IMB_SIZE=33554432`（M≥384 时 perRank 字节 > 1MB 触发 processRsPrim VERIFY；模型内不会触发）
  - RS M=384/768 bit_exact=false 残留（大 count 未排查，不影响模型）

## 2. Decode 实测（社区参数：distinct128, NEXTN=5/3, DSPARK=1, PDF_SAMPLING=1, T=1.0/top_p=0.95, ROUNDS=3, MAX_TOKENS=128, PT=128）

| Stage | config | result | decode p50 | decode p90 | decode tok/s | output tok/s | tok/step | accept | stalls | peak HBM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 | NEXTN=5 | PASS | 46.8 ms | 47.7 ms | 51.50 | 18.95 | 2.39 | 0.295 | 0 | 55.4 GiB |
| C8 | NEXTN=5 | PASS | 78.4 ms | 79.7 ms | 205.74 | 83.04 | 2.43 | 0.298 | 0 | 58.2 GiB |
| C64 | NEXTN=3 + ONLY_BUCKETS=32 + DFLASH_ONLY_BUCKETS=8 + KV_BUCKETS=512 | PASS | 107.6 ms | 109.6 ms | 883.69 | 572.99 | 2.14 | 0.390 | 0 | 66.2 GiB |
| C128 | NEXTN=3 | **FAIL** | — | — | — | — | — | — | — | — |

- C64 若不收窄桶：8 rank 全部 target sampling + DFlash 图捕获失败 fallback eager（80 条 warning）→ p50 400.1 ms / 195 tok/s；
  用 `DEEPINFER_HPU_ONLY_BUCKETS` / `DEEPINFER_HPU_DFLASH_ONLY_BUCKETS` 收窄后 0 fallback（作者 wave7 文档的 SCAL 128 MiB
  `hbm_shared` 元数据池耗尽规避法）。
- C128 失败：`warm_up_model → capture_model` 阶段 eager 预执行 `moe.py:311 gate_forward torch.where(force_random...)`
  触发 Synapse `synGraphCompile: Invalid Node Params! Node name: 5/concat/1003`（synStatus 26）。
  已试：ONLY=64/96、NEXTN=2(桶48)/NEXTN=1(桶32)、KV_BUCKETS=256、`PAGED_DEDUP_MLA=0` 均同错；
  `NATIVE_REPLAY=0` 也复现 → 是 env_native 旧 Synapse（6de1f66 2024 快照）编译问题，与 EP8 shim 无关。
  c64（max_num_seqs=8，桶32）能过；c128（max_num_seqs=16，桶32/48/64）失败——两者批次大小相同但 max_num_seqs 不同。

### 对比社区 wave6（原版 1017 权重，作者实测）

| Stage | 我们 p50 | wave6 p50 | 我们 decode tok/s | wave6 窗口 tok/s | wave6 稳态 tok/s |
|---|---:|---:|---:|---:|---:|
| C1 | 46.8 | 36.9 | 51.50 | 85.61 | 84.6 |
| C8 | 78.4 | 54.4 | 205.74 | 396.56 | 498.5 |
| C64 | 107.6 | 93.0 | 883.69 | 1011.06 | 1610.3 |
| C128 | — | 122.7 | — | 1476.63 | 2076–2121 |

主要差距：① 我们为 uncensored 权重（accept 0.295–0.390 vs 社区 0.453–0.505 → tok/step 低 8–28%）；
② 每步固定开销 p50 高 16–44%（疑似作者 Wave8 私有 native-runtime 优化 + 我们 ep8 走 Tp4 参数化路径的额外开销）。

### Prefill（早先 stock env 实测，未按 wave6 配方重调）
16K×8 10,790 tok/s（wave6 13,482）；32K×1 4,224（9,960）；128K×1 3,741（9,623）。

## 3. 复现命令要点

```bash
# 社区参数（README "Run optimized benchmarks"）
COMMON="USE_ENV_NATIVE=1 DEEPINFER_HPU_EXACT=0 DEEPINFER_HPU_TPC=1 DSPARK=1 PDF_SAMPLING=1 \
PROMPT_SOURCE=distinct128 PROMPT_TOKENS=128 MAX_TOKENS=128 ROUNDS=3 KEEP_GOING=1"
env $COMMON LOG_DIR=/data/tmp/di-bench RUN_ID=natdec NEXTN=5 \
  bash tools/gaudi/run_bench_engine.sh $CKPT c1 c8
# c64（收紧桶）
DEEPINFER_HPU_ONLY_BUCKETS=32 DEEPINFER_HPU_DFLASH_ONLY_BUCKETS=8 DEEPINFER_HPU_KV_BUCKETS=512 \
env $COMMON LOG_DIR=/data/tmp/di-bench RUN_ID=natdec2r NEXTN=3 \
  bash tools/gaudi/run_bench_engine.sh $CKPT c64
```

## 4. 参考（社区地址）
- 基线：https://github.com/Arthurzxy/Gaudi-deepinfer （单提交 d49eb60 = wave6 9cc88f1）
- 活跃开发 fork：https://github.com/QPQI-GHZ/DeepInfer （branches wave8-kernels / wave9-decode / wave10-correct-fast / wave11-correct-fast）
- 讨论（已留言索取 Wave8 runtime）：https://github.com/deepseek-ai/DeepInfer/discussions/401
- 1Cat native-runtime：https://github.com/1CatAI/1Cat-vLLM-Gaudi （tools/communication/patches/native-runtime/）
- 其他 Gaudi2 方案：haohervchb/Gaudi2-dsv41（4 卡 Direct-SCAL C++20，C1 124–176 tok/s，prefill 12.5k@16K）、abotsis/wright、JChen-318/GaudiInfer、tracycam/GaudiRT
- 1214 社区方案（NVIDIA DGX Spark 等）：MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks、knapcio/ds41-fast 等


---

## 2026-12-19 update

See [2026-12-19-optimization-report.md](2026-12-19-optimization-report.md) (Chinese): C128 first PASS (1171.8 tok/s), 1017 vs 1214 dealignai/OpenUncensored decode results, 1M-context wright benchmarking (DSpark-3 + FP8 KV), prefill tuning and next-step plan.
