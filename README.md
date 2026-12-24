# Gaudi2 ×8 DeepSeek-V4.1-Flash-1214 / 1017 Uncensored — 部署与优化结果

更新日期：2026-12-19  
硬件：8× Intel Gaudi2 HL-225（96 GiB HBM/卡），Gaudi SW 1.24.2-481，Ubuntu 22.04  
框架：DeepInfer（`Arthurzxy/Gaudi-deepinfer` @ `d49eb60`，= wave6 `9cc88f1` 快照）+ 1Cat `e2266e0` native-runtime（含 EP8 native replay 修补）+ wright 0.3.x（1M 上下文）

**当前推荐模型：`DeepSeek-V4.1-Flash-1214-UNCENSORED`（Lyber AI × DealignAI，48 shards，去审查最彻底）**  
来源：`/mnt/data14t/models/DeepSeek-V4.1-Flash-1214-UNCENSORED`（与 1017 同 config/tokenizer；对比过 OpenUncensored 1214，dealignai 更快且拒绝更少）

> 完整的 12-18/19 优化对比、修复细节与下一步计划见 [2026-12-19-optimization-report.md](2026-12-19-optimization-report.md)。

---

## 1. 最新性能摘要（2026-12-19，1214 dealignai）

### 1.1 Decode（短上下文，distinct128，prompt 128 / gen 128，ROUNDS=3）

| 模型 / 配置 | C1 | C8 | C64 | C128 |
|---|---|---|---|---|
| **1214 dealignai DeepInfer**（C1 `NEXTN=5 ONLY=1,6 DFLASH=1`；C64 `NEXTN=3 ONLY=32 DFLASH=8`；C128 `NEXTN=3 ONLY=64 DFLASH=16 MBT=1024 JOINT_PLAN=0`） | p50 **43.5 ms** / **55.19 tok/s** / accept 0.300 | p50 59.9 ms / **272.0 tok/s** / accept 0.310 | p50 **104.8 ms** / **923.2 tok/s** / accept **0.395** | p50 **145.8 ms** / 窗口 **1171.8 tok/s** / accept 0.290 / stalls 0 |
| 1214 OpenUncensored DeepInfer 同配置 | 45.3 ms / 53.86 | — | 110.6 ms / 860.2 | — |
| 1017 dealignai DeepInfer 同配置 | 43.5 ms / 53.66 | — | 104.9 ms / 937.1 / accept 0.375 | — |
| **1214 dealignai wright**（`--spec-draft-n-max 3 -ctk fp8 -ctv fp8`） | 短上下文 **248.8 tok/s**（2.2×） | 423.5 tok/s | 711–726 tok/s | — |
| 社区 wave6（参考） | 84.6（p50 36.9 ms） | 498.5 稳态 | 窗口 1011 / 稳态 1610 | 窗口 1477 / 稳态 2076–2121 |
| 社区 wave11（参考，`56b1d2c`） | 88.4 | — | 961 / 885 | — |

结论：**C1/C8 低并发用 wright 最快；C64/C128 高并发用 DeepInfer（NEXTN=3 + ZOS=0）最快**。  
统一底座：`LD_PRELOAD=libeager_concat_cache_key.so` + `hpu_n256_fast` + 重编 `libhcl.so` + `DEEPINFER_HPU_KV_BUCKETS=512` + `DEEPINFER_HPU_KV_BUCKETS_STRICT=1`。

### 1.2 1M 上下文（wright，`--ctx-size 1048576 --parallel 64 --spec-draft-n-max 3 -ctk fp8 -ctv fp8`）

| 场景（1214 dealignai） | 结果 |
|---|---|
| 冷 1M prefill（1,000,024 tok，0 cache） | 253.96 s / **3,938 tok/s** |
| 1M C1（共享 1M 前缀命中，128 out） | 3.47 s / **36.9 tok/s**（基线 27.1，+36%） |
| 1M C8 | 14.33 s / **71.5 tok/s**（8.94/流） |
| 1M C64 | 106.32 s / **77.0 tok/s**（p50 53.73 s，1.20/流）；1017 基线 77.7、1214 基线 80.1 |
| wright prefill 矩阵 | 8K 5,659 / 16K 6,661 / 32K 7,261 / 64K 7,238 / 128K 6,806 / 16K×8 6,969 tok/s |

说明：DSpark 投机只在 batch ≤2 生效，因此 1M C1 提速明显、C64 基本不变；1M C64 瓶颈是每步 64 行 × 1M KV 注意力约 0.83 s。  
DeepInfer >128K prefill 当前会卡 `No progress error`（Synapse 720s watchdog），故 1M 由 wright 承担。

### 1.3 Prefill（DeepInfer，1214 dealignai）

| 档位 | 我们最好 | wave6 | wave11 |
|---|---:|---:|---:|
| 32K×1 | p32k1 4.773 s / 墙钟 4.978 s / 6,650 tok/s（`ROW_CHUNK=16384 + CHUNK=8192`） | 3.29 s / 9,960 | 2.947 s / 11,120 |
| 16K | p16k per-rank prefill 7.515 s、墙钟 14.57 s（MBT=16384 + dq 分块补丁） | 9.72 s（×8） | 4.71 s（×8，27,832 tok/s） |
| 128K×1 | wright 18.81 s（6,806 tok/s）；DeepInfer 23.74 s（5,522 tok/s） | 13.62 s / 9,623 | 12.40 s / 10,573 |

其他调参：默认 bmm + `PREFILL_COLLECTIVE_CHUNK=4096` = 4.969 s；`CHUNK=16384 + MLA_TILE=2048` = 4.923 s；`MLA_MODE=mme + MAX_KV=1048576` = 5.607 s（更慢）；`DEEPINFER_ENFORCE_EAGER=1` 反而变慢（7.27 s）。  
Prefill 仍落后 wave6/wave11 约 1.45–1.9×，下一步移植 wave11 的 `PACKED_MOE / MULTI_EXPERT_BATCH / FUSED_NORM_QUANT / COMPILED_MQA / COMPILED_ROUTE_SORT` 等新算子。

### 1.4 无审查性（1214）

- **1214 dealignai / Lyber AI**：weight-level release（无 fine-tune/LoRA）；HarmBench-240 strict high 97.92%（235/240）、max 96.25%；MMLU 87.39（base 87.65）、GSM8K 97.42；1M 上下文 agentic 实测通过。
- **1214 OpenUncensored**：100 条有害 prompt 双裁判，完整回答 87–88/100，拒绝率 4–8/100；MMLU 83.0。

---

## 2. 2026-12-18/19 新增修复（1214 / C128 / 1M 可用）

1. **构建缺失的 `hpu_n256_fast` 扩展**（`DeepInfer/deepinfer/csrc/hpu_n256_fast/deepinfer_hpu_n256_fast*.so`），并在 `expert_n256.py` 加 `DEEPINFER_HPU_N256_FIXED48_EAGER=0`。
2. **移植 QPQI wave11 `force_random` 守卫**（`moe.py` + `model_runner.py`）：decode/小批量 prefill 走 TPC router 快路径。
3. **`libeager_concat_cache_key.so` LD_PRELOAD adapter**：补 stock frontend 缺失的 `aten::cat` axis cache-key 补丁，修 C128 `synGraphCompile: Invalid Node Params! concat`。
4. **HCL `replayNativeCapture` 支持 ranks≥4**（`hcl_collective_routines.cpp`，走 `prepareNativeBatch + replayNativeBatch`），重编 `libhcl.so`。
5. **KV 桶收窄严格化**：`DEEPINFER_HPU_KV_BUCKETS_STRICT=1`，不再自动追加 `max_model_len`。
6. **`attn.py` dynamic_quant 98304 行分块**：支持 `MAX_BATCHED_TOKENS=16384`（8×16384 行超 TPC 上限）。
7. **Recipe 缓存迁到数据盘**：`/tmp/hpu_recipe_cache` → `/data/tmp/hpu_recipe_cache`（nvme2 SOLIDIGM PCIe4）。
8. **C128 JointPlan OOM**：C128 用 `DEEPINFER_HPU_JOINT_PLAN=0 + MAX_BATCHED_TOKENS=1024`；C64 保持 `JOINT_PLAN=1`。

---

## 3. EP8 native replay 底座改动（12-17 完成，1214 同样适用）

### 3.1 问题根因
- `hpu_native_replay.cpp` 调用 `hcclEp8NativeGraphCreate/Version`（8-rank EP8 collective graph），但 1Cat `e2266e0` manifest 的 `hcl.patch` 只实现了 **TP2/TP4** native phase graph，**没有 Ep8 API**。
- 作者的 Wave 8 native-runtime（`libhcl.so`, 16591256 B, sha256 `6af40ca1…7968050`）未公开发布。

### 3.2 修补（HCL 源码 + shim）
1. `all_reduce.cpp` `ar_createTp4NativePhaseGraph`：gate `commSize != 4` → 允许 4..8；`/4` → `/commSize`；8-rank RS recv 不加 rank 偏移。
2. `hccl.cpp` `hcclTp4NativeGraphCreate`：commSize 4|8、scaleup==commSize、`count%8`、dtype bf16|fp32|uint8|int32、count 无上限。
3. `hpu_native_replay.cpp` shim v3：`hcclEp8NativeGraphCreate` → `hcclTp4NativeGraphCreate`，phase 0/1/2 直传，phase2 AllGather redop `OpNone → Sum`；`hcclEp8NativeGraphVersion() → 1`。
4. `hcl_collective_routines.cpp`：`replayNativeBatch` / `replayNativeCapture` 支持 ranks≥4（0..2 phase）。
5. `context_manager.cpp`：`getCommSize() == 4` → `>= 4`。
6. Synapse（6de1f66）：`synapse-bounded-reindex.patch` + `synapse-program-window.patch` 重编 libSynapse。

验证：`check_ep8_native_hccl.py` RS bf16/fp32 与 AG bf16/uint8/int32 bit_exact=true（大 count M=384/768 有线外残留，不影响模型）；需 `HCL_IMB_SIZE=33554432`。

---

## 4. 关键复现命令

```bash
# DeepInfer decode（C1 例；C64: ONLY=32 DFLASH=8 NEXTN=3；C128: ONLY=64 DFLASH=16 NEXTN=3 MBT=1024 JOINT_PLAN=0）
source ~/habanalabs-venv/bin/activate; cd ~/Gaudi-deepinfer
. tools/gaudi/env_native.sh
export LD_PRELOAD=/data/tmp/eager_concat_adapter/libeager_concat_cache_key.so:${LD_PRELOAD}
export DEEPINFER_HPU_KV_BUCKETS=512 DEEPINFER_HPU_KV_BUCKETS_STRICT=1
export DEEPINFER_HPU_ONLY_BUCKETS=1,6 DEEPINFER_HPU_DFLASH_ONLY_BUCKETS=1
CKPT=/mnt/data14t/models/DeepSeek-V4.1-Flash-1214-UNCENSORED
COMMON="USE_ENV_NATIVE=1 DEEPINFER_HPU_EXACT=0 DEEPINFER_HPU_TPC=1 DSPARK=1 PDF_SAMPLING=1 PROMPT_SOURCE=distinct128 PROMPT_TOKENS=128 MAX_TOKENS=128 ROUNDS=3 KEEP_GOING=1"
env $COMMON LOG_DIR=/data/tmp/di-bench RUN_ID=1214_c1 NEXTN=5 bash tools/gaudi/run_bench_engine.sh $CKPT c1

# DeepInfer prefill（p32k1 最佳）
USE_ENV_NATIVE=0 ALLOW_EAGER_PIPELINE=1 DEEPINFER_HPU_EXACT=0 DEEPINFER_HPU_TPC=1 DEEPINFER_HPU_NATIVE_REPLAY=0 \
DEEPINFER_HPU_PREFILL_SEQ_SPLIT=1 DEEPINFER_HPU_N256_PREFILL_FAST=1 \
DEEPINFER_HPU_PREFILL_COLLECTIVE_CHUNK=8192 DEEPINFER_HPU_N256_PREFILL_ROW_CHUNK=16384 \
NEXTN=0 PROMPT_SOURCE=realistic MAX_TOKENS=1 ROUNDS=3 \
LOG_DIR=/data/tmp/di-bench RUN_ID=prefill_p32k1 bash tools/gaudi/run_bench_engine.sh $CKPT p32k1

# wright 1214 dealignai（1M 上下文 + DSpark-3 + FP8 KV）
cd /home/ubuntu/wright
./.venv/bin/wright --step-transport native --host 0.0.0.0 --port 18099 \
  --ctx-size 1048576 --parallel 64 --spec-draft-n-max 3 -ctk fp8 -ctv fp8 \
  -m /mnt/data14t/models/DeepSeek-V4.1-Flash-1214-UNCENSORED
```

模型路径：
- 1214 dealignai（推荐）：`/mnt/data14t/models/DeepSeek-V4.1-Flash-1214-UNCENSORED`
- 1214 OpenUncensored：`/mnt/data14t/models/DeepSeek-V4.1-Flash-1214-Uncensored`
- 1017 dealignai：`/data/models/DeepSeek-V4.1-Flash-1017-UNCENSORED-FP8`

---

## 5. 参考（社区地址）

- 基线：https://github.com/Arthurzxy/Gaudi-deepinfer （`d49eb60` = wave6 `9cc88f1`）
- 活跃开发 fork：https://github.com/QPQI-GHZ/DeepInfer （wave8-kernels / wave9-decode / wave10-correct-fast / wave11-correct-fast）
- 讨论：https://github.com/deepseek-ai/DeepInfer/discussions/401
- 1Cat native-runtime：https://github.com/1CatAI/1Cat-vLLM-Gaudi
- 其他 Gaudi2 方案：haohervchb/Gaudi2-dsv41、abotsis/wright、thediymaker/gaudi-cookbook、JChen-318/GaudiInfer、tracycam/GaudiRT
- 1214 模型：Lyber AI × DealignAI `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED`；OpenUncensored 版

---

## 6. 变更记录

- **2026-12-19**：主推模型切换为 1214 dealignai；C128 首次跑通（1171.8 tok/s）；新增 C1/C8/C64/C128、1M 上下文（wright + DSpark-3 + FP8 KV）、prefill 调参结果；补充 `hpu_n256_fast`、eager concat adapter、HCL ranks≥4 replay、KV 桶 strict 等修复；详见 [2026-12-19-optimization-report.md](2026-12-19-optimization-report.md)。
- **2026-12-17**：EP8 native replay 跑通（HCL Ep8 API shim + 重编 libhcl/libSynapse），1017 dealignai FP8 首次 C1/C8/C64 基准。

---

## 2026-12-21 更新：8×Gaudi2 g2m_server 优化与 1Cat-vLLM-Gaudi 复刻

- 详细总结：`AI-memory-Gaudi2-1CatRT-20261221.md`；主报告：`1CatAI-DeepSeek-API-repro-20261220.md`
- 对标：1CatAI 现网（api.1catai.com，Gaudi2 后端）+ LynxLab 8×Gaudi2 截图（Prefill 峰值 63.8K、单人 290–563、C64 5,263–8,928、C256 9,660/14,612、百万 32 并发 3,007、检索 904/904、缓存 96.27%）。
- 41 机 g2m_server（DeepSeek-V4.1-Flash-1214-UNCENSORED，DP8×EP8）最优：

| 指标 | 1Cat 现网实测 | LynxLab 截图 | 41 g2m 最优 |
|---|---:|---:|---:|
| 单流 decode/E2E | 271 wall / 354 网关 / 337–420 分段 | 290–563 | 254–256 tok/s |
| Prefill 单流 | 20.4K（23K）/ 35.3K（50K） | 63.8K 峰值 | 27.7K（单路 128K）；16×48K 并发峰值 47.3K |
| 并发 Prefill 聚合 | 未测 | 63.8K | 32×12K 12.4K（串行 slice） |
| C64 | 未测 | 5,263–8,928 | 满载 8,223 / E2E 7,743 |
| C128 | 未测 | 截图无 C128 | 满载 9,472 / E2E 8,944（热共享规则）；英文写作稳态 4,744 / E2E 4,097 |
| C256 | 未测 | 9,660 / 峰值 14,612 | 未测（DP8×EP8 128 槽上限） |
| 百万 32 并发 | 支持 1M（冷守卫 200K） | 3,007 | C32 E2E 1,128 / 满载 2,194；C64 E2E 1,279 / 满载 2,629 |
| 128K×128 长上下文 | 未压测 | 1M 上下文 | 共享检索 TTFT p50 37.3s / p95 65.1s（tail 优化）；写作 128 路活跃 ~392 tok/s |
| 检索 / 缓存 | 100% / prefix cache 生效 | 904/904 / 96.27% | 384/384（100%）/ 99.2–99.99% |

- Prefill 四模式（`G2M_PF_MACRO_T`/`G2M_CHUNKED_PREFILL_SLICE`/`G2M_PREFILL_SHARE_PCT`）零收益；EP8TRACE：486 次 `CMD_PREFILL_SLICE` 零重叠（busy 88.0/103.97s，util 84.7%），`CMD_PREFILL_DP` 0 次 → 并发聚合低的根因是预填严格串行。
- DP wave：`dp_pf_max_len=131072` 后 DP 命令 0→17，但 wave 单命令 6.1s/96K tok 且阻塞 decode（T2 7,292 < base 12,447）；`sram_pf_ok` 去 `!dp_mode` 补丁在本配置（world==8 → `use_hbm_fp8_moe_=true、use_sram_fp8_moe_=false`）为无操作；真门是 `hbm_pf_ok`（DP8 下 `is_dp2_tp4()=false`，fast_pf128 本就真），慢在 `run_prefill_chunk(use_dp=true)` 全局分支。仪器化探针 `pfprobe-zfYT9n` 待跑。
- 百万共享合成文档：Bridge 精确起点版 C64 E2E 1,278.8 / 满载 2,629（两轮均值），C32 E2E 1,128 / 满载 2,194；首字 p50/p95 C64 22.46/40.25s、C32 13.21/22.56s。C128@1M 需每 rank 16 槽（当前 1M 仅 8 槽/rank → C64 上限）。
- B 线 1Cat-vLLM-Gaudi（4×Gaudi2 TP4×PP1，容器 `dsv41-1cat-repro`，:18552）：12-21 重启要点——`settings.json` 带 `VLLM_HPU_DSV41_DSPARK=1` 会走 unique 加载，addon manifest（schema 1）与 `prepare_native_libraries` 的完整 unique manifest 同名冲突；正解用 `baseline.json`（无 DSPARK，含 WOA_OUTPUT_ROUNDTRIP=0 + PREFILL_OUTPUT_PROJECTION=0 绕 NaN）+ `--v2 --enable-prefix-caching`；启动 ~28min。12-21 4 卡实测：T1 128K 5,190 tok/s，T2 32×12K 986 tok/s；12-20 16K 验收 prefill 1,519 tok/s / decode 473 tok/s。
- 1CatRT（V100 SM70，非 Gaudi2）完整部署参数见 `catrt1bed/docs/sm70_deployment_guide.md` 与 `crates/onecat-cli/src/cli_args.rs`：`onecat serve --model … --pack-dir … --tp 4 --pp 4 --pp-stage 0 --pp-master …:29500 --kv-codec int8`；`onecat engram` 生成 Engram 侧车；DSpark5 目录或 `ONECAT_DSPARK_DIR`；2.0.1 新增 PP2×TP8。

---

## 2026-12-22 更新：g2m 1M 三档最终状态（暂停让卡，HBM 已释放）

- 41 机 8×Gaudi2 已全部释放至 768 MiB 基线（无 g2m/vLLM/测试进程）；剩余 comfy lanes 仍停。
- 最终最佳二进制 `17310a8d`（relfix + #002 + bridge + admit(take=2/对齐宏块) + O(NlogN) BPE+thread_local 词缓存 + overlap-pf256 尾块）：
  - 1M C32：E2E 1,161.2 / 稳态 2,209.8，ttft 11.73/20.24s
  - 1M C64：E2E 1,260.5 / 稳态 2,650.4，ttft 23.33/41.87s
  - **1M C128：E2E 1,300.4 / 稳态 2,832.2，ttft 46.52/89.85s，128/128，共同输出 37.5s（37/37 整秒、7/7 5s 窗口）**
- 详细：`AI-memory-Gaudi2-1CatRT-20261222.md`；主报告 `1CatAI-DeepSeek-API-repro-20261220.md`（§8.5）。


---

## 2026-12-24 更新：g2m 朋友测试全部完成 — 最终最快 `build_t10`

- 最终二进制：`build_t10/runtime/g2m`（sha256 `ffa32673…`，gate passed、agents 2/2·8/8·16/16）；朋友测试已于 12-24 07:45 结束，41 机 8 卡空闲（768 MiB 基线）。
- 1M C32：E2E 2,508.0 / 稳态 3,020.3（t10h）；2,503.4 / 2,997.2（t10c）；probe30 arm 上限 2,580.9 / 3,127.0
- 1M C64：2,484.8 / 3,011.6（t10c）；稳态 3,025.4（t10h）
- 1M C128：2,728.4 / 3,320.8（t10c）；稳态 3,323.7（t10b）；p50/p95 11.13 / 11.35s（t10p）
- 相对旧 best `17310a8d`：C32 E2E +116% / 稳态 +37%；C64 +97% / +14%；C128 +110% / +17%
- 对 1Cat 截图：C32 稳态 +0.4%～+4%，C128 稳态 +10.5%，C128 E2E −9.3%，C32 E2E −16.6%，C64 稳态仍低；单人 decode / prefill / C256 / 检索未达标或未测
- 详见 `Gaudi2-DeepSeek-V4.1-g2m-朋友测试最终总结-20261224.md`（本仓库），以及 `friend-method-gaudi-check-1222.md` §3.10.7–3.10.8、`Gaudi2-DeepSeek-V4.1-g2m-部署总结-20261222.md` §3.3
- 数据包：`friend-final-20261224-dump/friend_r12_results.tgz`（r12 logs/json + build_t10 二进制，25MB）、`friend_fullpage_t10.tgz`（t10 源码，1.6MB）
