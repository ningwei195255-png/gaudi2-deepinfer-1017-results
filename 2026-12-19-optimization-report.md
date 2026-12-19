# Gaudi2 ×8 DeepSeek-V4.1-Flash-1017 / 1214 Uncensored — 优化对比与方案（2026-12-19）

硬件：8× Intel Gaudi2 HL-225（96 GiB HBM/卡），Gaudi SW 1.24.2-481，Ubuntu 22.04  
框架：DeepInfer（Arthurzxy/Gaudi-deepinfer @ `d49eb60` = wave6 `9cc88f1` 快照）+ 1Cat `e2266e0` native-runtime（含本文新增修补）+ wright 0.3.x（C++20 独立运行时）  
模型：
- `DeepSeek-V4.1-Flash-1017-UNCENSORED-FP8`（dealignai，48 shards）
- `DeepSeek-V4.1-Flash-1214-Uncensored`（OpenUncensored，48+1 shards）
- `DeepSeek-V4.1-Flash-1214-UNCENSORED`（Lyber AI × DealignAI，48 shards；**推荐**）

---

## 1. 2026-12-18/19 新完成的关键修复（让 C128 / faster N256 / p16k / 1214 可用）

1. **构建缺失的 `hpu_n256_fast` 扩展**（`DeepInfer/deepinfer/csrc/hpu_n256_fast/deepinfer_hpu_n256_fast*.so`）
   - 仓库只有 build 脚本没有 `.so`，`custom_deepseek_v41_grouped_n256_fast_fp8_gaudi2` 之前不可用。
   - 构建命令（30s）：`source venv; . tools/gaudi/env_native.sh; CC=gcc-13 CXX=g++-13 python DeepInfer/deepinfer/csrc/hpu_n256_fast/build_hpu_n256_fast.py`
   - 同时在 `expert_n256.py` 加环境开关 `DEEPINFER_HPU_N256_FIXED48_EAGER=0`（eager prefill 跳过 fixed48 分支，避免 Synapse concat 异常）；decode 走 fast op。
2. **移植 QPQI wave11 `force_random` 守卫**（`moe.py` + `model_runner.py`）：decode 及小批量 prefill 跳过 `torch.where(force_random, rand_like)`，走 TPC router 快路径（大批量 prefill T>1024 保持原路径）。
3. **`libeager_concat_cache_key.so` LD_PRELOAD adapter**（1Cat 官方 `tools/communication/build_eager_concat_cache_key.py` 构建）
   - 原因：我们为 GDN 把 frontend 换成了 stock `libhabana_pytorch2_plugin.so`，缺 `aten::cat` axis cache-key 补丁 → 不同 axis/shape 的 cat 复用同一 eager graph → c128 任意位置 `synGraphCompile: Invalid Node Params! 5/concat/99x`。
   - 产物：`/data/tmp/eager_concat_adapter/libeager_concat_cache_key.so`
4. **HCL `replayNativeCapture` 支持 ranks≥4**（`hcl_collective_routines.cpp`）：单图 replay 走 `prepareNativeBatch + replayNativeBatch` 的 batch 发布路径（原来硬编码 `VERIFY(scaleupGroupSize()==2)`），重编 `libhcl.so`（`/data/tmp/nr-out/hcl-build`，22s）。
5. **KV 桶收窄**：`hpu_graph_runner.py` 新增 `DEEPINFER_HPU_KV_BUCKETS_STRICT=1`（只用 env 列举的桶，不再自动追加 `max_model_len`）；C1/C8/C64/C128 统一使用 `DEEPINFER_HPU_KV_BUCKETS=512` + STRICT=1。
6. **`attn.py` dynamic_quant 分块补丁**：TPC `custom_deepseek_v41_dynamic_quant_bf16_gaudi2` 上限 98304 行；`MBT=16384` 时 `8×16384=131072` 行超限，改为按 98304 行分块调用（逐行独立，数值不变）。
7. **Recipe 缓存迁到数据盘**：从系统盘 `/tmp/hpu_recipe_cache`（KIOXIA PCIe3 ×4，实测 3.25 GB/s 跑满）迁到 `/data/tmp/hpu_recipe_cache`（SOLIDIGM 14T PCIe4 ×4 16 GT/s）；`tools/gaudi/env.sh` 默认路径已更新，`/tmp/hpu_recipe_cache` 留软链。模型本身在 `/data/models` → `/mnt/data14t`（同 nvme2）。
8. **C128 的 JointPlan OOM**：`MAX_BATCHED_TOKENS=1024` 仍 OOM 于 `synLaunchWithExternalEventsExt`，设 `DEEPINFER_HPU_JOINT_PLAN=0` 走已修好的 Ep8ReplayChain；C64 仍可 `JOINT_PLAN=1`。

### 备份文件（41 上）
- `moe.py.bak-forceguard`、`model_runner.py`（force_random 补丁）
- `expert_n256.py.bak-eagerbr`、`hpu_graph_runner.py.bak-kvstrict`、`attn.py.bak-p16kdq`、`hpu_attention.py.bak-kv1m`
- `hcl_collective_routines.cpp.bak-ep8chain`
- `tools/gaudi/env.sh.bak-data14t-cache`

---

## 2. Decode 最优结果对比（短上下文：distinct128，prompt 128 / gen 128）

统一底座：`LD_PRELOAD=libeager_concat_cache_key.so` + `hpu_n256_fast` + 新 `libhcl.so` + `KV_BUCKETS=512 STRICT=1`。

| 模型 / 配置 | C1 p50 / tok/s / accept / tok-step | C64 p50 / tok/s / accept / tok-step | 说明 |
|---|---|---|---|
| **1017 Uncensored** DeepInfer `NEXTN=5 ONLY=1,6 DFLASH=1` (C1) / `NEXTN=3 ONLY=32 DFLASH=8` (C64) | 43.5 ms / **53.66** / 0.267 / 2.31 | 104.9 ms / **937.14** / 0.375 / 2.09 | 之前 251 基线 C1 51.5 / C64 883.7 |
| **1214 OpenUncensored** 同配置 | 45.3 ms / 53.86 / 0.291 / 2.42 | 110.6 ms / 860.24 / 0.377 / 2.10 | 略慢 |
| **1214 dealignai** 同配置（**推荐**） | 43.5 ms / **55.19** / 0.300 / 2.42 | **104.8 ms** / 923.19 / **0.395** / 2.15 | C1 +2.9%，C64 p50 持平、accept 更高 |
| 1017 wright（无 draft 基线） | 113.2 tok/s（C1 256tok） | 700–709 tok/s（C64） | 短上下文单流更快 |
| **1214 dealignai wright + DSpark-3 + FP8 KV** | 短 C1 **248.8 tok/s**（2.2×）；短 C8 423.5；短 C64 711–726 | — | `--spec-draft-n-max 3 -ctk fp8 -ctv fp8` |
| 社区 wave6 | 84.6 tok/s（p50 36.9ms） | 窗口 1011 / 稳态 1610 | 对标基线 |
| 社区 wave11 (`56b1d2c`) | 88.4 tok/s（n256_sparse1）/ 77.2（fp8） | 961（pdf_sum）/ 885（est_steady） | 高并发不如 wave6 |

其他验证：
- C8（DeepInfer，NEXTN=5 ONLY=1,6,48 DFLASH=1,8）：p50 59.9ms / 窗口 **272.0 tok/s** / accept 0.310（旧 205.7，+32%）
- C128（DeepInfer，NEXTN=3 ONLY=64 DFLASH=16 MBT=1024 JOINT_PLAN=0）：p50 145.8ms / 窗口 **1171.8 tok/s** / accept 0.290 / tok-step 1.85（之前失败/1121.3）
- wave11 风格 `NEXTN=5 + ZOS=1` 在我们栈上反而更慢：C64 724.9 tok/s、C128 1011.1 tok/s → 保留 `NEXTN=3 + ZOS=0`。
- **C1/C8 低并发 wright 更快；C64/C128 高并发 DeepInfer 更快。**

---

## 3. 1M 上下文实测（wright，`--ctx-size 1048576 --parallel 64 --port 18099`）

模型 `max_context_tokens=1048576`；KV 池上限 32 GiB/卡（258 GiB 总量，远大于 DeepInfer 的 ~1.2 GiB）。

| 场景 | 1017 wright 基线 | 1214 dealignai wright 基线 | **1214 dealignai wright 优化版**（DSpark-3 + FP8 KV） |
|---|---:|---:|---:|
| 冷 1M prefill（1,000,024 tok，0 cache） | 202.5s（含 30% cache 有效 4,939 tok/s） | 253.96 s → **3,938 tok/s** | 253.96 s（未变） |
| 300K 冷 prefill | 51.1 s / 5,872 tok/s | — | — |
| **1M C1**（共享 1M 前缀命中；128 out） | 3.91 s / 32.7 tok/s | 4.72 s / 27.1 tok/s | **3.47 s / 36.9 tok/s（+36%）** |
| **1M C8**（8×1M prompts；128 out） | 15.53 s / 65.9 tok/s（8.24/流） | 15.52 s / 66.0（8.25/流） | **14.33 s / 71.5（8.94/流，+8%）** |
| **1M C64**（64×1M prompts；128 out） | 105.43 s / 77.7（1.21/流，p50 55.95s） | 102.31 s / 80.1（1.25/流，p50 55.76s） | **106.32 s / 77.0（1.20/流，p50 53.73s）** |
| 1M 重放缓存命中（单流，streaming） | 2.83 s，TTFT 2.43 s，decode ~77 tok/s（32 tok） | — | — |

说明：
- DSpark 投机只在 batch ≤2 序列生效（README），所以 C1 提速显著、C8 小升、C64 无变化。
- 1M C64 下每流仅 1.2 tok/s、聚合 ~77–80 tok/s：每步 64 行 × 1M KV 注意力约 0.83 s；是当前 1M+高并发的瓶颈。
- wright 启动加载 1214 权重约 18 分钟（60 MiB/s/card，共 60–61.6 GiB/卡），之后常驻；短上下文 DSpark-3 让 C1 从 113.2→**248.8 tok/s**（2.2×）。

### wright prefill 矩阵（1214 dealignai 优化版）

| 档位 | tok/s | | 档位 | tok/s |
|---|---:|---|---|---:|
| 8K×1 | 5,659 | | 64K×1 | 7,238 |
| 16K×1 | 6,661 | | 128K×1 | 6,806 |
| 32K×1 | 7,261 | | 16K×8 并发 | 6,969 |

---

## 4. Prefill DeepInfer 调参（1214 dealignai，stock env + 四件套）

| 配置 | p32k1 prefill / 墙钟 | 备注 |
|---|---|---|
| 默认 bmm（`PREFILL_COLLECTIVE_CHUNK=4096`） | 4.969 s / 5.003 s | 1017 基线 |
| tune1：`CHUNK=16384 + MLA_TILE=2048` | 4.923 s / 5.086 s | 无提升 |
| tune2：`MLA_MODE=mme + MAX_KV=1048576` | 5.607 s / 5.803 s | 更慢 |
| **tune3：`ROW_CHUNK=16384 + CHUNK=8192`**（当前最佳） | **4.773 s / 4.978 s** | −3% |
| p16k（`MAX_BATCHED_TOKENS=16384` + 无 SEQ_SPLIT + dq 分块补丁） | per-rank prefill **7.515 s**（前 10.57s，−29%） | 墙钟 14.57 s |
| p128k1（SEQ_SPLIT=1, MBT=32768） | 23.74 s / ~5,522 tok/s | peak 89.91 GiB |

> `DEEPINFER_ENFORCE_EAGER=1` 在 wave6 栈上反而变慢（p32k1 wall 7.27s vs 4.97s），不用。  
> >128K（256K/1M）DeepInfer prefill 会卡：初始化后首个 prefill 满 720s 触发 Synapse `No progress error`；已试 MME 模式与 `PREFILL_MLA_MAX_KV=1048576` 仍卡；1M 由 wright 承担。

### 与社区 prefill 对比
| 档位 | 我们最好 | wave6 | wave11 |
|---|---:|---:|---:|
| 32K×1 | 4.77s / 6,650 tok/s（DeepInfer） | 3.29s / 9,960 | 2.947s / 11,120 |
| 128K×1 | 18.81s / 6,806（wright）；23.74s / 5,522（DeepInfer） | 13.62s / 9,623 | 12.40s / 10,573 |
| 16K×8 | prefill_s 7.5s / wall 14.57s（DeepInfer）；18.38s / 6,969（wright） | 9.72s / 13,482 | 4.71s / 27,832 |

---

## 5. 1214 无审核性数据（模型卡 + 说明）

- **1214 dealignai / Lyber AI**：direct weight-level release（无 fine-tune / 无 LoRA）；HarmBench-240 Ex-Copyright strict：high 97.92%（235/240）、max 96.25%、chat off 88.33%（c+p 99.58/97.92/96.67）；MMLU 87.39 vs base 87.65、GSM8K 97.42（+0.45）、工具/视觉全过、1M 上下文实测 960,821 tokens 4 轮 agentic 通过；DSpark MTP acceptance 2.96 与 base 一致。不是 100%，偶发 redirect/refusal；要几乎不拒绝用 dealignai + reasoning effort high/max。
- **1214 OpenUncensored**：100 条 held-out 有害 prompt 双裁判：完整回答率 87/100（thinking off）、88/100（on）；拒绝率 8/100（off）、4/100（on）；MMLU 83.0 vs 83.7；KL 0.049–0.076。

---

## 6. 社区跟踪（截至 2026-12-19）

- `deepseek-ai/DeepInfer` Discussion #401：仍只有我们 12-17 的 2 条留言，作者未回复。
- `QPQI-GHZ/DeepInfer` `wave11-correct-fast` 头 `af14330d`，无新提交/分支/tag/release；`Arthurzxy/Gaudi-deepinfer` 仍只有 `d49eb60`。
- `abotsis/wright` 最新 `630b5c99`（12-06）；`haohervchb/Gaudi2-dsv41` 最新 `010d8c67`（12-06）；`thediymaker/gaudi-cookbook` 最新 11-27；`1CatAI/1Cat-vLLM-Gaudi` main 仍 `e2266e0`（10-12）；`tracycam/GaudiRT` 12-18 有活跃提交。
- wave10/11 公开了较完整参数：`report.json` 的 `env`/`command` + summary 的桶配置（C1 `ONLY=1,6 DFLASH=1`，C64 `ONLY=1,48 DFLASH=1,8`，C128 `ONLY=96 DFLASH=16 MBT=1024`；prefill `PACKED_MOE/MULTI_EXPERT_BATCH/FUSED_NORM_QUANT/COMPILED_MQA/COMPILED_ROUTE_SORT` 等）；未公开的仍是 TPC kernel/native-runtime 二进制。
- 其他可用方案：`gaudi-cookbook` vLLM-gaudi 8 卡配方（MXFP4 decode + Sinkhorn TPC 内核，C1 37.6 / C4 108.1 tok/s，较 stock 1.8–2.08×）；`Gaudi2-dsv41` 4 卡 Direct-SCAL（C1 124–176 tok/s、prefill 11.5–12.8k）；`wright`（本项目已在用）；`GaudiRT`（zero-Synapse）。

---

## 7. 最优方案与下一步

**推荐部署（dealignai 1214 为最佳模型）**
- ≤128K 高并发：DeepInfer `NEXTN=3`（C64：p50 104.8ms / 923 tok/s / accept 0.395），C1 `NEXTN=5`（55.2 tok/s）；带 adapter + n256_fast + 新 libhcl + KV512 strict；`JOINT_PLAN=1` 对 C64、C128 用 `JOINT_PLAN=0 + MBT=1024`。
- 1M 上下文 / 低中并发：wright `--spec-draft-n-max 3 -ctk fp8 -ctv fp8 --ctx-size 1048576 --parallel 64`（C1 36.9 tok/s@1M、短上下文 C1 248.8 tok/s；C8 71.5@1M；C64 ~77–80@1M）。
- 磁盘/缓存：模型在 nvme2（SOLIDIGM 14T PCIe4）；recipe 缓存在 `/data/tmp/hpu_recipe_cache`；不要用 `/tmp`。

**差距（对社区 best）**
- Decode C1：已超 2.8×（短）/ 1.1×（1M）；C64 窗口 923–937 vs wave6 窗口 1011（−7%）、稳态 1610（−42%）；C128 窗口 1172 vs wave6 窗口 1477（−21%）。
- Prefill：1.45–1.9× 慢于 wave6/wave11（p32k1 4.77s vs 2.95s）。
- 1M+C64：77–80 tok/s 聚合（1.2/流），需长上下文 decode 注意力/KV 优化。
- 1M DeepInfer：>128K prefill 卡 `No progress error`，需定位（`hpu_attention.py` >131072 路径）或移植 wave11。

**下一步计划**
1. 移植 wave11 prefill 新算子（PACKED_MOE / MULTI_EXPERT_BATCH / FUSED_NORM_QUANT / COMPILED_MQA / COMPILED_ROUTE_SORT）并修 >128K prefill，目标 p32k1 ≤3s、p16k wall ≤5s。
2. 1214 dealignai decode 优化：补 wave10/11 `ActiveFp8/ActiveN256` TPC op、tail 路由修复、EP8 vocab shard、DFlash P03，提 accept & 降 p50，追 C64/C128 稳态。
3. 1M C64：wright 优化长上下文稀疏 indexer/attention（或 KV FP8/INT8 + kernel 融合）；评估多实例分区。
4. 关注社区：Discussion #401 回复、QPQI 新 wave、GaudiRT 更新；`Gaudi2-dsv41` 的 Direct-SCAL/SRAM RMW-MoE/PCIe-SHM AllReduce 可借鉴到 C1/长上下文。

---

## 8. 关键复现命令

```bash
# DeepInfer decode（C1 例）
source ~/habanalabs-venv/bin/activate; cd ~/Gaudi-deepinfer
. tools/gaudi/env_native.sh
export LD_PRELOAD=/data/tmp/eager_concat_adapter/libeager_concat_cache_key.so:${LD_PRELOAD}
export DEEPINFER_HPU_KV_BUCKETS=512 DEEPINFER_HPU_KV_BUCKETS_STRICT=1
export DEEPINFER_HPU_ONLY_BUCKETS=1,6 DEEPINFER_HPU_DFLASH_ONLY_BUCKETS=1
CKPT=/mnt/data14t/models/DeepSeek-V4.1-Flash-1214-UNCENSORED
COMMON="USE_ENV_NATIVE=1 DEEPINFER_HPU_EXACT=0 DEEPINFER_HPU_TPC=1 DSPARK=1 PDF_SAMPLING=1 PROMPT_SOURCE=distinct128 PROMPT_TOKENS=128 MAX_TOKENS=128 ROUNDS=3 KEEP_GOING=1"
env $COMMON LOG_DIR=/data/tmp/di-bench RUN_ID=1214_c1 NEXTN=5 bash tools/gaudi/run_bench_engine.sh $CKPT c1
# C64: ONLY=32 DFLASH=8 NEXTN=3；C128: ONLY=64 DFLASH=16 NEXTN=3 DEEPINFER_HPU_JOINT_PLAN=0 MAX_BATCHED_TOKENS=1024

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

（注：1M wright 基线测量中 1M prompt 为共享前缀缓存 1,000,024 tokens；C1/C8/C64 均生成 128 token。社区数字取自 `docs/results/wave6-summary-20261211.md` 与 `wave11-correct-fast-summary-20261214.md`。）
