# Gaudi2 ×8 DeepSeek-V4.1 g2m 优化最终状态（2026-12-22，暂停让卡给朋友测 Gaudi2）

> 接续 `AI-memory-Gaudi2-1CatRT-20261221.md`；主报告：`C:\Users\ningzw\Documents\1CatAI-DeepSeek-API-接入与41复现评估-20261220.md`（§8 含全部实验记录）。
> **41 机 HBM 已释放**：8×Gaudi2 全部 768 MiB 基线；无 g2m_server / vLLM / 测试进程；仅剩 open-webui、litellm-postgres 等 CPU 容器。`dsv41-1cat-repro` 容器已停止（镜像 `vllm-gaudi-engine:026d5af`），comfy lanes 仍停（comfy-g7/g5/g0c RestartPolicy=no）。

## 1. 最终最佳性能（二进制 `17310a8d`，1M 上下文三档）
| 1M 档位 | 首字 p50/p95 | wall | E2E tok/s | 满载稳态 tok/s | 正确性 | 证据目录（41） |
|---|---:|---:|---:|---:|---|---|
| C32 | 11.73/20.24s | 44.3s | 1,161.2 | 2,209.8 | 32/32 | `ep8m-A7rrpE` |
| C64 | 23.33/41.87s | 81.7s | 1,260.5 | 2,650.4 | 64/64 | `ep8m-A7rrpE` |
| **C128** | **46.52/89.85s** | **158.4s** | **1,300.4** | **2,832.2** | **128/128** | `ep8m-WVIHWi` |

- 1M 设：`--max-seq-len 1048576 --max-slots 16 --kv-paged 1 --prefix-cache-mb 32768 --profile throughput --max-prefill 256`（DP8×EP8，`max_conc=128`）；cached 1,039,104 / 1,032,272；restore avg 20–34ms；共同输出 C128 37.5s（37/37 个整秒、7/7 个 5s 窗口全路推进）。
- 短上下文：C64 满载 8,223/E2E 7,743；C128 满载 9,472/E2E 8,944（热共享规则）；英文写作 C128 稳态 4,744/E2E 4,097。Prefill：单路 128K 27.7K、16×48K 峰值 47.3K（截图 63.8K 未达；上游 GaudiRun main 本机实测 128K 26.5–28.4K、清单 35.8K 复现不出）。
- 距截图：1M C128 稳态 2,832 vs 3,007（差 5.8%）；C32 稳态 2,210 vs 3,007（差 26%）；检索 384/384；缓存 99.2–99.99%。

## 2. 最终最佳二进制组成（`relfix-cH4s8B`，41 机）
路径：`/data/evidence/1cat-repro-20261220/relfix-cH4s8B/build/g2m_server`，sha256 `17310a8dd8c815d07534d0758860cab81cfb20c69f04578ed82501bc77f73003`；副本 `/data/evidence/1cat-repro-20261220/g2m_best_ov256_17310a8d`（以及上一版 `g2m_best_dfb7ef9b`）。
改动清单（相对 relfix 原始）：
1. 上游 GaudiRun #002 `http_batch_prefill` 补丁（guided/短尾 Radix/ResumeParked 并批；`batch_pf_max_len=128` 保留）。
2. bridgeexact 尾部检查点补丁（`g2m_server_sched.cpp` + `src/prefix_radix_cache.cpp`，近尾 128 检查点）。
3. admit/dispatch 两项：`take=2`（sched_world==8 且全部 prompt≥524288 每轮限 2 候选，**必须保留**，去掉 E2E 1,181→741）、对齐宏块尾检查点 `add_pre(replay_boundary)`（`start_off==0 && 8192<=total<=1048576 && replay_boundary%8192>=2048`）。
4. tokenizer：上游 727ce3b 的 O(N log N) wave BPE + 3 个 O(N) 自定义 unicode splitter（tokenizer.cpp / third_party/llama/unicode.cpp）**+ 自加 thread_local 4096 词缓存**（避免 128 路同 1M prompt 共享 `cache_mutex_` 竞争；+10.9% E2E）。
5. **overlap-pf256 尾块**（本轮最后一项，+11.4%）：`src/dsv41_prefill.cpp` 末尾 `overlap-pf128(40L)` 前插入分支——当 `fast_pf256 && end_off==total && 128<=rem_slice<256 && (!dp_mode||start_off==0) && !disable_replay && !out_prompt_logprobs && !dbg`，取 `s0=(total-kWinCap)&~1`，允许 `s0 >= start_off-(kWinCap-rem_slice+2) && s0>=replay_min_pos`（回写已恢复前缀 ≤128 tok），跑 1 个 `pf256_(40L)` chunk，取代 `pf128 + 1-token dynamic`；128/128 正确性验证通过。
6. 未采用（已测负结果/噪声）：P0-3 提前借 PrefillStage（每请求上传 1M 前缀 ~566ms，E2E 609）；`batch_pf_max_len=256`（1,285 < 1,300）；`G2M_PREFILL_SHARE_PCT=95`（1,305，噪声）；去掉 take=2（741）；DP wave 路径（聚合≈串行且阻塞 decode）。

## 3. 关键实证结论（供后续继续）
- **入场瓶颈精确形态**（`ep8m-WVIHWi` active 曲线）：请求 7s 后到达，之后 active 以 ~+1 路 / **0.72s** 增长，128 路需 ~90s 全入场 → 单路 `active_prefill` 串行跑 129-token 共享尾预填（ov256 单 chunk 40L @1M 上下文仍 ~0.72s）。下一步突破口 = **多路 active prefill 并行尾预填** 或 **8K MME indexer tile（pf256 已有 is256 8K 模板分支但需确认 `mme_p_idx_dot_t16_8192_` 存在）**/`use_pf_idx_fp8_`。
- DSpark 在 1M C32/C64 已饱和：`total_dspark_tokens/slot_steps = 5.96`（K6）。C32 稳态 2,210 低于 C128 2,832 是批次效率限制。
- 上游 pristine GaudiRun main（本机 `/tmp/gr_main/build/g2m_server`）128K 冷 prefill = 26.5–28.4K tok/s（`PC=0`），1M 用 `--engram-residency off`（stock mlock 188GiB 在 440G RAM 失败）；prompt>max-seq 时 `snapshot_kv_radix` 硬 bounds FATAL。
- 社区情报：Radohead/GaudiRun issue #5（>R_dec 部分前缀命中 TTFT 悬崖，我们同款代码，作者 P0 未合并）；issue #1（tokenizer/splitter 修复已移植）；issue #3（Engram RAM residency+NVMe tiered，未用）；PR #4；abotsis/wright #10/#11（ix_thr 两 bit/pass、4 卡 host Engram+CP4 prefill）；vllm-gaudi #2049/#1716 确认 Intel 官方不做 DSv4.1 Gaudi。
- `submit_overlap_chain_after_hcl` 10s 超时是偶发 flake（冷 1M 预填 ~1/3 概率，重跑即过）；buddyinfo 碎片启动脚本已做 fadvise 等待。

## 4. 现场与脚本（41 `/data/evidence/1cat-repro-20261220/`）
- `relfix-cH4s8B`（最终源码+构建，ninja build）；`ep8m-*.sh`（1M 测试模板，含 `ep8m_c128_bp256.sh`、`ep8m_best_c32c64.sh`、`ep8m_c128_share95.sh`）；`ep8_dpf_test2.sh`（DP wave 带重试）；`ep8_vltest.sh`（B 线 vLLM 统一测试）；`pfprobe2-WxM0JB`、`sramdpf-AQ2S6l`、`dpf-*`、`g2m_best_*` 二进制；`upmain-*`（上游实测日志）。
- 41 `gaudi2-notes` / bare `gaudi2-notes.git`；160 三个 bare 仓 + E: 镜像；GitHub `ningwei195255-png/gaudi2-deepinfer-1017-results`（token 在 `%TEMP%\opencode\j7z\gh-upload.ps1`）。
- 本次暂停备份：本文件 + 主报告 → 160 三 bare 仓（D/E）、41 notes、GitHub。

## 5. 恢复测试步骤（朋友测完 Gaudi2 后）
1. 确认卡空闲：`ssh gaudi2 "hl-smi -Q memory.used -f csv | grep -c '768 MiB'"` = 8；端口 18558 无监听。
2. 启动最终 best 1M 配置（DP8×EP8）：`relfix-cH4s8B/build/g2m_server --max-prefill 256 --ckpt /mnt/data14t/models/DeepSeek-V4.1-Flash-1214-UNCENSORED --weights /mnt/data14t/gaudirun/dsv41_ep8 --mme-desc /tmp/mme_descs_rel --tpc-dir /data/evidence/1cat-repro-20261220/relfix-cH4s8B/build/tpc --profile throughput --max-seq-len 1048576 --max-slots 16 --kv-paged 1 --prefix-cache-mb 32768 --max-queue 512 --host 127.0.0.1 --port 18558`
3. 1M 测试：`cd /data/evidence/1cat-repro-20261220 && bash ep8m_c128_bp256.sh`（C128；或 `ep8m_best_c32c64.sh` 跑 C32/C64）。
4. 若跑 ch2 批渲：`docker start comfy-g7 comfy-g5 comfy-g0c`（accel0/5/7→8291/8295/8294）后 `python loop.py ch02_all2.json 366`。
5. B 线 1Cat-vLLM-Gaudi 复刻（可选）：`bash /tmp/bline_launch_base2.sh`（baseline.json + native 无 addon manifest + `--v2 --enable-prefix-caching`，启动 ~28min），key `sk-fcefd527a6c553783461df49efd1d6ee5fa4a93c62147945`。
