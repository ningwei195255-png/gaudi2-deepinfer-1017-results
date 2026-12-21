# Gaudi2 ×8 DeepSeek-V4.1-Flash g2m 优化 + 1Cat-vLLM-Gaudi 复刻总结（2026-12-21）

> 接续 `AI-memory-Gaudi2-1CatRT-20261220.md`。主报告：`C:\Users\ningzw\Documents\1CatAI-DeepSeek-API-接入与41复现评估-20261220.md`（81KB，§8 为 41 机复现全记录）。
> 战略：A 线 g2m_server（GaudiRun 8 卡）持续优化为主线；B 线 1CatAI/1Cat-vLLM-Gaudi 在 41 机正统复刻，两线对照互验。用户 12-21 定：**主要看 C128 及以下，重点长上下文**；C256 有难度可暂缓。

## 1. 当前性能总览（vs 1CatAI 现网 & LynxLab 截图及格线）

| 指标 | 1Cat 现网实测 | LynxLab 8×Gaudi2 截图 | 41 g2m 最优 | 判定 |
|---|---:|---:|---:|---|
| 单流 decode/E2E | 271 wall / 354 网关 / 分段 337–420 | 290–563 | 254–256 tok/s（C1 E2E） | 略低于下限 |
| 小 prompt TTFT | 54–122 ms | — | 0.37–0.67 s（冷 4K 档） | 现网更快 |
| Prefill 单流 | 20.4K（23K）/ 35.3K（50K） | **63.8K 峰值** | 27.7K（单路 128K）；16×48K 峰值 **47.3K** | 距截图 74% |
| 并发 Prefill 聚合 | 未测 | 63.8K | 32×12K 12.4K（串行 slice） | 差距大（DP wave 在攻） |
| C64 | 未测 | 5,263–8,928 | 满载 **8,223** / E2E **7,743** | ✅ |
| C128 | 未测 | 截图无 C128 | 满载 **9,472** / E2E **8,944**（热共享规则）；英文写作 C128 稳态 4,744 / E2E 4,097 | 当前最强项 |
| C256 | 未测 | 9,660 / 峰值 14,612 | 未测（DP8×EP8 每 rank 16 槽×8=128 上限） | 暂缓 |
| 1M 32 并发 | 支持 1M（冷守卫 200K） | **3,007** | C32 E2E 1,128 / 满载 2,194；C64 E2E 1,279 / 满载 2,629 | 端到端差 2.7× |
| 128K C128 长上下文 | 未压测 | 1M 上下文 | 共享检索 TTFT p50 **37.3s**/p95 65.1s（tail 优化后，原 56.7/101.3）；写作 128 路活跃 ~392 tok/s | tail 命中 99.2% |
| 检索正确率 | 100%（抽测） | 904/904 | **384/384（100%）** | ✅ |
| 缓存命中 | prefix cache 生效 | 96.27% | 128K tail 99.2%；百万 99.32–99.96%；多轮 99.99% | ✅ |

其他长上下文数字（报告 §8）：
- 长上下文 128 请求基线（ep8-rH41DD）：32K/64K/128K 共享检索 TTFT p50/p95 = 38.77/71.20、47.07/85.94、56.72/101.32 s；独立冷检索 78.59/150.21、140.14/266.71、272.78/516.11 s；冷输入整轮 ~26,012/29,643/30,819 tok/s；共享写作原始输出 538.4/454.0/392.1 tok/s（写作活跃峰值 128/128/125）。
- tail-rxwKkS 尾部缓存：32K/64K/128K p50 降至 21.504/27.768/37.277 s（降 44.5/41.0/34.3%）；每路多复用 7168 tokens（128K 命中 130048/131072）。
- 多轮长历史追问（1602 tokens/路，C128）：默认 48.8s → parkbatch 1.945s（25×）→ parkdelta 首次追问 0.60–0.92s（仅驻留连续复用）；换出恢复 `ep8_radixtest.sh`（radixbatch）仍待跑。
- 百万共享合成文档（1,039,315 tok 输入，1609 输出）：Bridge 精确起点版（bridgeexact/bridge-reverse）C64 E2E **1,278.8**（两轮均值）/满载 **2,629**，C32 E2E 1,128 / 满载 2,194；首字 p50/p95 C64 22.46/40.25s、C32 13.21/22.56s；预填中位 433ms。历史最好单轮 E2E 1,282.37（bridgeexact C64）。
- 百万 C128 没跑通：1M 用 `--kv-paged 1 --host_offload --max-slots 8`（每 rank 8 槽 → 8×8=64 上限）。**要 C128@1M 需每 rank 16 槽**（host offload 内存预算先核）。
- C256 难度：`g2m_server.cpp:355 max_conc = sched_world × slots_per_rank`；DP8×EP8 每 rank 16 槽上限（`kDefaultSlotsPerRank` 8，`--max-slots` 可用到 16）→ 128；`g2m_server.cpp:154 slots_per_rank>16` 仅允许 TP4-Dense DSpark 引擎（DP8 throw）；`kMaxSlotsPerRank=64`（DP2×TP4 sched_world=2×64 仍 128）。要 256 需改门 + 扩槽 + KV 预算复核（中等难度，暂缓）。

## 2. A 线本轮结论（12-20/21）

### 2.1 Prefill 四模式对照（pfpeak-base-97k83Q 等）
T1 单路 128K / T2 32×16K / T3 64×16K / T4 16×64K 峰值（tok/s）：
- base 27,652 / 16,163 / 16,311 / 47,261
- `G2M_PF_MACRO_T=2048` 25,170 / 16,155 / 16,334 / 47,261
- `G2M_CHUNKED_PREFILL_SLICE=4096` 27,590 / 16,168 / 16,293 / 47,261
- combo(+SHARE=90) 25,487 / 16,194 / 16,181 / 47,261
→ 三个环境变量全部无收益。EP8TRACE：486 次 `CMD_PREFILL_SLICE` 零重叠，busy 88.0s / span 103.97s（util 84.7%），`CMD_PREFILL_DP` 0 次 → 预填严格串行是并发聚合低（16.2K < 单路 27.7K）根因。

### 2.2 DP wave 双轮对照 + 根因反转（重要）
- base（`dpf-base-GIuIaQ`）：T1 25,604 / T2(32×12K 等长) 12,447；DP=0、SLICE=350。
- patched（`dpf-patched-gUyPdl`，`dp_pf_max_len=131072`）：T1 27,427 / T2 7,292（peak1s 216K）；DP=17、SLICE=70；wave 单命令 6.06–6.27s/96K tok（聚合 15.5K，阻塞 decode：T2 尾部 ttft 30.4s vs base 10.9s）。
- sramdpf（`sramdpf-AQ2S6l`，SHA256 `c43defe0…`，双补丁 + `sram_pf_ok` 去 `!dp_mode`）：wave 仍 6.06–6.27s 完全一致 → **补丁无操作**。
- **根因反转**：8 卡 `profile=throughput` 走 `dsv41_engine.cpp` else 分支 `use_tp4_dense_=false` → `use_hbm_fp8_moe_=true、use_sram_fp8_moe_=false`，而 `sram_pf_ok` 要求 `!use_hbm_fp8_moe_ && use_sram_fp8_moe_` → 恒假！真正门是 `hbm_pf_ok = !(is_dp2_tp4() && dp_mode) && …`，而 `is_dp2_tp4()=use_tp4_dense_ && dp_groups_>1` 在 DP8 为 false → **fast_pf128 在 wave 中很可能本来就真**，慢在 `run_prefill_chunk(pf128_, dp_mode=true)` 的 `use_dp=true` 全局分支（`(!use_tp4_dense_||tp4_fsdp_sp4) && (dp_mode||sp4_mode)` → `prepare_prefill_chunk(use_dp=true)` 8 卡全局 AG/all-to-all lockstep）。
- 已建仪器化探针 `pfprobe-zfYT9n/g2m_server`（SHA256 `cb127309…`，`G2M_PF_PROBE=1` 打印 chunk 级 `hbm_pf_ok/fast_pf128/use_dp`）待跑 T2 取真值。
- `ep8_dpf_test2.sh`（带连接重试 v2，已推 41）解决两轮 T3 64 连接突发 `BrokenPipeError` 客户端断连问题（服务端 0 报错、91 req 全完成）。

### 2.3 B 线 1Cat-vLLM-Gaudi 复刻（4×Gaudi2 TP4×PP1）
- 镜像 `vllm-gaudi-engine:026d5af`，容器 `dsv41-1cat-repro`，端口 18552，模型 `/data/models/DeepSeek-V4.1-Flash-1017-dealignai-tp4-pp1-20261108-201656`，key `sk-fcefd527a6c553783461df49efd1d6ee5fa4a93c62147945`（api-key 文件 root-only，docker run 读）。
- 12-21 重启失败链：①`docker start` 失败 `FileNotFoundError native/deepseek_v41_unique_build.json`（settings.json 带 DSPARK=1 使 optional 非空 → 走 unique 加载）；②把 addon/ 的 schema-1 manifest+so 用 docker root 拷进 native/（native root 拥有、ubuntu 无 sudo，须 `docker run --rm -v /data:/data ... cp`）→ `RuntimeError: Unique expert database was built for a different base kernel`（prepare_native_libraries 需要完整 unique DB manifest，与 additive schema 1 同名冲突）；③正解 = 删掉 native 里拷入文件，用 12-20 成功轮的 **`baseline.json`（无 DSPARK=1，含 WOA_OUTPUT_ROUNDTRIP=0 + PREFILL_OUTPUT_PROJECTION=0 绕 NaN）+ `--v2 --enable-prefix-caching`** 重建容器 → READY（启动 ~28 分钟）。
- 启动命令模板见 `/tmp/bline_launch_base2.sh`（41 `/tmp` 与 `/data/evidence/1cat-repro-20261220`）；统一测试脚本 `ep8_vltest.sh`（key 用 docker run 读或 fallback 硬编码）。
- 12-21 vltest（4 卡，带 key）：T1 单路 128K **5,189.7 tok/s**（wall 24.678s）；T2 32×12K 986 tok/s（wall 389.5s，32 并发串行）；T3/T4 + decode matrix 仍在后台跑（`vltest_run2.out`，pgrep ep8_vltest）。
- 12-20 验收（4 卡）：16K 冷 prefill 1,519 tok/s，decode 473 tok/s（2.11 ms/tok）。

## 3. 1CatRT 仓库部署参数（V100 SM70，不是 Gaudi2）
- 本地快照 `C:\Users\ningzw\AppData\Local\Temp\opencode\catrt1bed\`（源码 2.0.1 树 + docs 2.3.0）；`docs/sm70_deployment_guide.md`、`RELEASE.md`、`crates/onecat-cli/src/cli_args.rs` 有完整 `onecat serve` 参数。
- DeepSeek-V4.1：`onecat engram --model … --out …`（engram_hash/small + engram-01/14.rows）；多机 `onecat serve --model … --pack-dir … --tp 4 --pp 4 --pp-stage 0 --pp-master 0.0.0.0:29500 --kv-codec int8`（PP4×TP4×DCP4，16×V100）；2.0.1 新增 PP2×TP8（2×8×V100）；DSpark5 放 `<pack_dir>/dspark|dsv41_dspark` 或 `ONECAT_DSPARK_DIR`；调度/缓存参数（`--max-context/--max-concurrency/--prefill-chunk 4096/--schedule-policy lpm/--radix-eviction-policy state_cost/--pd-role/--compact-prefill-lane`）；不适用于 Gaudi2。
- 1CatAI 现网（api.1catai.com）是 Gaudi2 后端（1Cat-vLLM-Gaudi），单流 271/354 tok/s，prefill 20.4K/35.3K，冷守卫 200K；大并发实测留 41 机。

## 4. 资产与脚本
- 41 根目录 `/data/evidence/1cat-repro-20261220/`：`relfix-cH4s8B`（g2m 源码副本）、`kvpages-8kwA86`（构建 obj/link 与 g2m_server）、`dpf-base-GIuIaQ`/`dpf-patched-gUyPdl`/`sramdpf-AQ2S6l`、`pfprobe-zfYT9n`、`ep8_dpf_test.sh`/`ep8_dpf_test2.sh`/`ep8_sramall.sh`/`ep8_vltest.sh`/`ep8_radixtest.sh`、`repro_rebuild_1m.sh`/`bline_launch_base.sh`；`/tmp/bline_launch_base2.sh`、`/tmp/bline_chk3.sh` 等。
- 41 `gaudi2-notes` + bare；160 三个 bare 仓库（jt-accounting docs/、tj-website 根、ae-pet-game docs/）；GitHub `ningwei195255-png/gaudi2-deepinfer-1017-results`（token 在 `%TEMP%\opencode\j7z\gh-upload.ps1`，ghp_z8JB4…）。
- 12-21 备份：本文件 + 报告副本已同步到 160 三个 bare 仓（含 E: 镜像）+ 41 gaudi2-notes + GitHub（新增 `AI-memory-Gaudi2-1CatRT-20261221.md` 与报告、README 追加 12-21 节）。

## 5. 下一步（按优先级）
1. **C128 及以下长上下文**：①补 128K×C128 自然语言/英文写作（现有 4744 是短上下文口径）②百万 C128@1M 需每 rank 16 槽（先核 host offload/KV 内存）③百万 C32/C64 入场等待（首字 p50 13–22s）继续压：检查 stage borrow/KV restore/prefix load。
2. **Prefill 并发聚合**：跑 `pfprobe-zfYT9n` 拿 `use_dp` 真值 → 定位 wave 慢因（use_dp 全局 AG/lockstep）→ 试 `ep8_dpf_test2.sh` 补 T3/T4 完整对照；目标 63.8K。
3. **网上找参数**：1Cat-vLLM-Gaudi 文档/PR（expert-grouped prefill C8192、DSpark、prefill chunk）、GaudiRun/DeepInfer/wright、1CatRT README 发布报告，重点并发 Prefill 聚合与百万 32/64/128 并发速度；整理进主报告互验表。
4. 跑 `ep8_radixtest.sh`（radixbatch 换出恢复）。
5. 等 vLLM B 线跑完 T3/T4 + decode matrix 后补三线对照；测试完恢复 ch2 comfy lanes（`docker start comfy-g7 comfy-g5 comfy-g0c` + 8291/8294/8295 health + `python loop.py ch02_all2.json 366`）与原 g2m。
6. C256：暂缓（中等难度：改 slot 门 + 扩槽 + KV 预算）。
