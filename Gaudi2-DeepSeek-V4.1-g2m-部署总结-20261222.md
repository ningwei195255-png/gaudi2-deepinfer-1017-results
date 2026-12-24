# Gaudi2 ×8 DeepSeek-V4.1-Flash g2m 部署总结（2026-12-22，最新最佳方案）

> 机器：41 机（`gaudi2` = 10.174.142.41），8× Intel Gaudi2 HL-225（每卡 96GB HBM，8 卡约 768GB），主机 440GB RAM，Ubuntu 22.04，驱动/Synapse 1.24.2。
> 模型：`DeepSeek-V4.1-Flash-1214-UNCENSORED`（`/mnt/data14t/models/DeepSeek-V4.1-Flash-1214-UNCENSORED`，8 卡 EP8 权重 `/mnt/data14t/gaudirun/dsv41_ep8`，约 286GiB）。
> 本文给出当前**最快且正确**的部署方式（2026-12-22 晚最新，来自朋友实验室构建），含启动、性能、关键开关、坑与恢复命令。
>
> **更新（12-24 10:15，朋友测试已全部完成）**：最终最快为 `goal3150/r12/build_t10/runtime/g2m`（sha `ffa32673…`，gate passed、agents 全过）。1M C32 **2,508.0/3,020.3（t10h）**（probe30 arm 上限 2,580.9/3,127.0）；C64 **2,484.8/3,011.6（t10c）**、稳态 **3,025.4（t10h）**；C128 **2,728.4/3,320.8（t10c）**、稳态 **3,323.7（t10b）**、p50/p95 11.13/11.35s。C128 稳态单点最高仍是 `dual-1954` 3,332.3。详见 `Gaudi2-DeepSeek-V4.1-g2m-朋友测试最终总结-20261224.md`、§3.3 与 `friend-method-gaudi-check-1222.md` §3.10.8。

## 1. 方案概览

- 引擎：Radohead/GaudiRun 分支（upstream main 起点 `43f04bb`，含 #1 tokenizer、#002 http_batch_prefill、#3 Engram residency、**#6 issue#5 部分前缀 TTFT 悬崖修复**）+ 朋友 `dev` 实验室提交链（token 前缀缓存、cache-tail 256、MX4 索引页复用、T16 共享、双共享索引计划、FIRST_HIT/KEEP_TAIL/CLOCK 等）。
- 拓扑：**8 卡 DP8×EP8**，`profile=throughput`，`max_seq_len=1048576`，`max_slots=16`（每 rank 16 槽，最大并发 128），`kv-paged=1`（HBM 解码窗 `R_dec=65536` + host KV offload + 分页索引池 3855 帧），prefix cache 32GiB。
- 关键收益：**per-request 遥测（`src/stage/rst/up/pf`）→ 命中检查点前推到 1,032,316（尾从 129→85 tokens）→ 首字 TTFT 从 46.5/89.9s 降到 12.1/15.3s，1M C128 E2E 从 1,300 提到 2,541 tok/s（+95%），稳态 2,832→3,332 tok/s（+18%）**。

## 2. 启动命令

### 2.1 启动前检查
```bash
# 1) 8 卡必须全空闲（基线 768 MiB/卡），且无残留 g2m 进程
hl-smi -Q memory.used -f csv | grep -c '^768 MiB'   # 必须 =8
pgrep -af g2m_server || true

# 2) 设备健康/映射（按当前机）
hl-smi
# 预期 Compute Util 全 0；module ↔ accel 映射: accel0=2, accel1=7, accel2=3, accel3=6, accel4=0, accel5=4, accel6=1, accel7=5
# hard_reset_cnt 预期 [0,0,0,0,2,0,1,0]，status 全 Operational

# 3) 内存碎片（buddyinfo 2MiB 块）不足时释放权重 page cache
python3 - <<'PY'
import os,glob,time
def blocks(): return [int(l.split()[-2])+2*int(l.split()[-1]) for l in open('/proc/buddyinfo') if 'Normal' in l]
for p in sorted(glob.glob('/mnt/data14t/gaudirun/dsv41_ep8/dsv41_ep8_r?.g2w')):
    if min(blocks())>=128: break
    with open(p,'rb') as f: os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
print(blocks())
PY

# 4) 端口空闲（示例 28461；我们之前用 18558）
ss -lnt | grep 28461 || true
```

### 2.2 启动（推荐用封装 `server.sh` 的等价命令）
```bash
cd /home/friend/gaudi-check-1222/deep/isolated   # 或你自己的工作目录
export HOME=$PWD TMPDIR=$PWD/tmp HABANA_LOGS=$PWD/logs XDG_CACHE_HOME=$PWD/cache
export G2M_DECODER_REPLAY_TAIL=256
export G2M_TOKEN_PREFIX_CACHE=1 \
       G2M_LAB_LCP=1 G2M_LAB_CACHE_TAIL=256 G2M_LAB_TRACE=1 \
       G2M_LAB_SHARED_T16=1 G2M_REUSE_MX4_PAGES=2 \
       G2M_LAB_KEEP_TAIL=48 G2M_LAB_CLOCK=1 G2M_LAB_FIRST_HIT=1 \
       G2M_LAB_DOUBLE_PLAN=1 \
       G2M_LAB_VARIANT_FILE=$PWD/variant
echo 1 > variant        # variant 1/3/5 等对应不同 paired/索引计划（朋友 A/B 用；保守可先用 1 或直接按上一轮已验证构建）

ulimit -c 0
exec ./g2m \
  --max-prefill 256 \
  --ckpt /mnt/data14t/models/DeepSeek-V4.1-Flash-1214-UNCENSORED \
  --weights /mnt/data14t/gaudirun/dsv41_ep8 \
  --mme-desc /tmp/mme_descs_rel \
  --engram-meta /dev/shm/g2m/engram_meta.bin \
  --scal-cfg "$PWD/scal-g2m.json" \
  --tpc-dir "$PWD/tpc" \
  --profile throughput --max-seq-len 1048576 --max-slots 16 \
  --kv-paged 1 --prefix-cache-mb 32768 --max-queue 512 \
  --host 127.0.0.1 --port 28461 --engram-residency off
```
- 二进制位置：朋友已验证最新构建副本（`dev/runs/vector/g2m` = `49b4be02…`、`dev/runs/dual/g2m` = `b990a385…`、`dev/runs/lab5/g2m` = `a87e6c1b…`）；本地副本在 `Documents\gaudi2-deepinfer-report\friend-gaudi-check-1222-dump\isolated\g2m`（较旧，`17310a8d`）。
- `--engram-residency off`：stock/新版本在 440GB 主机上 mlock 188.8GiB 常只锁到 55GiB 后 OOM；off 也可接受（或用 auto/prewarm，看主机）。
- `--tpc-dir`/`--scal-cfg` 用工作目录下的隔离副本（`deep/isolated/tpc`、`scal-g2m.json`）；`--mme-desc` 用 `/tmp/mme_descs_rel`；`/dev/shm/g2m/engram_meta.bin` 若丢失需重新生成。
- 服务 READY 后监听 `http://127.0.0.1:28461`（OpenAI 兼容：`/v1/models`、`/v1/completions`、`/v1/chat/completions`；默认无 key）。如需 LAN 访问把 `--host 0.0.0.0` 即可（`http://10.174.142.41:28461/v1`）。

### 2.3 验证
```bash
curl -s http://127.0.0.1:28461/v1/models
curl -s http://127.0.0.1:28461/health | python3 -c 'import sys,json;d=json.load(sys.stdin);print({k:d.get(k) for k in ["status","world_size","topology","max_concurrency","active_requests","pending_requests","total_gen_tokens","avg_tok_per_step"]})'
# 冒烟
curl -s http://127.0.0.1:28461/v1/chat/completions -H 'Content-Type: application/json' \
 -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"hi"}],"max_tokens":16}'
```

## 3. 实测性能（2026-12-22 最新）

统一口径：1M 上下文 `doc(1033085)` 合成档案，prompt≈1,032,401 tokens（`cached=1,032,316`，剩 85 tokens），listing 题（输出 1..800 序列 ≈1609 tokens），`temperature=0`，C=32/64/128 并发同时发起，记录 TTFT p50/p95、E2E、`/health.total_gen_tokens` 稳态、共同输出窗口。

### 3.1 最新构建（朋友 `vector`/`dual`/`lab5`，49b4be02 / b990a385 / a87e6c1b）
| 档位 | 版本 | E2E tok/s | 满载稳态 tok/s | TTFT p50/p95 | wall | 共同输出 | 正确 |
|---|---:|---:|---:|---|---:|---:|---:|
| **1M C32** | vector 49b4be02 | **1,941.0** | **2,448.9** | 3.28 / 4.19 s | 26.5 s | ~21.6 s | 32/32 |
| 1M C64 | vector | **2,358.4** | 2,891.9 | 6.01 / 6.02 s | 43.7 s | 36.2 s | 64/64 |
| **1M C128** | vector | 2,504.5 | 3,300.3 | 12.66 / 15.97 s | 82.2 s | 62.8 s | 128/128 |
| 1M C128 | dual-1954 | **2,541.2** | **3,332.3** | **12.11 / 15.33 s** | 81.0 s | 61.4 s | 128/128 |
| 1M C128 | lab5 a87e6c1b (same128) | 2,456.3 | 3,183.7 | 12.07 / 15.57 s | 83.8 s | 64.8 s | 128/128 |
| 128K C64 | lab5 ctx131072 | **4,297.8** | **5,072.5** | 2.78 / 2.79 s | 24.0 s | 20.3 s | 64/64 |
| 8K C32 | lab5 ctx8192 | **2,437.2** | **4,912.3** | 5.20 / 10.11 s | 21.1 s | ~9.4 s | 32/32 |
| cold 1M | lab5/dual | — | — | 56.5–56.8 s | — | — | ok |
| cold 128K | lab5 coldctx131072 | ~24.6K tok/s（5.33s / 131,035 tok） | — | 5.23 s | — | — | ok |
| cold 8K | lab5 coldctx8192 | 0.924 s（8,155 tok） | — | 0.63 s | — | — | ok |

其他：`dual-1954` repB C32 E2E 1,995.2/steady 2,400.2；agent 多轮工具（lab5/dual）：C1 2/2、C8 7–8/8、C16 13–16/16（少量错误，catalog 套件 C1 2/2、C8 8/8、C16 16/16）；`opt2` 综合 gate `full_tps=2,472.8`（目标 2,706.3，未过，所以还在做 `fusion-2043` paired-layout）。

### 3.2 对比：我们上一版最佳 `17310a8d`
| 指标 | 我们 17310a8d | 最新构建 | 变化 |
|---|---:|---:|---:|
| 1M C32 E2E / 稳态 / TTFT p50 | 1,161 / 2,210 / 11.73s | 1,941 / 2,449 / 3.28s | **+67% / +11% / -72%** |
| 1M C64 E2E / 稳态 / p50 | 1,260 / 2,650 / 23.3s | 2,358 / 2,892 / 6.01s | **+87% / +9% / -74%** |
| 1M C128 E2E / 稳态 / p50/p95 | 1,300 / 2,832 / 46.5/89.9s | 2,541 / 3,332 / 12.1/15.3s | **+95% / +18% / -74%/-83%** |
| 1M C128 wall / 共同输出 | 158.4s / 37.5s | 81.0s / 61.4s | -49% / +64% |
| cold 1M | 53.4–54.6s | 56.5–56.8s | 基本持平 |

对标截图：**1M C128 稳态 3,332 ≥ 截图 3,007（+10.8%）**；E2E 2,541 仍低于 3,007（受入场/尾预填残余影响）。

### 3.3 12-22 夜～12-23 早进展：`fusion-2043` → `goal3150`（最新）

> 时间均为北京时间（41 容器 UTC +8）。同一 1M 口径；单轮 ±3–5% 波动。来源 `/home/friend/gaudi-check-1222/fusion-2043/` 各 `*.log`/`verdict.json`。

**时间线**

| 时间 | 事件 / 构建（sha） | 1M C32 E2E / 稳态 | 备注 |
|---|---|---|---|
| 12-22 白天 | 旧 best 17310a8d 验收 | 1,161.2 / 2,209.8 | C128 1,300/2,832 |
| 17:52–18:33 | dev/runs：lab5 a87e6c1b → vector 49b4be02 → dual-1954 b990a385 | vector 1,941.0 / 2,448.9 | lab5 128K C64 4,298/5,073、8K C32 2,437/4,912；dual C128 2,541/3,332；opt2 gate 2,472.8 未过 |
| 22:33–23:14 | fusion-2043：a2623c25 → c6936390 | 2,063.8/2,612.7 → 2,240.9/2,758.0 | 首轮未过 gate；c6936390 过；C128 2,473/3,250；p1 kernel 3.1× |
| 23:31–00:04 | wave3500 pair1–4 差分 | — | 0 mismatch |
| 12-23 05:57–07:22 | goal3150 系列（diag03→tx01→relbench1→relpaired→relfresh→moe01→ticks01→ticks02→**combined6**→moeticks1） | 2,216 → 2,241 → 2,248 → 2,220 → 2,247 → 2,246 → 2,224 → 2,231 → **2,292.9/2,901.2** → 2,229 | combined6 passed（target 2,706.3） |
| 07:24–07:30 | restart6 --large（dcbc1215） | 2,276.5 / 2,813.4 | C64 2,304.4/2,854.1；C128 2,466.3/3,241.0；agents 2/2、8/8、16/16 |
| 08:05 | ep8ctl1（b62ff413） | 2,284.8 / 2,837.4 | gate 过 |
| 08:12 | ep8res1（14f2d191） | 2,278.9 / 2,904.6 | gate 过 |
| 08:23 进行中 | build10 / ten | — | 继续迭代 |

**各版本关键成绩（1M，tok/s）**

| 版本（sha） | C32 E2E/稳态 | C64 E2E/稳态 | C128 E2E/稳态 | C128 p50/p95 |
|---|---:|---:|---:|---|
| 旧 best 17310a8d（我们） | 1,161.2/2,209.8 | 1,260.5/2,650.4 | 1,300.4/2,832.2 | 46.5/89.9s |
| vector 49b4be02 | 1,941.0/2,448.9 | 2,358.4/2,891.9 | 2,504.5/3,300.3 | 12.66/15.97s |
| dual-1954 b990a385 | — | — | **2,541.2/3,332.3** | **12.11/15.33s** |
| lab5 a87e6c1b | — | — | 2,456.3/3,183.7 | 12.07/15.57s |
| fusion a2623c25 | 2,063.8/2,612.7 | 2,299.4/2,899.5 | 2,500.2/3,288.7 | 12.41/15.77s |
| fusion c6936390 | 2,240.9/2,758.0 | 2,264.3/2,849.2 | 2,472.9/3,250.4 | 12.73/16.03s |
| **combined6 dcbc1215** | **2,292.9/2,901.2** | 2,252.8/2,843.2* | 2,357.4/3,177.9* | 15.17/18.49s* |
| restart6 dcbc1215 | 2,276.5/2,813.4 | 2,304.4/2,854.1 | 2,466.3/3,241.0 | 12.71/15.69s |
| ep8ctl1 b62ff413 | 2,284.8/2,837.4 | — | — | — |
| ep8res1 14f2d191 | 2,278.9/2,904.6 | — | — | — |
| 1Cat 截图（目标下限） | — / 3,007 | —（128K C64 下限 5,263） | — / 3,007 | — |

\* combined6 没跑 C64/C128；取同 sha `dcbc1215` 的 `relfresh` 轮次。

**结论**
- 1M C32 最快 `combined6`（`goal3150/runtime-combined6/g2m`，dcbc1215）E2E 2,292.9/稳态 2,901.2；`ep8res1`（14f2d191）稳态 2,904.6 略高（同档，噪声内）。
- 1M C128 单项最快仍 `dual-1954`（b990a385）2,541.2/3,332.3。
- 128K C64 / 8K C32 最快 `lab5`（a87e6c1b）。
- 桥接 1Cat 截图：1M C32 稳态差 3.5%；1M C128 稳态超 10.8%；E2E 仍低（−24%/−15%）；单人 128 vs 290–563 有差距；prefill/C256/检索未对标。
- combined6 融合开关：`variant=4, tx=0, bmax=1, r2=1, sqz=1, elide=1`；cross 0–3 变体 E2E 2,194–2,304。

**09:25 后续（07:36–09:26）**：`rx01`（92eff821）C32 2,310.7/**3,020.1**（首次稳态过截图 3,007）；`node10`（01b12679）**2,351.5**/2,898.3（E2E 新高）；`tx10` 2,322.7/2,933.8；`paired10` 2,307.5/2,951.3；`fresh10` 2,309.2/2,948.6（C64 2,294.0/2,856.3、C128 2,381.3/3,226.6）；`fast11`（e54ae366）2,322.2/2,887.7；`span11`（4fbdb00c）2,332.7/2,990.5（32/32、agents 全过）；`both11`（1a750b67）2,290.2/2,960.7；`restart11`（1a750b67）2,312.7/2,882.7、**C64 2,254.6/2,988.7（1M C64 稳态新高）**、C128 2,461.1/3,231.4。10:39 朋友已空闲约 48 分钟无新进程。1M C128 仍以 dual-1954 2,541.2/3,332.3 最高。

**15:59 更新（`goal3150/r12`）**：14:16 编译 `dsv41_l20_topk_p1_gaudi2.c/.o`；14:31 新基线 `buildbase`（自测 safety guards 全过，sha d5cd45b3）；`both12` C32 2,272.3/2,914.9（passed，cross 2,182–2,320）；`var2_12`（label variant 2）1,811.4/2,225.0 退化；`probe2` 开关扫描 10 arms：**p2a_tx1_f15（v4/tx1/flags15）E2E 2,357.6 / 稳态 2,958.2（E2E 新高）**，p2g 同配置 2,351.2/2,980.9，flags0 掉至 2,033.2/2,487.1；结论 flags15+tx1+variant4 最优。16:15 已空闲（8 卡 768MiB）。

**12-23 14:52 突破（`r12/t4d`，`build_t4` sha a1ade7d0，`lab_post_only_late=true`）**：C32 cross1–11 E2E **2,443–2,507** / 稳态 **3,132–3,217**（cross8 2,506.7/3,210.1 最高，32/32）；C64 **2,407.4/3,069.2**（双新高）；C128 E2E **2,649.7**（超 dual-1954 2,541.2 +4.3%）、p50/p95 12.74/12.77s、wall 77.7s（steady null）。同二进制 t4c（post_only_late=false）仅 C32 2,284.6/2,922.8、C64 2,260.8/2,853.7、C128 2,415.6/3,252.9 → 开关即为增益来源（单轮待复核；t4d list32 本身未体现增益）。其后 probe21/22、h20 冒烟均未超过 t4d；12-24 01:56 空闲约 8.5h（8 卡 768MiB）。

**12-24 07:45 最终结果（测试全部完成）**：`build_t8`（f69d777f）C32 2,456.9/2,981.2、C64 2,473.2/2,997.7、C128 2,669.6/3,318.7 → **`build_t10`（ffa32673）** + t8/t10 完整跑（13 次，全部 gate passed、agents 2/2·8/8·16/16）：
- 配置：`sweep=ffffffffffff, r2_mode=true, tx_mode=relative, fold=both, lab_tail_dedup=true, prompt_lookup_off=true, lab_dedup_skip=true`；`tx_schedule=111111111111` 或 `011010010110`；t10h/p 加 `lab_ep8freeze=true` + `lab_warm_freeze_after_bench=true`。
- **C32**：2,508.0/3,020.3（t10h）、2,503.4/2,997.2（t10c）；probe30 arm 上限 E2E 2,580.9 / 稳态 3,127.0。
- **C64**：2,484.8/3,011.6（t10c）；稳态 3,025.4（t10h）；t10p 2,481.0/3,020.3。
- **C128**：2,728.4/3,320.8（t10c）；稳态 3,323.7（t10b）；t10p p50/p95 11.13/11.35s、wall 76.1s；t10o 2,714.2/3,318.1。
- 相对旧 best `17310a8d`：C32 E2E +116%/稳态 +37%；C64 E2E +97%/稳态 +14%；C128 E2E +110%/稳态 +17%。
- 对 1Cat 截图：C32 稳态 +0.4%～+4%、C128 稳态 +10.5%、C128 E2E −9.3%、C32 E2E −16.6%、C64 稳态仍低；单人 decode/prefill/C256/检索未达标或未测。
- 朋友 07:45 后无进程/新文件，10:14 观察 8 卡 768MiB 空闲。完整报告：`Gaudi2-DeepSeek-V4.1-g2m-朋友测试最终总结-20261224.md`。

## 4. 关键优化清单（为什么快）
1. **per-request 遥测**：日志 `src=radix/none stage=0/1 rst=… up=… pf=…`（`--prefix-cache` 命中来源、是否借 PrefillStage、恢复耗时、上传耗时、预填耗时）——先量后调。
2. **cached 前缀边界前推**：`G2M_LAB_CACHE_TAIL=256` + `G2M_LAB_KEEP_TAIL=48` + `G2M_LAB_LCP=1` + `G2M_LAB_FIRST_HIT=1` 等，使 `cached=1,032,316`（尾 85 vs 旧 129），配合 `G2M_DECODER_REPLAY_TAIL=256`；TTFT 大幅下降的主要来源。
3. **长 prompt 前缀 token 缓存**：`G2M_TOKEN_PREFIX_CACHE=1`（token 级，非仅词级）——重复 1M 前缀不再重复 tokenize。
4. **共享解码/索引页复用**：`G2M_REUSE_MX4_PAGES=2`（DP8 K6 ping-pong SRAM 段复用常驻 shared MXFP4 index pages）、`G2M_LAB_SHARED_T16=1`（共享验证过的 T16 模板）、`G2M_LAB_DOUBLE_PLAN=1`（每同步链批两独立 shared-index 计划）、shared-index 最多串 8 轮、full-page TPC head 归约（新 kernel）。
5. **上游 #6（issue #5）修复**：multi-DP ResumeParked 尾不再被 16-token 切片；>R_dec 短尾提前借 PrefillStage；>64K 尾用 overlap-pf256（带 `(off-s0)<=kWinSize` 保护和 pf128(21L) 预对齐）。
6. **工程方法**：按耗时分解小步提交、每个开关有单测/小基准（`tools/test_lcp_lab.cpp`、`test_mx4_reuse.cpp`、`check_token_prefix.cpp`）、固定 goal（“90% C32 target”）、variants A/B（newA/newB/oldA/oldB、repA/repB）和差分校验（pair01 ref/loop/front/back）。

## 5. 测量/客户端注意
- 文本 prompt 走 `/v1/chat/completions`（`enable_thinking:false`），`ids.py` 预分词直送 token ids 走 `/v1/completions`；预分词无额外收益（E2E 1,138 vs 文本 1,153）。
- 题目措辞影响 token 数：`actual code found above` → `code found above` 少 1 token（prompt 1,032,401→1,032,400），偶数 total 时尾更对齐，E2E +7~10%（`cut=1` 的对照发现）。
- 统计：p50/p95 TTFT、`e2e=sum(out)/wall`、`steady` 用 `/health.total_gen_tokens` 在 `active>=C` 的共同窗口算、`cached` 取最小；每个配置做 2–3 轮避免波动。

## 6. 已知坑 / 故障处理
- **偶发 10s fence 超时**：`direct_mme: scal_host_fence_counter_wait failed rc=-2 ... tag=submit_overlap_chain_after_hcl / wait_host_credits`（冷 1M prefill 偶发，~1/3 概率）；重跑即过，非配置问题。服务会退出并打印 FATAL，需重启。
- **buddyinfo 2MiB 块碎片**：起服前按 2.1 的 `POSIX_FADV_DONTNEED` 清理；`min(blocks)<16` 会失败。
- **设备占用/锁**：`/dev/accel` flock（`exec 9</dev/accel; flock -n 9`）；重启后 accel↔module_id 可能洗牌，需按 `hard_reset_cnt`/module 映射校验。
- **Engram mlock OOM**：stock self-test 在 440G 主机锁到 55/188.8GiB 失败；用 `--engram-residency off`（或确保 RAM 足够再 auto）。
- **切卡/独占**：正在跑的朋友测试会占满 8×96GB，不要并行起第二个；等 `hl-smi` 返回 8×768MiB。
- **微基准/对比**：`bench.py cold 1 32` 与 `bench.py 64 128`/`agent.py --concurrency 1,8,16`；结果写 `runs/<tag>/`，参考 `dev/runs/vector`/`dual-1954`。

## 7. 文件与来源
- 最新二进制（最终最快）：`/home/friend/gaudi-check-1222/fusion-2043/wave3500/goal3150/r12/build_t10/runtime/g2m`（sha `ffa32673…`，t10c/t10h/t10p 等）；历史较快：`goal3150/runtime-combined6/g2m`（dcbc1215）、`r12/build_t4/runtime/g2m`（a1ade7d0）、`dev/runs/{vector,dual,lab5}/g2m`（49b4be02 / b990a385 / a87e6c1b）；旧 best `17310a8d` 副本 `/data/evidence/1cat-repro-20261220/g2m_best_ov256_17310a8d`；朋友 goal3150 各轮日志在其 `fusion-2043/wave3500/goal3150/`（r12 含 t10a–p、probe28–31）。最终总结：`Gaudi2-DeepSeek-V4.1-g2m-朋友测试最终总结-20261224.md`。
- 朋友完整方法/结果存档：`C:\Users\ningzw\Documents\gaudi2-deepinfer-report\friend-gaudi-check-1222-dump\`（含 isolated 配置、server.sh、release.py、全部结果 JSON、dev-src git worktree）；方法文档 `friend-method-gaudi-check-1222.md`。
- 我们历史实验与对比：`Documents\1CatAI-DeepSeek-API-接入与41复现评估-20261220.md`（§8）；记忆 `AI-memory-Gaudi2-1CatRT-20261222.md`。
- 41 备份：`/home/ubuntu/gaudi2-notes`（含本总结/friend 方法/报告）；160 五 bare 仓与 GitHub `ningwei195255-png/gaudi2-deepinfer-1017-results`。
