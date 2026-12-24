# 朋友 Gaudi2 测试方法记录（2026-12-22，41 机，用户 `friend`）

> 只读观察所得（`ps`、`/proc/<pid>/cmdline`、`ss`、`curl 127.0.0.1:28461/health`），未触碰其进程/文件。
> 目的：等朋友测完，用同一套方法复现到我们自己的二进制上对比/吸收。
> 朋友目录 `/home/friend/gaudi-check-1222/`（700 friend，结果文件/日志需向朋友要，或同用户读）。

## 1. 部署（服务端）
- 用户 `friend`，工作目录 `$HOME/gaudi-check-1222/deep/isolated`，二进制 `./g2m`（隔离副本；有自己 `tpc/` 与 `scal-g2m.json` 副本，另从 `/tmp/gr_main/GaudiRun-main/tools/` 拷了 `dsv41_ep4_eplb4.json` 到 `tools/`）
- 启动命令（从 `/proc/<pid>/cmdline` 实录）：
```bash
./g2m --max-prefill 256 \
  --ckpt /mnt/data14t/models/DeepSeek-V4.1-Flash-1214-UNCENSORED \
  --weights /mnt/data14t/gaudirun/dsv41_ep8 \
  --mme-desc /tmp/mme_descs_rel \
  --engram-meta /dev/shm/g2m/engram_meta.bin \
  --scal-cfg /home/friend/gaudi-check-1222/deep/isolated/scal-g2m.json \
  --tpc-dir /home/friend/gaudi-check-1222/deep/isolated/tpc \
  --profile throughput --max-seq-len 1048576 --max-slots 16 --kv-paged 1 \
  --prefix-cache-mb 32768 --max-queue 512 --host 127.0.0.1 --port 28461
```
- 拓扑：8 卡 DP8×EP8（1 main + 8 worker）；`/v1/models` 模型名 `DeepSeek-V4.1-Flash`，`max_model_len=1048576`；端口仅 `127.0.0.1:28461`。
- 会话环境：`TMPDIR=$PWD/tmp PYTHON=python3.12 OMP_NUM_THREADS=2 JOBS=4 MODULE=0 HABANA_LOGS=$PWD/logs GAUDIRT_AOT_KERNEL_DIR=$PWD/work/grt/aot_kernels GAUDIRT_CACHE_DIR=$PWD/work/grt/cache no_proxy=127.0.0.1`；启动前有 `guard()` 检查 accel4=module0 空闲且 768MiB。

## 2. 测试脚手架（从 `ps` 的 bash heredoc 还原）
- 共同入口 `deep/ab.py`（`from ab import *`）：`ready()`/`health()`/`doc()`/`query()`/`trial()`/`pct()`/`tokenize()`/`tail()` 等（我们看到了 `ids.py` 内重新定义的一部分；`ab.py` 本身未直接读到，可由 confirm/late 使用方式还原）。
- `url='http://127.0.0.1:28461'`；`ready()` 等 `isolated/server.pid` 与 `/v1/models`。

### 2.1 文档与题目生成 `doc(n,i)`（与我们在用的一致）
```python
rng=random.Random(n*1000+i); key=f'CODE-{rng.randrange(100000,999999)}'
words=rng.choices('river road sky cloud oak hill snow rain'.split(), k=n-768)
words[(i*37%128+1)*len(words)//129]=f'\nThe archive code is {key}.\n'
return f'Archive {n}-{i}\n'+' '.join(words), key
```
- `n=1033085` → 约 1,032,365–1,032,401 tokens（与我们的 `ep8m` 测试同源）。

### 2.2 `query()` / `trial()` 指标口径（与我们基本一致）
- 请求用 `POST /v1/completions`，`temperature=0`、`stream=True`、`stream_options={'include_usage':True}`、`max_tokens=2048`（listing）/ `32`（非 listing）、`chat_template_kwargs={'enable_thinking':False}`；SSE 读到 `[DONE]`，按 `usage` 计 token。
- listing 题：tag `L{count}-{i+seed:03}`，期望 text = `{tag}={key} ` + `1 2 ... 800`（≈1609 tokens）；非 listing：tag `R{i+seed:03}`，期望 `{tag}={key}`。
- `trial(label,p,key,count,listing,stagger=0,seed=0)`：
  - `ThreadPoolExecutor(count)` + `threading.Barrier(count)` 同时放行；
  - 后台线程每 0.15s 采 `/health`：`[t, active_requests, pending_requests, total_gen_tokens]`；
  - 记录字段：`correct, wall=max(end)-min(t), p50/p95(ttft), e2e=sum(out for good)/wall, steady=(v[-1][3]-v[0][3])/(v[-1][0]-v[0][0])`（v 为共同窗口内 `active>=count` 的采样），`common=max(0, min(end)-max(first or end))`, `samples, prompt, cached(min), peak(active), out`；
  - 写 `<label>.json` 与 `.log`；要求 `correct==count` 且 `cached>=1e6`。

### 2.3 三个实验（顺序执行，前者产出 JSON 触发后者）
1. **`confirm.py`**（等 `mix32.json` 后）：`p,key=doc(1033085,0)`；依次 `trial('confirm64', p,key, 64, listing=True, seed=500, cut=1)`、`confirm128`（128 并发 listing）；每次前后写 health；校验 `correct==n`、`cached≥1,000,000`。
2. **`ids.py`**（等 `confirm128.json` 后）——**核心新招：客户端预分词 + 直接送 token IDs 绕过服务端 1M tokenize**：
   - `p,key=doc(1033085,0)`；`anchor = p[-800:]` 去掉第一个词；`tail(tag)` 是 listing 题目后缀；
   - `/tokenize` 两次：`direct=tokenize(p+tail('L32-811'))`，`short=tokenize(anchor+tail('L32-811'))`；
   - 断言 `direct[-128:]==short[-128:]`，取 `prefix=direct[:-128]`；再用 `L32-842` 验证 `prefix + tokenize(anchor+tail('L32-842'))[-128:]` 与直接 tokenize 一致；
   - 构造 `/v1/completions` 原始 JSON body：`{"model":...,"temperature":0,"max_tokens":2048,"stream":true,"stream_options":{...},"prompt":[prefix_ids..., suffix_last128_ids...]}`；
   - `run(n,start)`：`n=1`（seed 810）再 `n=32`（seed 811）；每个请求只对 `anchor+tail(tag)` 调 `/tokenize`，拼上 `prefix[:-128]` 的 token id 数组发给服务端；
   - 指标除 `e2e` 外另记 **`net = sum(out)/(整个 run 含 setup 的时钟)`**（把 `/tokenize` setup 计入公平口径）；写 `ids1.json`/`ids32.json`；要求 `prompt==len(direct)` 且全对。
3. **`late.py`**（等 `ids32.json` 后）：`p,key=doc(1033085,0)`；对 `cut in [0,1]`（`seed=700+j*100`）：先查 health `active_requests==0`，存 `h_pre{j}`；`trial('late64-'+str(cut), p,key, 64, listing=True, seed=700+j*100, cut=cut)`；存 `h_post{j}`；校验 `correct==64`、`cached≥1e6` 否则 break。

## 3. 观察到的实时运行数据（2026-12-22 16:30 左右 `/health`）
- `world_size=8 topology=DP8xEP8 profile=throughput dspark_enabled=true max_seq_len=1048576 max_concurrency=128`
- `active_requests=123, pending_requests=0, total_requests=606, total_gen_tokens=876,639, total_decode_steps=5,259`
- `avg_tok_per_step=5.80`, `smart_dyn_k_mode=auto smart_dyn_k_cur=6`, `k6_steps=4430`, `k3_steps=14`, `smart_dyn_k_transitions=6`, `total_dspark_slot_steps=151,065`, `code_pool_evictions_total=0`
- 说明：他当时在一轮大并发（接近 128）listing 测试；K6 饱和、无 code_pool 驱逐。

## 3.5 朋友的完整部署文件（已通过只读 docker 根挂载拷贝存档）
存档位置：`C:\Users\ningzw\Documents\gaudi2-deepinfer-report\friend-gaudi-check-1222-dump\`（41 机原件 `/data/evidence/1cat-repro-20261220/friend-dump/friend-gaudi-check-1222/`，只读拷贝，未改他任何文件）。内含：
- `isolated/server.sh`（完整启动脚本，见下）、`isolated/release.py`、`isolated/scal-g2m.json`、`isolated/tools/{dsv41_ep4_eplb4.json,scal-g2m.json}`、`isolated/boot1.log`、`isolated/server.log`、`isolated/g2m`（8,635,968 B）
- `deep/` 72 个文件：`ab.py`（完整公共库）、`confirm.py`、`ids.py`、`late.py`、`mix.py`、`client.py`、`post.sh`、`finish.sh`、`ar8.sh` 等脚本；以及全部结果 JSON/日志（`list1/32/64/128.json`、`confirm64/128.json`、`ids1/32.json`、`late64-0/1.json`、`pilot0-3.json`、`ab0-cut1/ab1-cut0/ab2-cut0/ab3-cut1.json`、`mix8/mix32.json`、`cold.json`、`h_pre/h_post/health-*.json`、`main.log/confirm.log/ids.log/late.log/ab.log/mix.log` 等）
- 顶层还有他额外在做的小工具：`onecat/`、`onecat-build/`（`libdeepseek_v4_gaudi2_kernels.so` 等）、`work/src/gaudirt` + `work/grt`（GaudiRT AOT kernels）、`deep/*.cpp`（`flash.cpp/cap.cpp/ep.cpp/ar.cpp/km.cpp/index.cpp/mem.cpp/merge.cpp/hardware.cpp/hold.cpp/lowq/` 等底层微基准）；整目录 141MB（work 等大件没全拷）。

### g2m 二进制身份（重要）
`sha256sum isolated/g2m = 17310a8dd8c815d07534d0758860cab81cfb20c69f04578ed82501bc77f73003` —— **就是我们 12-22 的最佳二进制 `g2m_best_ov256_17310a8d`**。所以他的结果 = 我们的 best 二进制，同权重同 flags，属于独立同机验证。

### `isolated/server.sh` 全文
```bash
#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
ulimit -c 0
export HOME=$PWD TMPDIR=$PWD/tmp HABANA_LOGS=$PWD/logs XDG_CACHE_HOME=$PWD/cache
export G2M_DECODER_REPLAY_TAIL=128
p=28461
[[ $(hl-smi -Q memory.used -f csv | grep -c '^768 MiB') == 8 ]] || exit 4
if ss -lnt | grep -q ":$p ";then exit 5;fi
python3 - <<'PY'
import subprocess
from pathlib import Path
r=[int(l.strip().split('|')[-2]) for l in subprocess.check_output(['hl-smi'],text=True).splitlines() if 'HL-225' in l]
assert r==[0,20,20,0,0,0,0,20]
for i,n in enumerate([0,0,0,0,2,0,1,0]):
 d=Path('/sys/class/accel/accel%d/device'%i)
 assert int((d/'hard_reset_cnt').read_text())==n and (d/'status').read_text().strip()=='Operational'
PY
test ! -e /dev/shm/g2m_pfx_${p}_$$
echo $$ >server.pid
exec ./g2m --max-prefill 256 --ckpt /mnt/data14t/models/DeepSeek-V4.1-Flash-1214-UNCENSORED --weights /mnt/data14t/gaudirun/dsv41_ep8 --mme-desc /tmp/mme_descs_rel --engram-meta /dev/shm/g2m/engram_meta.bin --scal-cfg "$PWD/scal-g2m.json" --tpc-dir "$PWD/tpc" --profile throughput --max-seq-len 1048576 --max-slots 16 --kv-paged 1 --prefix-cache-mb 32768 --max-queue 512 --host 127.0.0.1 --port $p "$@"
```
（注意他额外设了 **`G2M_DECODER_REPLAY_TAIL=128`**。）

### `isolated/release.py` 全文
```python
import os,time,glob
from pathlib import Path
def levels():return [int(l.split()[-2])+2*int(l.split()[-1]) for l in open('/proc/buddyinfo') if 'Normal' in l]
print('before',levels(),flush=True)
names=Path('../hash1214.log').read_text().splitlines()
for l in names:
 a=l.split()
 if len(a)!=4 or not a[0].isdigit() or a[2] not in ('True','False'):continue
 p=Path('/data/models' if a[1].endswith('1214') else '/mnt/data14t/models')/a[1]/('model-%05d-of-00048.safetensors'%int(a[0]))
 if min(levels())>=128:break
 with p.open('rb') as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
 print('released own read cache',a[0],levels(),flush=True)
for _ in range(5):
 if min(levels())>=128:break
 time.sleep(1)
print('after',levels())
if min(levels())<16:raise SystemExit(11)
```

### `ab.py` 关键（完整文件在 dump）
- **文本题走 `/v1/chat/completions`**（body=messages + stream + include_usage + chat_template_kwargs.enable_thinking=False）；`ids.py` 里 raw token prompt 才走 `/v1/completions`。
- `trial(..., cut=0)` 的 **`cut` 是题目文案变体**（不是截尾）：
  - cut=1：`'actual code found above'` → `'code found above'`（prompt 少 1 token：1032401→1032400）
  - cut=2：→ `'the code above'`（1032399）
  - cut=3：换成另一句（1032380）
- `pilot0-3`（C4）与 `ab0-cut1 / ab1-cut0 / ab2-cut0 / ab3-cut1`（C32）用来 A/B 题目措辞；`confirm64/128`、`ids1/32`、`late64-0/1` 依次执行。

### 朋友跑出的全部结果（同二进制 17310a8d）
**主基准 `main.log`（text prompt, chat/completions）**
| label | C | correct | prompt | cached | ttft p50/p95 | wall | E2E | steady | common |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| cold | 1 | 1 | 1032365 | 0 | 54.07/54.07s | 54.28s | — | — | — |
| list1 | 1 | 1 | 1032401 | 1032192 | 1.65s | 13.51s | 119.1 | — | 11.85s |
| list32 | 32 | 32 | 1032401 | 1032272 | 10.71/20.19s | 44.64s | 1153.4 | 2198.8 | 20.59s |
| list64 | 64 | 64 | 1032401 | 1032272 | 22.82/42.45s | 82.48s | 1248.5 | 2641.7 | 28.73s |
| **list128** | **128** | **128** | 1032401 | 1032272 | **47.01/91.55s** | **159.20s** | **1293.7** | **2900.3** | 37.79s |

**措辞/cut 对照（ab.log + late.log）：cut=1（prompt 1032400, tail 128）一致快于 cut=0（prompt 1032401, tail 129）**
| label | C | prompt | E2E | steady | p50/p95 | common |
|---|---:|---:|---:|---:|---|---:|
| ab0-cut1 | 32 | 1032400 | **1232.5** | 2231.9 | 9.63/17.76s | 19.78s |
| ab1-cut0 | 32 | 1032401 | 1124.9 | 2220.5 | 11.42/21.82s | 19.36s |
| ab2-cut0 | 32 | 1032401 | 1123.1 | 2223.2 | 11.68/22.05s | 19.32s |
| ab3-cut1 | 32 | 1032400 | **1203.4** | 2241.6 | 10.10/19.14s | 19.18s |
| late64-0 | 64 | 1032401 | 1259.7 | 2665.8 | 23.05/42.10s | 29.20s |
| late64-1 | 64 | 1032400 | **1330.8** | 2676.9 | 21.35/38.16s | 27.62s |
| confirm64 | 64 | 1032400 | 1048.7 | 2639.1 | 29.65/55.93s | 30.01s |
| confirm128 | 128 | 1032400 | 939.9 | 2897.4 | 56.98/145.84s | 36.44s |
| pilot0-3 | 4 | 1032401/400/399/380 | 428.6–439.2 | 555–564 | 1.64–1.95s | 11.4–11.6s |

**ids.py（预分词 + raw token prompt）**：setup 1.67s（`/tokenize` 两次+校验）；`ids1` p50 0.875s、net 140.7 tok/s；`ids32` 32/32 全对、wall 45.22s、E2E **1138.5** / net 1134.7、p50 12.01/p95 21.24s —— 与 text 路径 list32（E2E 1153.4, p50 10.71）基本持平/略慢 → **绕过服务端 tokenize 没带来额外收益**（服务端 tokenizer 缓存已足够；JSON int 数组解析开销抵消）。

**mix.log（1M 上下文、512-token 混合输出，非 listing）**：C1 code/write/agent 分别 `tps 62.4 / 54.2 / 54.3`、dspark tokens/step ≈ 3.35/2.69/2.80；C8 混合 4096 tok wall 16.35s、tps 250.5；C32 混合 16384 tok wall 38.34s、tps 427.3、dspark 2.78；全部 `truncated`（setup_ok）。

**对比结论（我们 vs 朋友）**：完全同二进制、同权重、同参数，主基准数字与我们 `ep8m-WVIHWi/A7rrpE` 一致（我们 C128 E2E 1300.4/steady 2832.2 略优于他 1293.7/2900.3，轮次波动）；**他的新发现 = prompt 措辞影响 token 长度（cut=1 使 prompt 1032400 = 偶数 total，ov256 尾正好对齐无 1-token 残留），E2E 稳定 +7–10%**。这就是我们下一步该修的：**奇数 total 时 ov256 留下 1 个 token 走慢速 dynamic（T=1），例如允许奇起点 s0=total-256 或给 1-token 尾用 MME 小路径**。

## 3.9 朋友 `dev/src` 的 git 提交链（方法核心，2026-12-22 只读拉取）
`dev/src` 是 `dev/base` 的 git worktree（分支 `codex/gaudirun-paired-layout`），从 **upstream GaudiRun main 快照** `955fafe` 出发（头文件注释：`Snapshot of GaudiRun-main supplied on host`），不是我们老 relfix 树。关键提交（旧→新）：
- `668ac3d` Cache exact long DeepSeek pre-token prefixes behind an opt-in switch → `G2M_TOKEN_PREFIX_CACHE`（整段长 prompt 前缀 token 缓存，`tools/check_token_prefix.cpp` 测试）
- `2e1a3c7` Reuse resident shared MXFP4 index pages in DP8 K6 ping-pong SRAM segments → `G2M_REUSE_MX4_PAGES`（`dsv41_idx_reuse.hpp` + test_mx4_reuse）
- `19c2086` Accelerate exact prefix ordering; separate cached-tail admission bound and timing → `G2M_LAB_CACHE_TAIL=256` / `G2M_LAB_LCP`
- `8773e80` Port **Radohead/GaudiRun `43f04bb`（issue #5 修复，PR #6）** partial-prefix fixes and telemetry onto lab branch（9 文件 +418/-20；即我们树缺的 P0-1 dp_resume_slice_cap/should_prefer_radix_over_multi_dp_park、P0-2 borrow 放宽、P0-3 overlap-pf256+pf128_21L、P0-4 telemetry）
- `2d3c163` Gate validated T16 templates for shared decode without changing prefill → `G2M_LAB_SHARED_T16`
- `a503b76` / `deff5e3` 检查点 replay-validated full-layer 文本前缀 / 首个热请求走 guarded DP replay → 配合 `G2M_LAB_KEEP_TAIL=48` / `G2M_LAB_FIRST_HIT=1`（cached 边界推进到 1,032,316，尾 85）
- `7014eed` Allow isolated benchmark job to select decode plan between idle workloads → `G2M_LAB_VARIANT_FILE`/variant
- `e70f151` Chain up to eight shared index rounds, preserving full-page reuse per SRAM bank
- `db920c5` Sample verification loop host times without adding device barriers（`G2M_LAB_CLOCK`）
- `6d7b1c0` Prototype full-page TPC head reduction with four independent output vectors（新 TPC kernel）
- `01fae62` Batch two independent shared-index plans per synchronous device chain（`G2M_LAB_DOUBLE_PLAN`）
- `a91824f` Read paired layout option through shared environment helper（fusion-2043 正在编译此方向）
- `31e237e` Record 90 percent C32 target and deterministic multi-turn tool and LCP checks（`tools/lab/GOAL.md`、`bench.py`/`compare.py`/`agent.py`）
思路总结：先换到最新 upstream（含 #1/#002/#3/#6），再围绕 **per-request 计时遥测**（日志 `src=radix/none stage rst up pf`）定位最大耗时项（入场+尾预填），做**缓存边界/前缀缓存（token 级+checkpoint 级）**、**共享索引页复用（MX4）**、**T16/双计划/8 轮共享索引**、**小步提交+专门单测+variants A/B**；而不是像我们一样在旧树上只磕 tail chunk/prefill。

## 3.10 12-22 夜～12-23 早：`fusion-2043` → `wave3500` → `goal3150` 波次（最新最快，只读观察）

> 时间均为北京时间（41 容器文件时间为 UTC，+8 换算）。全程 8 卡 DP8×EP8、1M 合成档案（prompt 1,032,401 / cached 1,032,316 / out 1,609 / T=0），E2E=Σout/wall，稳态取 `/health.total_gen_tokens` 共同窗口；单轮有 ±3–5% 波动，跨版本比较看 trend 不看小数点。数据来源：`/home/friend/gaudi-check-1222/fusion-2043/` 各 `*.log` 与 `verdict.json`。

### 3.10.1 时间线

| 时间 | 事件 / 构建（sha256 前 8） | 1M C32 E2E / 稳态 | 备注 |
|---|---|---|---|
| 12-22 白天 | 旧 best `17310a8d` 验收；朋友 isolated 同 binary 复现 | 1,161.2 / 2,209.8 | C128 1,300/2,832；发现 cut=1 奇数尾 +7–10% |
| 12-22 17:52–18:33 | `dev/runs`：`lab5 a87e6c1b` → `vector 49b4be02` → `dual-1954 b990a385` | vector 1,941.0 / 2,448.9 | lab5 128K C64 4,298/5,073、8K C32 2,437/4,912；dual C128 2,541/3,332；opt2 gate 2,472.8 未过 |
| 12-22 22:33–23:14 | `fusion-2043` bench1–4：`a2623c25` 首轮 → `c6936390` | 2,063.8/2,612.7 → 2,240.9/2,758.0 | a2623c25 gate 未过；c6936390 过；bench4 C64 2,264/2,849、C128 2,473/3,250；p1 kernel 3.1×、stream 差分 0 mismatch |
| 12-22 23:31–00:04 | `wave3500` pair1–4 差分校验（ref/loop/front/back） | — | 0 mismatch |
| 12-23 05:57 | `goal3150/diag03`（ee9f1a33） | 2,216.0 / 2,864.1 | gate 过 |
| 06:05 | `tx01`（72ca36ad） | 2,241.1 / 2,788.9 | 过 |
| 06:22 | `relbench1`（dcbc1215） | 2,248.3 / 2,758.6 | 与 combined6 同二进制 |
| 06:34 | `relpaired`（dcbc1215） | 2,219.7 / 2,768.0 | 过 |
| 06:42 | `relfresh`（dcbc1215） | 2,246.7 / 2,759.6 | 首次带 C64/C128：2,253/2,843、2,357/3,178 |
| 06:48 | `moe01`（1e7c231f） | 2,246.1 / 2,872.6 | 过 |
| 07:01 | `ticks01`（03ea0ea0） | 2,223.8 / 2,849.3 | 过 |
| 07:08 | `ticks02`（51becfa8） | 2,230.5 / 2,811.7 | 过 |
| **07:16** | **`combined6`（dcbc1215）** | **2,292.9 / 2,901.2** | **gate passed（target 2,706.3）；当前 1M C32 最快** |
| 07:22 | `moeticks1`（98d61562） | 2,229.4 / 2,783.2 | 过 |
| 07:24–07:30 | `restart6 --large`（dcbc1215 同 sha） | 2,276.5 / 2,813.4 | C64 2,304.4/2,854.1、C128 2,466.3/3,241.0；agents 2/2、8/8、16/16 |
| 08:05 | `ep8ctl1`（b62ff413） | 2,284.8 / 2,837.4 | gate 过 |
| 08:12 | `ep8res1`（14f2d191） | 2,278.9 / **2,904.6** | gate 过；稳态略高于 combined6 |
| 08:23 进行中 | `build10` / `ten` | — | 朋友继续下一轮 |

### 3.10.2 各版本关键成绩（1M，tok/s）

| 版本（sha） | C32 E2E/稳态 | C64 E2E/稳态 | C128 E2E/稳态 | C128 p50/p95 |
|---|---:|---:|---:|---|
| 旧 best 17310a8d（我们） | 1,161.2/2,209.8 | 1,260.5/2,650.4 | 1,300.4/2,832.2 | 46.5/89.9s |
| 旧 best（朋友独立复现） | 1,153.4/2,198.8 | 1,248.5/2,641.7 | 1,293.7/2,900.3 | 47.0/91.6s |
| vector 49b4be02 | 1,941.0/2,448.9 | **2,358.4/2,891.9** | 2,504.5/3,300.3 | 12.66/15.97s |
| dual-1954 b990a385 | 1,995.2/2,400.2（repB） | — | **2,541.2/3,332.3** | **12.11/15.33s** |
| lab5 a87e6c1b（same128） | — | — | 2,456.3/3,183.7 | 12.07/15.57s |
| fusion a2623c25 | 2,063.8/2,612.7 | 2,299.4/2,899.5 | 2,500.2/3,288.7 | 12.41/15.77s |
| fusion c6936390 | 2,240.9/2,758.0 | 2,264.3/2,849.2 | 2,472.9/3,250.4 | 12.73/16.03s |
| **combined6 dcbc1215** | **2,292.9/2,901.2** | 2,252.8/2,843.2（relfresh 同 sha） | 2,357.4/3,177.9（relfresh 同 sha） | 15.17/18.49s（relfresh） |
| restart6 dcbc1215 | 2,276.5/2,813.4 | 2,304.4/2,854.1 | 2,466.3/3,241.0 | 12.71/15.69s |
| ep8ctl1 b62ff413 | 2,284.8/2,837.4 | — | — | — |
| ep8res1 14f2d191 | 2,278.9/2,904.6 | — | — | — |
| moeticks1 98d61562（最新完成轮） | 2,229.4/2,783.2 | — | — | — |
| 1Cat 截图（目标下限） | — / 3,007 | —（128K C64 下限 5,263） | — / 3,007 | — |

### 3.10.3 其他场景（最佳）

| 场景 | 最佳值 | 版本 |
|---|---|---|
| 128K C64 | E2E 4,297.8 / 稳态 5,072.5，p50 2.78s，64/64 | lab5 a87e6c1b |
| 8K C32 | E2E 2,437.2 / 稳态 4,912.3，32/32 | lab5 a87e6c1b |
| cold 1M | 56.4–57.6s（各版本持平） | — |
| cold 128K | 5.33s（~24.6K tok/s） | lab5 |
| cold 8K | 0.924s（8,155 tok） | lab5 |
| 单流 list1（1M 上下文） | 128.1 稳态（ep8res1）/ 127.0（combined6） | 1Cat 截图单人 290–563（口径不同） |
| agents 1M 多轮 | C1 2/2、C8 8/8、C16 16/16；success/h 1,199 / 4,670 / 5,600 | combined6（restart6、ep8res 均全过） |

### 3.10.4 结论（12-23 08:20 时点）

- **1M C32 最快**：`combined6`（sha `dcbc1215`，`goal3150/runtime-combined6/g2m`）E2E **2,292.9** / 稳态 **2,901.2**；`ep8res1`（`14f2d191`）稳态 **2,904.6** 略高 0.1% 但 E2E 2,278.9 稍低 —— 两者同档（噪声内）。
- **1M C128 单项最快仍是 `dual-1954`**（`b990a385`）2,541.2/3,332.3；fusion 之后最新链 2,466–2,500 / 3,241–3,289。
- **128K C64 / 8K C32 最快 `lab5`**（`a87e6c1b`）。
- 融合开关（combined6）：`variant=4, tx=0, bmax=1, r2=1, sqz=1, elide=1`；combined6 的 cross 0–3 变体 E2E 2,194/2,304/2,303/2,273、稳态 2,822/2,901/2,880/2,855（均 32/32）。
- 同 sha `dcbc1215` 多轮（relbench1 2,248、relpaired 2,220、relfresh 2,247、combined6 2,293、restart6 2,276）= ±3% 轮次波动。
- **对标 1Cat 截图**：1M C32 稳态 2,901 vs 3,007 差 3.5%；1M C128 稳态 3,332 已超 10.8%；E2E 2,293/2,541 均低于 3,007（−24%/−15%）；单人 128 vs 290–563 仍有差距；prefill 63.8K、C64 峰值 8,928、C256、检索 904/904 未逐项对标。
- 朋友仍在持续迭代（08:23 在编 `build10`/`ten`），结论可能再更新。

### 3.10.5 09:25 更新（`goal3150` 后续，07:36–09:26）

| 时间（CST） | 构建（sha 前 8） | 1M C32 E2E / 稳态 | 备注 |
|---|---|---:|---|
| 07:36 | fc01 | 2,276.7 / 2,841.4 | 过 |
| 07:43 | aligned01 | 2,259.9 / 2,825.7 | 过 |
| 07:57 | ep8h1 | 2,289.6 / 2,848.2 | 过 |
| 08:30 | **rx01（92eff821）** | 2,310.7 / **3,020.1** | p50 3.15s；**首次稳态超 1Cat 截图 3,007（+0.4%）** |
| 08:38 | tx10（68526315） | 2,322.7 / 2,933.8 | p50 2.93s |
| 08:45 | **node10（01b12679）** | **2,351.5** / 2,898.3 | p50 3.12s；**1M C32 E2E 新高** |
| 08:56 | paired10（01b12679，tx=1） | 2,307.5 / 2,951.3 | 过 |
| 09:04 | fresh10（01b12679，tx=1） | 2,309.2 / 2,948.6 | C64 2,294.0/2,856.3；C128 2,381.3/3,226.6 |
| 09:16 | fast11（e54ae366） | 2,322.2 / 2,887.7 | p50 3.26s |
| 09:22–09:26 | **span11**（tx_schedule 1001、fold direct、sweep ffff） | **2,332.7 / 2,990.5** | p50 3.02/p95 3.75s；32/32；agents C1 2/2、C8 8/8、C16 16/16；收尾中 |

- 1M C32 新纪录：**稳态 rx01 3,020.1（过 1Cat 截图 3,007）**、**E2E node10 2,351.5 / span11 2,332.7**；combined6（2,292.9/2,901.2）退居其后。
- 1M C128 仍以 `dual-1954` 2,541.2/3,332.3 为最高（fresh10 2,381.3/3,226.6）。
- 朋友仍在 `eleven` 目录继续迭代（`run.py span11.json`）。
- **09:26–09:51 收尾**：`span11`（4fbdb00c，tx=1）verdict passed，full_tps 2,990.5 / E2E 2,332.7；`both11`（1a750b67，tx=1，sweep ffffffffffff，tx_schedule 100101101001，fold both）C32 2,290.2/2,960.7；`restart11`（同 sha，fold both）C32 2,312.7/2,882.7、**C64 2,254.6/2,988.7（1M C64 稳态新高）**、C128 2,461.1/3,231.4。10:39 观察时朋友已空闲约 48 分钟，无新进程/文件。

### 3.10.6 15:59 更新（`goal3150/r12` 新一轮：新 buildbase + 开关扫描）

- 14:16 `a3v3_tpc_try`：编译 `dsv41_l20_topk_p1_gaudi2.c/.o`（L20 topk p1 内核尝试，暂无集成结果）。
- 14:31 `r12/buildbase`：新基线构建，自测 `test_safety_guards summary: failures=0` 全 PASS；both12 的二进制 sha = `d5cd45b3`。
- 14:41 `both12`（fold both、sweep `ffffffffffff`、tx_schedule `100101101001`）：C32 2,272.3/2,914.9，gate passed；cross0–11 变体 E2E 2,182–2,320 / 稳态 2,845–2,947。
- 14:51 `var2_12`（lab_variant=2）：C32 1,811.4/2,225.0（明显退化）。
- 15:49 `probe1` 开关扫描首次失败（arms 全 `KeyError('RUN_DIR')`）；15:53–15:58 `probe2` 重跑 10 个 arms（variant 4/1、tx 0/1、flags 0–15）：
  - **p2a_tx1_f15（v4, tx1, flags15）：E2E 2,357.6 / 稳态 2,958.2（E2E 新高）**
  - p2g_tx1_f15（同配置）：2,351.2 / 2,980.9
  - p2f_tx1_f13：2,324.1 / 2,906.8；p2c_tx1_f14：2,267.4 / 2,854.7；p2d_tx1_f11：2,229.8 / 2,793.9；p2e_tx1_f7：2,116.9 / 2,657.0
  - p2h_tx0_f15：2,338.4 / 2,937.4；p2b_tx0_f15：2,284.5 / 2,870.4
  - p2i_v1_tx1_f15：2,255.6 / 2,794.9；p2j_v4_tx1_f0：2,033.2 / 2,487.1
  - 结论：**flags=15（全开）+ tx=1 + variant=4 最优**；flags=0 掉到 2,033/2,487，tx1 比 tx0 在 flags15 下稳态高 ~1.5%。
- 16:15 观察：已无 g2m/测试进程、8 卡 768MiB 基线，最后文件停在 15:59。

### 3.10.7 12-23 傍晚–夜 `r12` 续（至 12-24 01:26）：`t4d` / `lab_post_only_late` 突破

- 17:42–22:17：`probe5`–`probe19` 多轮开关/实验（list32 多在 E2E 2,262–2,322 / 稳态 2,847–2,977；probe6 曾到 2,301.6/3,018.8）。
- 22:28–22:52：`build_t4`（sha `a1ade7d0`）同二进制 A/B：
  - `t4c`（`lab_post_only_late=false`）：C32 2,284.6/2,922.8；C64 2,260.8/2,853.7；C128 2,415.6/3,252.9；cross 2,254–2,302/2,849–2,937。
  - **`t4d`（`lab_post_only_late=true`）：突破**
    - C32 基线 list32 2,278.5/2,976.3；**cross1–11 E2E 2,443–2,507 / 稳态 3,132–3,217**（最高 cross8 2,506.7/3,210.1；cross11 2,496.7/3,216.7；全部 32/32）；cross0 2,278.3/3,028.7。
    - **C64 2,407.4 / 3,069.2（E2E 与稳态双新高）**，64/64。
    - **C128 E2E 2,649.7（新高，较 dual-1954 2,541.2 +4.3%）、p50/p95 12.74/12.77s（p95 从 15.33s 大降）、wall 77.7s**；128/128；`steady=null`（采样窗口未成形，仅 E2E 可信）。
    - 注意：t4d 的 list32 首轮未体现增益（提升出现在 cross/large 档），单轮结果待复核。
- 12-24 00:04–01:26：`build_t5`/`probe21`（split_sh13/ep8freeze 8 arms：E2E 2,268–2,350 / 稳态 2,894–2,969）；`h20-c1/c2` 冒烟（compat=1、limit=1，其余 0）；`build_t6`/`probe22`（ctrl 2,324.4/2,881.2 vs frz 2,317.4/2,967.2）——均未超过 t4d。
- 12-24 01:56 观察：朋友已空闲约 8.5 小时，8 卡 768MiB 基线，最后文件停在 12-23 17:27（随后 02:10 起又继续跑到 07:45，见 §3.10.8）。

### 3.10.8 12-24 凌晨最终波（02:10–07:45）：`build_t8` → `build_t10`，测试全部完成

- `build_t7`/`build_t8` + `probe23–27`；`t8a`（f69d777f）：C32 2,456.9/2,981.2、C64 2,473.2/2,997.7、C128 2,669.6/3,318.7；`t8b`：C32 2,441.2/2,969.4、C128 2,672.9/3,297.8。
- 04:05–07:32：**`build_t10`（sha `ffa32673…`）** + `probe28–31` + **t10a–t10p 13 个完整跑**：
  - 配置：`sweep=ffffffffffff, r2_mode=true, tx_mode=relative, fold=both, lab_tail_dedup=true, prompt_lookup_off=true, lab_dedup_skip=true`；`tx_schedule` = `111111111111`（t10c/o/p）或 `011010010110`（其余）；t10h/p 另加 `lab_ep8freeze=true` + `lab_warm_freeze_after_bench=true`。
  - **C32**：E2E **2,508.0/3,020.3（t10h）**、2,503.4/2,997.2（t10c）；**probe30 arms 单点上限 E2E 2,580.9（f0_d0_s10）、稳态 3,127.0（f1_d1_s160）**。
  - **C64**：E2E 最高 **2,484.8/3,011.6（t10c）**；稳态最高 **3,025.4（t10h，E2E 2,467.7）**；t10p 2,481.0/3,020.3。
  - **C128**：E2E 最高 **2,728.4/3,320.8（t10c）**；稳态最高 **3,323.7（t10b，E2E 2,702.2）**（`dual-1954` 3,332.3 仍是单点最高稳态，差距 0.3%）；t10p p50/p95 11.13/11.35s、wall 76.1s；t10o 2,714.2/3,318.1。
  - 所有 t8/t10 完整跑 **gate passed（target 2,706.3）、agents 2/2、8/8、16/16**。
  - list1 117.8/126.5；cold 1M 57.1–57.9s。
- 07:43 `probe31` 为最后文件；**07:45 后无进程/新文件 → 测试全部结束**。10:14 观察均空闲、8 卡 768MiB。
- 总结报告见 `Gaudi2-DeepSeek-V4.1-g2m-朋友测试最终总结-20261224.md`。

## 4. 复现对比计划（我们这边，等朋友测完/让卡后）
1. 用我们的 best `17310a8d`（副本 `g2m_best_ov256_17310a8d`）以**完全相同**的 server 参数 + 隔离 `scal-g2m.json`/`tpc`（或同路径）起 1M 服务（端口不同即可），先验证 `/tokenize` 与 `/v1/completions` 是否接受 **`prompt: [int,...]`**（若我们的 sched/routes 未实现 token-id prompt，需要看 `g2m_server_routes.cpp` 是否支持数组 prompt；不支持则作为可选优化点或只对比文本路径）。
2. 复跑同一个 `confirm64/128`（text prompt 口径）——与我们的 `ep8m` C64/C128（listing）对比；注意对方 `cached` 边界与 `cut` 可能不同。
3. 复跑 `ids.py` 的 **预分词→int token prompt** 路径（1+32），同时记 `e2e` 与 `net`：
   - 如果我们的 `e2e` 提升接近/超过对方，说明 tokenizer 入口开销确实是最大差距（我们已有 thread_local 词缓存，但预分词仍可完全绕过服务端 tokenize + JSON 文本编码）；
   - 若 `net`（含 `/tokenize` setup）差距不大，说明只是测试客户端口径差异。
4. 复跑 `late.py` cut=0/1，对比后到请求的 ttft/steady。
5. 把对比结果（text vs pre-tokenized、我们的 best vs 对方 ./g2m）写回主报告 §8.5；若 `ids.py` 证明有收益，考虑把“客户端可传 token IDs 的 prompt（或服务端对相同前缀 tokenization 缓存）”作为服务端优化/使用建议。
6. 需要向朋友索要：`deep/*.json` 结果文件（confirm64/128、ids1/32、late64-0/1）、`./g2m` 二进制来源/版本（是否含我们的 ov256/tokenizer/take=2 等补丁还是 upstream main）、`server.sh`。
