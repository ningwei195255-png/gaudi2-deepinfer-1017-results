# 1CatAI DeepSeek-V4.1-Flash API 接入与 41 机复现评估（2026-12-20）

## 0. 摘要

- **服务**：`http://api.1catai.com`（New API v1.0.0-rc.53 网关 + nginx），模型 `DeepSeek-V4.1-Flash`，分组 **`G2-Deepseekv4.1-flash`**（G2=Gaudi2），**免费**（model_ratio/model_price/completion_ratio 全 0），key 任意注册可取。
- **接入**：251 本机 OpenCode 新增 provider **`1catai`**（`~/.config/opencode/opencode.json`，备份 `*.bak-1catai-20261220`），服务 API `/api/provider` 确认 enabled，`opencode run` 端到端出字 ✓。
- **速度**（streaming 实测）：端到端 wall **271 tok/s**（1064 tok 含 thinking；网关口径 354）、decode 段 **337-420 tok/s**、nothink **302 tok/s**、TTFT 小 prompt **54-122ms**（网关 frt）、prefill **20.4K tok/s**（23K prompt）/ **35.3K**（50K prompt）、tools ✓、temp/top_p ✓、max_tokens ≥32K ✓、prefix cache ✓（`cached_tokens`）。
- **关键坑**：服务有**冷 prompt ≥200K token 拒绝**守卫（"Cold prompt too large … Warm prefix sessions remain supported"），而 OpenCode 全工具面（rea 207 个工具 ≈ 210K token schema）冷启动 = 266K → 被拒。**关掉 rea 即通**（~50-60K）。守卫字符串不在 repo（e2266e0）也不在 wright/gaudirun → **1Cat 私有部署层**（New API 补丁或私有中间件）。
- **41 机复现**：**能，而且大部分组件已在盘上**——
  - **速度等价已实证**：41 机 wright + DSpark-3 + FP8KV 短上下文 **C1 248.8 tok/s** ≈ 1Cat API 的 250-270（12-19 报告实测）。
  - **全套 1Cat 栈**：11-08 已建 **TP4×PP1 完整安装**（`/data/evidence/tp4-comparison-20261108-144202/community-installation-wrapper-fixed/`，4.2G，plugin_commit=**e2266e0**=GitHub main 头）+ prepared 权重 648G + sidecars 5G + 12-16 重建的 kernels/bridge；11-10 最后一次跑停在 **Worker_TP3 启动失败**。补上这一步 = 完整复现。

---

## 1. 服务画像

| 项 | 值 | 来源 |
|---|---|---|
| 网关 | New API v1.0.0-rc.53，nginx/1.24.0 (Ubuntu) | 响应头 `X-New-Api-Version` |
| 模型 | `DeepSeek-V4.1-Flash`（唯一），supported_endpoint_types=[openai] | `/v1/models` |
| 分组 | `G2-Deepseekv4.1-flash`（+default/vip），auto_groups=[default, G2-…] | `/api/pricing` |
| 定价 | **ratio 全 0 = 免费**；USD 汇率 7.3 | `/api/pricing`、`/api/status` |
| 注册 | register_enabled=true，密码登录开 | `/api/status` |
| 后端硬件 | **Gaudi2**（分组名 G2；1Cat 自建 Gaudi2 集群 dx.1catai.com:53852/rental） | 推断+README |
| 用户账号 | ningwei.ning@southgis.com，**role=user**（非 admin，看不到 channel 配置） | Cent Browser localStorage（base64 片段） |

后端栈（证据链，见 §4）：**1Cat-vLLM-Gaudi `vllm_gaudi.entrypoints.deepseek_v41`**（TP4×PP1 认证契约 + DSpark + prefix cache）→ `serve_deepseek_v41_api.py` 隧道（loopback 18552→公共 18553）→（私有 cold-guard 层）→ New API。

## 2. OpenCode 接入（251）

`opencode.json` 新增（备份 `opencode.json.bak-1catai-20261220`）：

```json
"1catai": {
  "npm": "@ai-sdk/openai-compatible",
  "name": "1CatAI DeepSeek (Gaudi2)",
  "options": {
    "baseURL": "http://api.1catai.com/v1",
    "apiKey": "sk-DCzc…A3be7p1ABXa"
  },
  "models": {
    "DeepSeek-V4.1-Flash": {
      "name": "DeepSeek-V4.1-Flash (1CatAI Gaudi2)",
      "tool_call": true,
      "limit": { "context": 1048576, "output": 32768 }
    }
  }
}
```

验证：
- 服务 API `GET /api/provider`（Basic `opencode:<service.json password>` @ 127.0.0.1:28894）→ `1catai` enabled ✓
- `opencode run -m 1catai/DeepSeek-V4.1-Flash`（rea off）→ 正常出字 ✓（"张量并行就是把单个张量…"）
- **rea on 时冷启动 266,335 uncached tokens → 服务端 200K 守卫拒绝**（5 次重试全败，log `~/.local/share/opencode/log/opencode.log`）。

### 2.1 200K 冷守卫（重要使用约束）

- 报错：`Cold prompt too large (266335 uncached tokens >= 200000 limit). Warm prefix sessions remain supported.`（provider 侧返回，AI_APICallError），HTTP **429**。
- **日志实证（§7 仪表盘）**：New API `/api/log/self` 里 6 条 type=5 错误日志，`error_code="cold_prompt_too_large"`、**`channel=3`**、`use_time=0`、prompt_tokens=0 → 拒绝发生在 **channel/后端路径**上（网关按 channel 记录），且守卫能精确算 uncached tokens（= 有 tokenizer + cache 统计的一层）→ **后端侧守卫**（1Cat 引擎 serving 层私有构建，或带 tokenizer 的私有中间件），比"New API 中间件"更可能。动机与 repo commit #54（10-01 "Prevent long prompts from evicting warmed short-prefill executors"）一致：长冷 prompt 会冲掉已 warm 的 prefill 执行器。
- 守卫**不在**公开 repo（41 上 grep e2266e0 全树空）、不在 wright crates、不在 gaudirun C++、不在 serve_deepseek_v41_api.py 隧道 → 私有构建/私有层。
- **实操**：用 1catai 跑 OpenCode agent 时工具面要 <200K token——**关 rea**（207 工具 ≈ 210K）即安全（剩 ~50-60K）；或等前缀 warm 后超限会话可用。Codex/WorkBuddy 接入同理（Codex 工具面小，大概率直接过）。

## 3. 速度实测（2026-12-20，streaming，temp 0 除注明）

脚本：`%TEMP%\opencode\cat1_speed.py` / `cat1_probe.py`。

### 3.1 1Cat API

| 用例 | prompt | 输出 | wall | 分段 decode | TTFT |
|---|---|---|---|---|---|
| quick-64 | 37 | 64 | 0.71s | — | 0.71s |
| code-512（thinking 吃满） | 49 | 512（全 reasoning） | 2.09-2.19s | 337 tok/s | 0.67s |
| prose-1024（同上） | 50 | 1024（全 reasoning） | 4.81-5.56s | 246 tok/s | 1.39s |
| **code-full**（reasoning+content） | 49 | **1064**（≈577 reason + 487 content） | **3.93s** | reason 段 1.15→2.64s（~387）；content 段 2.64→3.92s（~420） | 1.15s |
| nothink（`chat_template_kwargs.enable_thinking:false` ✓） | 23 | 594 content | 2.85s | 302 tok/s | 0.88s |
| **prefill 23K**（para×950） | **23,002**（日志实数） | 75 tok | 3.69s（客户端） | — | 客户端首 chunk 2.73s；**网关 frt 1.127s → 20.4K tok/s** |
| opencode e2e（rea off，真实 agent prompt） | **50,395** | 256 | — | — | **网关 frt 1.426s → 35.3K tok/s** |
| temp1.0+top_p0.95 | 37 | 128 | 1.32s | ✓ 接受 | — |
| tools 调用 + tool result 回环 | 299/370 | tool_calls→stop | 1.23/1.02s | ✓ | — |
| max_tokens 8192/16384/32768 | 43 | ~721-798 | ~3s | 全接受 ✓ | — |

- **thinking 模型**：默认先 `reasoning_content` 后 `content`；max_tokens 小会被 reasoning 吃光（finish=length）。
- usage 带 `prompt_tokens_details.cached_tokens` → **prefix cache 开着**。
- 端到端 wall rate：code-full **271 tok/s**（含 TTFT 与 thinking）——这是与 41 机 wright 248.8 可比的口径。
- **网关侧口径（§7 日志 frt/use_time）**：小 prompt TTFT **54-122ms**（客户端 0.67-1.4s 里约 0.5-1.2s 是网络往返）；code-full 生成 1064 tok / **3s = 354 tok/s**（网关口径，客户端 271 含网络）；`cache_tokens` 28/16/8/0 = system-prompt 级 prefix cache 生效（nothink 换模板 → cache 0）。

### 3.2 横向对比

| 后端 | C1 decode | C8 | C64 | prefill | 1M ctx | 备注 |
|---|---|---|---|---|---|---|
| **1Cat API**（Gaudi2，TP4×PP1+DSpark 推断） | **250-270 端到端**（分段 337-420；网关口径 354） | — | — | **20.4K**（23K prompt，网关 frt）/ 35.3K（50K prompt） | 容量 1M，**冷守卫 200K** | thinking 默认开；免费；TTFT 54-122ms（小 prompt） |
| **41 wright** DSpark-3+FP8KV（12-19 实测） | **248.8** | 423.5 | 711-726 | 32K 7,261 / 128K 6,806 | ✓ 实测（1M C1 36.9、1M 冷 prefill 3,938、1M C64 77） | 启动加载 ~18min |
| **41 DeepInfer** wave6+补丁（12-19 实测） | 55.19（NEXTN=5 DFLASH） | 272.0 | **923.2**（accept 0.395） | p32k 6,650 / p16k 7.5s/rank | >128K 卡 No-progress | C64/C128 最强（C128 1171.8） |
| zljqf 中转 deepseek-v4.1-flash（g4） | ~85-90（stream 口径） | — | — | — | — | ≈ DeepInfer wave6 84.6 → 上游同类 |
| 社区 wave6（8×Gaudi2 DP8+EP8） | 84.6 | 498.5 稳态 | 1610 稳态 | 16K×8 13,482 | — | 对标基线 |
| 1Cat README 候选（9 月，TP2×PP2） | 73.5（ITL 13.6ms） | — | — | — | 1M 容量 | 被服务实测甩 3-5× |

**结论**：1Cat 服务 = 目前实测最快的单流 Gaudi2 DeepSeek-V4.1 部署（decode 与 41 wright 同级、**prefill 20-35K tok/s 全场最快**（41 wright 7.3K 的 3-5 倍）、TTFT 54-122ms 小 prompt）；41 机的 wright 配置 **decode 速度上已经等价**，prefill 是主要差距，DeepInfer 赢在高并发。

## 4. 后端识别证据链

1. **分组名** `G2-Deepseekv4.1-flash`（/api/pricing）→ Gaudi2。
2. **repo README** 的 curl 示例：served-model-name `DeepSeek-V4.1-Flash`、port 8000、"对外服务需配置认证与访问控制" → New API 在前。
3. **`cached_tokens`** 字段 = vllm_gaudi prefix caching（docs：`--enable-prefix-caching` 时暴露）。
4. **temp1.0+top_p0.95 被接受** = V2 设备续跑的 sampling 支持（docs "ordinary sampling supports temperature, top-p, top-k, seed"；#53 10-01 合入）。
5. **tools ✓** = commit #62（e2266e0 头，10-12）"installed API with natural-EOS generation, prefix reuse **and tools**"。
6. **GitHub commits API**：main 头 = `e2266e0`（10-12），980 commits 全在此前 → 41 的 12-16 tar = 当前 main → **cold guard 不在 repo** → 私有层。
7. **decode 250-380 解释**：9 月候选 73.5 是 TP2×PP2；认证契约是 **TP4×PP1**（"does not qualify TP2×PP2 performance again"）+ #59（10-09）"shared **TP4 DSpark** serving"（投机解码）+ #26/30/32/34 的延迟优化叠加。
8. wright 侧证：41 机 wright+DSpark-3 = 248.8 tok/s，与 1Cat 同量级 → 1Cat 的 DSpark 生效。

## 5. 41 机复现评估

### 5.1 盘上资产盘点（全部只读确认）

| 组件 | 状态 | 路径 |
|---|---|---|
| 模型源 | ✓ 1017-UNCENSORED-FP8 476G / **1214-UNCENSORED 476G（推荐）** / 1017 source 476G | `/data/models/`、`/mnt/data14t/models/` |
| **TP4×PP1 prepared 权重** | ✓ 648G（11-08，4 rank 文件 + engram-tp0..3.json + manifest.json 3.6M） | `/data/models/DeepSeek-V4.1-Flash-1017-dealignai-tp4-pp1-20261108-201656/` |
| **FP8 sidecars** | ✓ 5.0G（wo_a_fp8 / attention_dense_fp8 / engram_fp8，11-08） | `…-tp4-sidecars-144202/`（+ `-wrapper-fixed-144202/`） |
| **1Cat 栈完整安装** | ✓ 4.2G（**plugin_commit=e2266e0**，installation/runtime/service/settings.json + lib/（libSynapse、libhcl、tp2_fused_ar_norm_bridge+abi、libtpcsim、libscal）+ native/ + tools/ + venv/） | `/data/evidence/tp4-comparison-20261108-144202/community-installation-wrapper-fixed/` |
| 1Cat repo（e2266e0） | ✓ 12-16 tar 解包 | `/data/tmp/1cat/1cat/` |
| **native TPC kernels** | ✓ 12-16 重建 100%（libdeepseek_v4_gaudi2_kernels.so + 源码指纹 manifest） | `/data/tmp/1cat/lib-out/` |
| **Bridge/Synapse/HCL 构建** | ✓ 12-16（build/ + build2/ + bridge-nr/） | `/data/tmp/bridge/`、`/data/tmp/bridge-nr/` |
| 引擎镜像 | ✓ vllm-gaudi-engine:026d5af / :e47aa780（vllm 0.1.dev1+g026d5af7f + vllm_gaudi 0.26.0 + habana 1.24.1.482 + torch 2.11） | docker images |
| 引擎 delta 补丁 | ✓ dsv41-serving-engine.{json,patch} + dsv41-v2-platform + tp4-v2-platform + tp2-collective-output-metadata + native-runtime/ | `/data/tmp/1cat/1cat/tools/communication/patches/` |
| 工具链 | ✓ prepare_shards/woa_fp8/n256/engine、install_runtime、**install_dspark_addon**、run_dspark_service/batch、audit_upstream、machine 模板 deepseek_v41_tp4_machine.json | `/data/tmp/1cat/1cat/tools/` |
| Habana SW | ✓ 宿主 1.24.2-481（镜像 1.24.1，驱动向前兼容） | dpkg |
| 卡 | ✓ **8 卡全空**（768MiB 基线；comfy 三 lane 12-20 上午 Exited，g2m 评测结束） | hl-smi |
| 磁盘 | ✓ / 215G free（88%）、/mnt/data14t 7.4T free | df |

### 5.2 十一月 TP4 工作停在哪

- dual-deployment = **TP4×PP1 vs TP2×PP2 对照实验**（community-full-183717、selected-input-gated-20261110-154134、tp2pp2-batch-*…）。
- 最后一次：`serve_deepseek_v41.py`（安装内 supervisor，带 StartupFailureMonitor），`--max-model-len 524288 --max-num-seqs 32`，**11-10 08:06 Worker_TP3 启动异常** → "Startup failed; retiring owned workers"。
- 12-16 的 kernels+bridge 重建大概率就是冲着这类 native 层问题去的（12-18 adapter-note 同族问题：stock 前端缺 cat-axis cache-key 补丁 → 1Cat 官方 `build_eager_concat_cache_key.py` LD_PRELOAD adapter 已构建于 `/data/tmp/eager_concat_adapter/`）。

### 5.3 三条复现路径

**路径 A（零新工作，速度已实证）— wright**
```bash
cd /home/ubuntu/wright
./.venv/bin/wright --step-transport native --host 0.0.0.0 --port 18099 \
  --ctx-size 1048576 --parallel 64 --spec-draft-n-max 3 -ctk fp8 -ctv fp8 \
  -m /mnt/data14t/models/DeepSeek-V4.1-Flash-1214-UNCENSORED
```
C1 248.8 / C8 423.5 / C64 711-726 / 1M ✓。与 1Cat 的差距只剩 prefill（7.3K vs 20.4K）与 prefix-cache 行为细节。**缺点**：加载 ~18min、DSpark 仅 batch≤2、1M C64 聚合 77。

**路径 B（完整复现 1Cat 栈）— 安装内 serve_deepseek_v41.py**
1. 修 Worker_TP3 启动失败（看 11-10 run logs：`/data/evidence/tp4-comparison-20261108-144202/dual-deployment/selected-input-gated-20261110-154134/run/logs/20261110-074512/`；候选根因 = 前端/bridge 代际，12-16 重建件 + eager_concat adapter 可能已覆盖）；
2. 4 张空卡起服务：
```bash
VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  /data/evidence/tp4-comparison-20261108-144202/community-installation-wrapper-fixed/venv/bin/python \
  /data/evidence/tp4-comparison-20261108-144202/community-installation-wrapper-fixed/tools/serve_deepseek_v41.py \
  <installation-dir> --host 0.0.0.0 --port 18552
```
3. DSpark 加速：`install_deepseek_v41_dspark_addon.py` + `run_deepseek_v41_dspark_service.py`（或 `VLLM_HPU_DSV41_DSPARK=1`）；
4. 可选长上下文：`--max-model-len 1048576 --max-num-batched-tokens 32768 --max-num-seqs 8 --block-size 128 --num-gpu-blocks-override 8193`（+ `prepare_deepseek_v41_n256.py` 预置 N256 运行时布局）；Engram 锁定 `--engram-residency locked --engram-host-budget-gib 224`（440G RAM ✓）；
5. 对外：`tools/serve_deepseek_v41_api.py --api-key-file`（隧道）→ 可再接 LiteLLM/New API 统一入口。

**路径 C（高并发补充）— DeepInfer**：C64 923 / C128 1171.8 已在 12-19 调好（final-best-config.md 全套 env），与 A/B 分卡共存即可。

**预期**：B 跑通 = 41 机自带 1Cat 同级服务（TP4×PP1 + DSpark + prefix cache + 1M 容量 + tools），C1 250-380、prefill ~20K（同引擎应同 prefill 水平）；剩 4 卡可跑第二副本（DP2 提吞吐）或 comfy lane。工作量估计：TP3 失败定位 0.5-1 天（有 11-10 日志 + 12-16 重建件）+ 起服验证半天。

### 5.4 与 1Cat 的剩余差距

| 项 | 1Cat 服务 | 41 现状 |
|---|---|---|
| C1 decode | 250-270 端到端 | wright 248.8 ✓ 等价 |
| prefill | **20.4K**（23K prompt，网关 frt 1.127s） | wright 7.3K / DeepInfer 6.65K（1Cat 是其 **2.8-3×**）；1Cat 的 expert-grouped C8192 prefill 是优势项 |
| 冷守卫/前缀策略 | 200K 冷守卫 + prefix cache | wright 有 prefix（test_prefix_nvme_l2）；DeepInfer >128K 卡 |
| 模型 | 官方/未知版 V4.1-Flash | 1214-UNCENSORED（dealignai，无审核最彻底）——质量口径可能略异 |
| 并发 | 未知（32 slot 配置） | wright parallel 64 / DeepInfer C128 |

## 6. 建议下一步

1. **接入扩展**（可选）：1catai 写入 90/160/41/h12d 的 OpenCode + Codex config（Codex 工具面小，无 200K 问题）；WorkBuddy models.json。
2. **复现执行**（需授权动卡）：先读 11-10 Worker_TP3 失败日志定根因 → 路径 B 起服 → A/B 对拍 1Cat API（同 prompt 同参数）→ 达标后 DSpark addon + 长上下文 flags。
3. **面板/通道**：用户 role=user 看不到 channel；若要确认上游地址，需 1Cat 账号升 admin 或问作者（yangzhuxinyzx / deepseek-ai Discussion #401 同圈子）。
4. **监控**：1Cat 免费服务随时可能变卦——速度/守卫变化记入报告，41 复现版就是保底。

## 7. 仪表盘探查（登录后，2026-12-20 05:1x UTC）

用户在 in-app browser 登录 `api.1catai.com/dashboard/overview` 后，从页面提取 JWT + network log + 页内 fetch 全探。

### 7.1 认证机制

- **localStorage 无 token**（rc.53 构建用命名空间键 `newapi:default:*` + `app:rev` + `status` + `system-config-storage`）；登录态 = **httpOnly session cookie**（`new_api_has_session=1` 明文标记 + httpOnly 会话）+ 前端内存中的 **JWT access token**（`aud=["new-api-dashboard"]`，**exp 仅 15 分钟**，session 30 天）。
- 登录响应（network log `POST /api/user/login`）带 `access_token`（JWT）+ `session{sid, ip, expires}` + 完整 user 对象。
- `POST /api/user/auth/refresh` 只带 cookie → **401**（还需别的头/body，未深挖）。
- **sk- API key 打 dashboard 路由 → 401**（`invalid access token`）：sk- 只走 `/v1/*`，dashboard 只认 JWT。
- 登录 IP **43.155.182.69**（腾讯云段）。

### 7.2 账号与 token

| 项 | 值 |
|---|---|
| 用户 | id **387**，`ningwei11`，**role=1（普通用户）**，permissions `channel.read:false / admin:false` |
| 注册 | **今天 04:27 UTC**，type=4 日志 "New user sign-up bonus ＄1.000000"，aff_code `wMap` |
| 配额 | quota 500000（$1 注册奖励；ratio 0 免费所以不扣），used_quota 0 |
| token | id **534**，名 "ning"，key `DCzc**********ABXa`，**unlimited_quota**，无过期/无模型限制/无 IP 限制，group `G2-Deepseekv4.1-flash`，created 04:28 UTC |
| 用量 | request_count **15**（成功）+ 6 错误 + 1 注册 = 日志 total **22**；token_used 82,166 / cache_read 292 |

### 7.3 用量日志全解码（22 条 = 今天全部测试）

| 发现 | 细节 |
|---|---|
| **路由** | 全部 22 条（除注册 ch=0）→ **channel 3**，`channel_name` 空（用户级不显示）；单频道 |
| **cold-guard 拒绝** | 6 条 type=5：`error_code="cold_prompt_too_large"`、**ch=3**、use_time 0、pt=0 → 网关在 channel 路径记录 429（§2.1 证据） |
| **网关 TTFT（frt）** | quick-64 **54ms** / code-512 67-78ms / prose-1024 67-78ms / code-full 77ms / nothink 122ms（cache 0，换模板）/ **23K prompt 1127ms** / **50K prompt（opencode e2e）1426ms**；非 stream = -1000（未测） |
| **网关生成速率** | code-full 1064 tok / use_time 3s = **354 tok/s**；prose-1024 1024/4s = 256 tok/s；maxtok×3 ~721-798/3s ≈ 250 tok/s |
| **prefix cache** | `cache_tokens` 28（重复小 prompt 的 system 段）/ 16 / 8 / 0（nothink、大 prompt） |
| **opencode e2e** | id 11：pt **50,395**（rea off 全工具面）/ ct 256 / frt 1426ms——真实 agent 负载的权威记录 |
| 其它 | `request_conversion=["OpenAI Compatible"]`、`request_path=/v1/chat/completions`、`cache_ratio=1`、`model_ratio=0`、`model_price=-1` |

### 7.4 权限边界实测

| 端点 | 结果 |
|---|---|
| `/api/user/self`、`/api/token/`、`/api/token/534`、`/api/user/models`、`/api/log/self`、`/api/data/self`、`/api/uptime/status`、`/api/notice` | **200**（用户级全通） |
| `/api/channel/?p=1&size=10` | **403** `AUTH_INSUFFICIENT_PRIVILEGE`（channel 配置 = admin） |
| `/api/ratio_config/` | **403** "The ratio config API is not enabled" |
| `/api/uptime/status` | 200 但 `[]`（uptime_kuma_enabled=true 但无公开 monitor 数据） |
| `/api/notice` | 200 空串 |

- **channel 3 的底座（名称/URL/权重/组）用户级看不到** → 41 复现的"1Cat 后端到底几卡/什么配置"仍靠 §4 证据链推断；要确认需 admin 或问作者。
- `/api/status` 里 `start_time=1797738267`（≈网关 50 分钟前启动）+ `uptime_kuma_enabled=true` + `passkey_rp_id=api.1catai.com`。

### 7.5 复用的探查手法

1. `network.list`（tab 作用域，捕获了登录全过程含 `POST /api/user/login`）→ `network.get` 拿请求头/响应体；
2. 登录响应体里挖 **JWT** → python `urllib` 带 Bearer 打全部 dashboard API（15 分钟窗口内）；
3. 页内 `fetch` 相对路径报 `TypeError: fetch() URL is invalid`（页面 fetch 包装问题）→ **绝对 URL** 可用。
4. 脚本：`%TEMP%\opencode\cat1_api_sweep.py`。

---
*测试脚本：`C:\Users\ningzw\AppData\Local\Temp\opencode\cat1_speed.py`、`cat1_probe.py`、`cat1_api_sweep.py`、`inv41*.sh`、`cent_ls_scan*.py`、`toggle_rea.py`。41 盘点全部只读（ssh gaudi2）。*
## 8. 41 机四卡历史基线（TP4×PP1，已停止）及八卡验收

**八卡首轮未通过**：`ep8-XuYXK7/server.log` 确认 GaudiRun 1214-UNCENSORED、DP2×TP4×EP8、DSpark、128 活跃槽、队列 128、前缀缓存关闭。随机词输入约 145 tokens、贪心、ignore_eos、固定 512 输出，整轮完成量/墙钟 C1 359.1、C8 427.9、C64 546.2 tok/s，C256 HTTP 429 中断。重复输出及另测 2K 乱码，不能计作有效达标；配对请求与高并发重叠，不采用其延迟。此拓扑仅在本机确认。

**现网模板对照**：`What is 17+25?`，`chat_template_kwargs.enable_thinking` false/true 分别为 11/37 输入 tokens，均 DSpark，默认对应 true；本地默认 false。线上 2074 token 首次/共享前缀请求 usage 命中 0/2064，timings 均为 2072，不能混用。八卡复测需显式对齐思考模式并独立验正确性。

### 41 机已有八卡记录与现网对照（优先复用）

历史 `/tmp/g2m_c64_*.json`，整轮 / 解码窗口 tok/s：`eval` auto 1915.7 / 2383.4；`eval2` auto 1856.3 / 2348.7；`fixed1` 1601.5 / 1845.2；`nospec` 1930.7 / 2436.8。最后一组 health 的 `smart_dyn_k_mode=off` 但 `dspark_enabled=true`，不要凭文件名推断禁用了 DSpark。历史数据不证明输出正确性。当前交互模式 546.2 不替代 DP8 记录。

`/tmp/g2m_server_cache.log` READY 是八卡 DP8×EP8，1,048,576 上下文、32 槽、32 GiB 前缀缓存；多条 799701 token 请求命中 799700。现网 2074 token 共享前缀 `usage` 命中 2064；本地 4 GiB 配置 2K 命中 0。重点核对短前缀保存边界、回放及统计，长前缀命中与检索正确性分开。

`~/gaudi2-notes/{final-best-config,notes-1214-opt,notes-prefill3}.md`：DeepInfer C64/C128 937.1/1121.3；wright DSpark-3+FP8 KV 短 C1 248.8、1M 共享前缀 C64 77.0，DSpark 仅 ≤2 序列生效；1214 DeepInfer p32k1 4.773s。沿用历史数据。社区 GaudiRun 提供拓扑与检索验收，1Cat Gaudi PR #59 提供推测采样/前缀检查点参考，现网以实际模板、采样、缓存和 timings 验收，无法据此锁定生产拓扑。

### 基于原始结果的选型修订

五份 `g2m_c64_*.json` 的 `all_pass` 全为 false。C64 TAG 算术命中 eval 2、eval2 1、fixed1 37、nospec 2、sweep 最后一组 3。nospec 中 `total_dspark_tokens=10995`，`total_dspark_slot_steps=4337`。最快记录仅作为耗时线索，不是可交付速度。`g2m_server_cache.log` 记录冷 799701 tokens TTFT 35.67 秒、随后 58 条命中 799700；`g2m_server_paged.log` 对应 72.48 秒、65 条命中。两者槽数不同，不能单归因分页。

12-19 总报告更新 12-18 记录：DeepInfer C128 窗口 1171.8（NEXTN=3、ZOS=0、ONLY=64、DFLASH=16、MBT=1024、JOINT_PLAN=0）。同栈 N5+ZOS1 在 C64/128 已退化，不重扫。wright DSpark-3 仅覆盖低并发，沿用其长文 FP8 KV 经验。优先验证 GaudiRun DP8×EP8 修复版：保留描述符相对地址，先检索和串并行同题，再对比历史同一负载；若失败，优先定位批预填/动态换址和推测验证。现网 tau 按单请求计算，不能把批量 avg_tok_per_step 与之比较。当前 16 槽×8=128，256 活跃需另验证引擎容量和调度。截图 C64 下限仍为最快未验收记录的 2.16 倍。

### 八卡快速预填修复验证 ep8-vKiRtz

独立目录 `relfix-cH4s8B`，`build/g2m_server` SHA256 `bb26329df71821085b585eae32525ad379ccee3fc9aa411b2c3f443c281b2714`。在 41 本地已有 rel 描述符基础上记录每个 MME patch 位置的分片偏移，绝对重绑写入基址+偏移。`mme8-qne_i5o9` 静态 GEMM 61/68 位一致，7 项 BF16 非完全一致，静态测试未覆盖重绑。

`delta.sh`：DP8×EP8、DSpark、max-prefill 256、默认 replay tail、131072 上下文、16 槽/rank、非分页、4096MiB radix。Smoke 16/16，长度 15/15。冷 4152/16451 tokens 检索均精确通过，cached=0，服务 TTFT 0.37/0.67s，客户端整轮 0.442/0.776s，16K 以 TTFT 估算约 24.6K 输入 tok/s，非峰值。对照 `ep8-OBeO2a` 同题 45.133/188.256s。thinking 两组数值 6/6，格式正则 5/6（`18 + 25 = **43**`），未触发该轮 C64。2K 变尾请求仍显示 0 命中。修复版相比慢路径同时恢复默认 replay，不能把全部加速归因于地址修改。

### 128 并发主测：修复后基线 ep8-IvbR6m

八卡同一服务，TAG 串行和 64 并发都为 64/64，逐条相同；作者 C64 gate PASS，独立隔离 64/64。SSE 64×256 共 16384 tokens，平均 TTFT 0.68s、整轮 8.96s（1829.2 tok/s），稳态窗口 6.23s（2231.2 tok/s，34.9/路）。隔离题与吞吐生成分开评分。2047、8209 tokens 完全重试分别命中 2046、8208，修改尾部命中 0、6144。后续主验收 128 并发，检查实际活跃数、持续输出、首字和长文检索；社区 C128 服务 4838.5 和低熵峰值 6132.9 仅供参考，1CatRT 截图无 C128 直接读数。

#### C128 基线 ep8-dFUSYG 与百万上下文故障 ep8m-I9dntB

每 rank 16 槽、131072 上下文，DSpark 自动策略。256/1024 输出两轮隔离各 128/128；稳态 3873.8/3977.1 tok/s，端到端 2800.5/3504.7 tok/s；活跃达到 128 的采样分别为 88/133、291/382。4K/16K 检索分别答对 128/128，不据此推断同时解码路数。

百万上下文每 rank 8 槽、paged=1、host_offload=1、解码驻留窗口 65536，初始化后每卡空闲 3.388 GiB。首份 1039279 token 冷文档命中 0，检索准确，服务/客户端 TTFT 54.45/56.17 秒。第二份预热期间多个 rank 在 submit_overlap_chain_after_hcl 等待 10 秒后超时，服务退出；后续连接错误不算有效的共享或独立并发实验。无 OOM 证据，不能外推纯 HBM 容量。

#### 百万文档共享追问 ep8m-TA7zab

同一份 1039279 token 文档冷检索成功，服务/客户端首字 193.95/195.57 秒（上次 54.45/56.17 秒，波动待查）。单次共享追问客户端首字 3.86 秒。64 路同时提交均返回各自唯一标签与正确代码，9 tokens、stop，零错误。每路输入 1039283、命中 1032192（99.32%），仍需处理 7091 tokens。客户端首字 p50/p95 85.85/151.88 秒，整轮 158.8 秒。队列峰值 57，活跃采样峰值 1；逐条核对客户端首字到结束区间，最大重叠也为 1，首字间隔中位数 2.41 秒。只验证了 64 个共享请求可排队完成，不能证明 64 路同时解码或独立百万文档容量。含缓存的逻辑输入速率不计冷预填。

#### 百万尾部补点 mtail-x3Z8OW / ep8m-mQohH1

冷请求服务端/客户端首字 53.93/55.63 秒。共享单路首字 2.89 秒，64 路全部标签唯一、答案正确、9 tokens 正常 stop。每路命中 1038848/1039283（99.958%），剩余 435 tokens。首字 p50/p95 从 85.85/151.88 降至 70.21/107.85 秒，整轮 158.8→111.7 秒。活跃和客户端生成重叠峰值均为 3，排队峰值 59。首字间隔中位数 2.41→1.39 秒。65 次平均 KV 恢复 48.56 ms；64 路客户端首字均值比服务入队起算均值高 17.31 秒，含请求传输、解析、分词和回传，需分段计时。RoCE 不可纠正错误增量 5。两轮冷首字波动大，不把全部收益归因于补点。

#### 百万共享长输出 mlist-a8W2L8 / ep8m-Mz9sNc

每路输入 1039315、命中 1038848，验证唯一标签、检索代码、完整 1–160 序列（归一化空白）和 stop。64/64 通过，每路 329 tokens，整轮 112.7 秒，端到端有效输出 186.82 tok/s。首字 p50/p95 65.65/101.20 秒。服务活跃与客户端生成区间峰值均 59；首次完成 7.01 秒，最晚首字 104.78 秒，此前已有 5 路完成，59 路重叠仅 0.49 秒。规则数字序列仅用于并发验证，不能外推自然语言吞吐或独立文档容量。

#### 百万共享持续输出 mprogress-Bkev7I / ep8m-7RA4xV

每路输入 1039315，命中 1038848。唯一标签、检索代码、完整 1–800 序列及 stop 全部通过，64×1609=102976 tokens，142.3 秒，端到端 723.42 tok/s。首字 p50/p95 65.49/100.87 秒，活跃峰值 62，排队峰值 58。前两路最后内容到达 56.51/57.86 秒，最晚首字 104.54 秒，第三路最后内容 120.56 秒。复核 list64.json 的非空 SSE 内容时间，在这 16.02 秒内，16 个完整 1 秒窗口和 3 个完整 5 秒窗口均有同一批 62 路收到新内容。没有 64 路共同窗口；不代表 64 份独立文档或自然语言吞吐。

#### 百万共享 replay128-wejimY / ep8m-d2ijMb

仅将 G2M_DECODER_REPLAY_TAIL 从 256 调至 128。每路命中 1039104/1039315，未命中 467→211。冷首字 55.65 秒，共享单路首字 2.08 秒。64 个唯一标签及 1–800 序列均正确，每路 1609 tokens 且正常 stop。首字 p50/p95 54.24/82.37 秒，整轮 122.5 秒，端到端 840.35 tok/s（+16.2%）。活跃峰值 64，排队峰值 56。最晚首字 85.274 秒、最早末内容 86.941 秒，64 路重叠 1.668 秒；首个完整 1 秒内每路至少收到 6 个非空 SSE 内容片段。首次验证短时 64 路共同输出，未达到 5 秒持续验收。仅适用于预热共享文档。

#### 百万共享分词优化 word-XVRQej / ep8m-BnVieD

长文本分词按单个切分结果局部缓存最多 4096 种词，避免重复进入共享 BPE 锁；混合文本开关特殊标记两种模式共 2632152 字节 token ID 与基线逐字节一致。64 个唯一标签、档案代码及 1–800 序列全对，每路 1609 tokens、stop。首字 p50/p95 47.86/76.39 秒，整轮 117.6 秒，有效输出 875.35 tok/s（+4.2%）。客户端与服务入队计时的平均差 15.84→2.54 秒，含解析、传输等；单路共享首字 2.08→2.57 秒。共同输出区间 79.365–108.954 秒，29 个完整秒及 5 个完整 5 秒窗口均有 64 路推进，区间内单路最长无内容时间约 185 毫秒。排队峰值 62。重复词合成文档、规则输出、单轮数据，尚未验证独立百万文档或一般中文负载。

#### 1M 共享长文调度 admit-a4sg7M / ep8m-ACQHUj

当队列全部为 ≥524288 token 纯文本且无需 prompt logprobs，DP8 Radix 路径每轮最多取 2 个候选。64 路均正常 stop，唯一标签、检索代码及数字序列正确，每路 1609 tokens。整轮 101.7 秒，端到端 1012.34 tok/s（较 word 版 +15.6%）；首字 p50/p95 33.73/60.79 秒。最晚首字 63.73 秒，最早末内容 90.54 秒，连续 26 个完整秒每路均有输出，共同区间最长内容间隔 187 ms。共同窗口内 259 次采样均 active=64、pending=0，生成计数增量 69884 / 26.613 秒 = 2625.92 tok/s；word 版同口径 2611.64 tok/s。主要改善在入场时间。RoCE 不可纠正计数 +2。共享合成文档、规则序列，不直接对标截图百万字 C32。

#### 百万共享 C64 复测及 C32 对照 m3264-k47J7t / ep8m-5fQENe

同一服务冷检索 55.34 秒，依次运行 C1、C64、C32。每路输入 1039315、缓存 1039104、输出 1609 tokens。C64 与 C32 共 96 条均通过唯一标签、检索和完整序列检查，全部 stop。

|并发|首字 P50/P95 秒|端到端 tok/s|全路共同区间 秒|共同区间计数器 tok/s|连续每秒全路推进 秒|
|---|---|---:|---:|---:|---:|
|64|32.90/59.64|1025.95|26.63|2631.81|26|
|32|19.62/32.66|905.56|19.06|2220.39|19|

C64 两轮端到端均值 1019.14，满载稳态均值 2628.86 tok/s。C64/C32 分别有 355/357、317/319 个解码步选择 K6，规则序列每个 DSpark 槽步约产出 5.97 tokens。RoCE 不可纠正增量分别 +2/+0。C32 后跑且缓存已热；截图百万字 C32 的任务与计时口径未知。

#### 百万共享分段计时 dispatch-ykLTL6 / ep8m-WlRy39

按首个请求发起至最晚一路首字统计同步调度命令。C64 共 62.992 秒，64 次 PREFILL_SLICE 合计 49.039 秒（77.9%，中位 760.29 ms），PREFIX_LOAD 0.804 秒，PREFIX_SAVE 0.715 秒，MOVE_SLOT 0.126 秒，KV_RESERVE 0.006 秒，DSpark 7.597 秒。C32 共 33.910 秒，32 次 PREFILL_SLICE 合计 24.669 秒（72.7%，中位 767.90 ms），PREFIX_LOAD 0.295 秒。命令计时含跨卡同步，不能直接视作计算内核时长。C64/C32 端到端 1019.69/895.96 tok/s，满载 2621.34/2207.16 tok/s，96/96 正确 stop。每路剩余 211 tokens，低于主动借用预填显存的默认阈值 2048；需对照实际搬运成本。

#### 提前借用预填显存 stage-4Anna2 / ep8m-qEDPU2（不采用）

预热共享文档 C64/C32 均正确 stop，端到端 941.19/871.54 tok/s，较 dispatch 分别下降 7.7%/2.7%。C64 首字 P50/P95 37.04/67.68 秒，共同生成 30.26 秒，满载 2607.59 tok/s。rank 0 的 98 组样本各段中位数：进入 stage 141.45 ms，PF128 329.33 ms，重叠 PF128 331.82 ms，末 token 84.58 ms，退出 2.30 ms。各段含调用前准备；未测同粒度对照，不能将全部差额归因于搬运。保留默认 2048 阈值。

#### 百万共享首块 21 层 ov21-7vvJ5c / ep8m-kGDwqw（候选）

保留默认借用策略；限八卡、非 DP 预填、起点 ≥524288 且 256 对齐、replay=128、末段 136–255 tokens 等条件，首块只跑 21 层，随后重叠 128 跑 40 层。首块/重叠块/末 token 中位耗时 173.43/345.13/85.57 ms。按唯一标签比对 dispatch 版，C64 和 C32 共 96 条完整回答文本逐条一致，均 stop，每路 1609 tokens。规则序列结果不证明通用计算等价。

|并发|首字 P50/P95 秒|最晚首字 秒|尾部预填合计 秒（原→新）|端到端 tok/s|满载 tok/s|全路共同输出 秒|
|---|---|---:|---|---:|---:|---:|
|64|28.23/50.93|53.40|49.039→39.201|1126.52|2617.07|26.75|
|32|17.50/28.61|29.37|24.669→19.550|978.34|2219.10|18.78|

C64/C32 端到端较 dispatch 分别提升 10.5%/9.2%，主要来自预填。C64 连续 26 个完整秒每路均推进。未合并，待自然语言对照。

#### OV21 中文串行对照 zhab-Mdae78 / ep8m-woiAK5、ep8m-LuIwIm

同一预热合成英文档案，8 条中文问题，temperature=0、关闭 thinking，未缓存 190–195 tokens。两版均 8/8 标签及代码正确、含中文、正常 stop。全文逐字相同 7/8；Z004 对核对原句的解释后半段不同。Z002 两版均称 CODE-218886 共 12 位，实际含连字符共 11 个字符、其中数字 6 位。格式与检索通过不代表事实正确。OV21 日志含冷请求共 9 次 encoder21；首轮无法归因到冷文档构建或热请求重放，保留候选状态。该组为串行短答，不作并发自然语言吞吐成绩。

#### 中文反序复测 zhrep-NEuGHo / ep8m-QuTU5a、ep8m-8vIiQS

先 OV21 后原版，两个版本各自重复运行均 8/8 全文一致；跨版本两轮均仅 Z004 在前 80 字符后分叉，尾部长度均 194 tokens。两轮 32 份回答的档案代码均正确。原树 tools/test_a5_yoco_and_lut.py 的 450 组边界验证通过，未覆盖本次 OV21 改动。候选暂不合并。调度器在末切片且相对 initial_off 已推进 ≥256 时设置 allow_cross_slice_ov128，用于本组长冷文档和短热续写交叉对照，需由实际 encoder21 计数确认路径。

#### 冷热路径交叉验证 splitov-a3SMUL

ep8m-TMStHX：只在热续写使用 OV21，冷/热 encoder21 调用次数为 0/8，逐条与完整 OV21 一致，与基线只差 Z004。ep8m-6lBYPw：只在冷构建使用 OV21，调用次数 1/0，全文与基线 8/8 一致。两组 16 条均检索正确且正常结束。该案例的分叉随热重放路径变化。OV21 同时修改首块执行层数、草稿种子和 replay_min_pos，需拆开测试。

#### 重放边界单变量实验 bound40-SdWWuQ / ep8m-WkkHTu

保留原版两次 40 层计算与 DSpark 初始化。冷构建未改，8 个热请求仅在重叠块前将 replay_min_pos 从 1039104 调至 1039166 或 1039170。8/8 检索及格式通过，8/8 与 OV21 全文一致，7/8 与基线一致。Z004 对应 1039170，排除 66 个历史 token 已足以复现分叉。不能据此推断其他改动无影响。

后续 bridge 试验保留原 replay_min_pos，尝试保存 40 层有效窗口不足 128 行的中间检查点，仅用于精确前缀匹配且剩余 128–133 tokens 的请求。需验证快照的环形窗口、压缩状态、跨请求隔离与输出，不能直接作为通用缓存策略。

#### Bridge 首轮 bridge-xbAHUZ / ep8m-dqIsjY（未通过）

冷检索 55.59s，Z000 建立检查点 1039166，replay_min_pos 仍为 1039104。后续七条都命中；标签、检索及正常结束 8/8，全文一致 5/8。剩 128 tokens 的 3 条全部一致，剩 132–133 tokens 的 4 条中 Z001、Z002、Z004 分叉。未进入 C64/C32。下一版只接受 `prefix_len == ((total-128)&~1)`，其余回到更早检查点，避免把原本的重叠 PF128 改成 PF128 加 4–5 个动态 token。

#### Bridge 精确起点离线测试 bridgeunit-vw40os6w

基于 tools/test_prefix_radix_cache.cpp 的合成数据，512 边界后分别保存 62、66、82 个 token 的 40 层检查点，遍历总长 640–768、原始前缀及 8 个不同位置的单 token 变更。实际调用 PrefixRadixDir::find_best，1161/1161 符合精确起点、回退或未命中预期。仅覆盖本地目录查找，不验证 HPU 快照数值。

#### Bridge 精确起点八卡实测 bridgeexact-du2jf7（首轮）

ep8m-XEHJyJ：冷检索 55.59s；中文前两条建立 1039166、1039170 检查点，后六条命中且仅剩 128/129 tokens。8/8 与 dispatch 全文相同，包括 Z004；Z002 的字符数错误也保留。

ep8m-wxGuGl：百万共享合成文档冷检索 55.62s，C1 建立 1039186 检查点，后续 96/96 命中，replay_min_pos 保留 1039104。每路输入 1039315，剩 129，输出 1609，唯一标签、检索、整数序列和 stop 均通过，全文与 ep8m-WlRy39 逐条相同。以下端到端从各档首请求开始，不含冷检索与 C1。

|并发|首字 P50/P95 秒|最晚首字 秒|预填总秒（基线→新）|单次预填中位 ms|端到端 tok/s|满载 tok/s|共同生成 秒|
|---|---|---:|---|---:|---:|---:|---:|
|64|22.46/40.25|42.24|49.039→27.907|433.22|1282.37|2616.05|27.49|
|32|13.21/22.56|23.14|24.669→13.779|430.95|1106.08|2208.26|19.17|

较 dispatch 端到端分别 +25.8%/+23.5%，满载解码基本持平。连续 27/19 个整秒每路均推进，整轮任一路最大非空 SSE 内容间隔 704/647 ms。C64 首次通过端到端 1200 阶段目标。未验证独立百万、并发自然语言或通用数值等价。

#### Bridge 反序复测 bridge-reverse-ahDi4E / ep8m-AWAkqb

冷检索 55.67s，C1→C32→C64，96/96 命中 1039186，逐标签全文与 dispatch 一致且正常结束。C32/C64 首字 P50 分别 12.30/22.82s、P95 20.60/40.84s；预填总耗时 14.034/28.276s，单次中位 436.03/437.82ms。端到端 1149.97/1275.15，满载 2180.37/2642.88 tok/s，共同生成 19.67/28.95s，连续 19/28 个整秒每路均推进。两轮 C64 端到端均值 1278.76，满载均值 2629.46；C32 分别 1128.02、2194.31 tok/s。两轮规则输出合计 192/192 一致。

#### 百万共享中文指南首轮 prose-uZCIsa（未通过等价验收）

dispatch ep8m-5zRoJf / Bridge ep8m-otIWZf；同一份 8 词随机合成档案，输出约 600 字中文指南，temperature=0，关闭思考，最多 1536 tokens。C1→C32→C64 复用前 32 个标签和问题，C64 两版均有 32 条仅剩 1–2 tokens，Bridge 在 C32/C64 额外命中 29/32 条。首行代码和标签均正确。C1 全文一致，跨版本 C32/C64 全文一致 0/32、0/64；各版自身 C32 与 C64 前 32 条也均 0/32，缓存状态和并发同时改变，尚不能归因。

|版本|并发|首字 P50/P95 秒|满载总 tok/s|截断|加严筛查通过|筛后端到端 tok/s|通过篇/分钟|DSpark tokens/槽步|
|---|---:|---|---:|---:|---:|---:|---:|---:|
|dispatch|32|17.37/29.64|816.66|3|29/32|172.13|21.61|2.027|
|Bridge|32|11.67/19.53|831.62|4|28/32|179.13|23.57|2.109|
|dispatch|64|21.00/37.18|1074.49|2|61/64|278.99|36.24|1.982|
|Bridge|64|14.54/26.92|1090.09|7|56/64|298.61|37.92|2.107|

16 条截断均含连续 ≥24 个档案词；增加此项筛查还发现正常 stop 的 W051（原版）与 W011（Bridge）各一条。筛后仅累计通过条目的输出 tokens，分母仍为整轮时间。自动筛查不保证事实正确。C64 两版末条初筛通过分别在 73.23/60.99s 结束，整轮耗时 100.99/88.61s。脚本 ep8_prose_audit.py。规则序列约 5.97 tokens/槽步不能外推到中文。

#### 中文反序复测 prose-repeat-IQ3HYS（Bridge ep8m-VXg6pV → dispatch ep8m-i3v77y）

复测 C32/C64：Bridge 严筛 30/32、62/64，292.84/432.26 tok/s；dispatch 30/32、59/64，169.28/273.26 tok/s。所有 11 条 length 仍出现长串档案词。两轮合计 Bridge 176/192、dispatch 179/192 通过，不能由复测单轮推断质量改善。C64 满载 Bridge 1090.09/1088.42、dispatch 1074.49/1070.69 tok/s。四次共同输出窗口内 DSpark 命令中位 115.0–118.0ms，耗时合计约占 98.3%–98.6%。

同版本跨轮 C1 一致，C32/C64 各 0/32、0/64 逐字相同。另用未出现的 8 个标签串行测试，Bridge 尾长 128–129，dispatch 215–218；全文一致 5/8。W064、W074、W075 从共同前 129、218、57 字符后分叉。W075 双方均复制原文并截断至 1536 tokens。此现象可在无 Bridge 和无并发时出现；串行不等价仍需隔离验证。下一项 fixed3 仅比较 DSpark 深度，按 health 增量确认实际生效。

#### 百万共享中文 fixed3 原版 prose-k3-4fAC2p / ep8m-VJlPNz

health 确认 fixed3。C32/C64 满载 855.68/1091.11 tok/s，较原版 auto 两轮均值 +3.1%/+1.7%；共同生成 9.37/12.60s，DSpark 命令中位 72.59/115.48ms。筛后 28/32、62/64，端到端 157.82/382.77 tok/s，6 条截断均含长串档案词。冷检索 75.99s，慢于此前约 55.6s，原因待核。

整轮 K3/K6 步数增量分别为 334/613、326/179。旧验收脚本在服务完成后误断言 K6 必须为零，未启动 Bridge。phase4a_control_laws.hpp 中 B_local≤1、全预草稿等情况会保留默认深度；调度器统计排除 any_prefill，不能用整轮计数推断满载深度。补测单独采集共同生成时段计数。

#### Bridge fixed3 prose-k3-tHhUgM / ep8m-H4Rzni

冷检索 69.42s。C32/C64 共同生成 10.27/13.94s，窗口采样 K3/K6 分别 138/0、117/0，满载 862.31/1084.12 tok/s，严筛通过 30/32、59/64，端到端 197.84/191.09 tok/s。保留 auto。C64 TTFT P50/P95 45.96/68.60s，首请求到最晚首字 79.09s。与 ep8m-VXg6pV 的 29.53s 对比：CMD_PREFIX_LOAD 总时 1.12→52.07s（18/64 次超过 200ms，最慢 5.407s），CMD_PREFILL_SLICE 16.37→16.46s，CMD_DSPARK_DP 5.68→5.15s。慢在前缀恢复，尚不能归因于换页或 fixed3。已追加内存与缺页计数采样。

#### 百万共享中文内存诊断 memtrace-sBkUyT / ep8m-GvHTEQ

Bridge fixed3，冷检索正确 93.57s。C32/C64 满载 853.54/1089.58 tok/s，严筛 29/32、62/64，端到端 195.11/102.88 tok/s。C32 加载前缀合计 0.698s；C64 合计 195.651s，占首请求至最晚首字 222.004s 的 88.1%，最长 14.58s，P50/P95 首字 92.56/202.77s。

依据 EP8TRACE 结束时间减命令时长，取完全落在各次加载内的采样点做差。37 次超过 1s 的加载中 37 次伴随全机 memory full PSI 增量，35 次伴随 compact_stall，33 次伴随直接回收扫描，仅 6 次伴随换入。整个 C64 首字阶段 MemAvailable 最低 372.48GiB，compact_stall +3952、pgscan_direct +845888、pswpin +37、PSI full +56.96s。全机计数不能直接归因于某个 rank。host_kv_storage.hpp 两处 MADV_HUGEPAGE 与系统 madvise 策略相符，下一步用 PR_SET_THP_DISABLE 仅对服务进程树做同参对照。

#### 服务进程禁用 THP 对照 nothp-e1B9cH / ep8m-9CJb3X

Bridge fixed3 同参，主进程及八个 worker 的 THP_enabled 均为 0。冷检索准确，55.77s。C32/C64 前缀加载总时 0.594/0.794s，最大 68.28/39.52ms，首字 P50/P95 11.05/19.46s、14.48/26.85s，最晚首字 20.02/28.15s。两档首字阶段 compact_stall、pgscan_direct 增量均 0，C64 PSI full 增量 15.17ms。C64 尾部预填合计 16.43s，占最晚首字时间约 58%。

满载 876.17/1065.81 tok/s，严筛 28/32、60/64，端到端 240.02/309.70 tok/s，8 次截断均有长串英文复制。较上一轮异常 C64 恢复明显，未超过历史正常轮的满载速度。两轮初始 Normal 区 2MiB 可用块分别为 [547,1422] 和 [647,789]，单次对照不足以证明长期稳定性。继续以单独的 Host KV 两处 MADV_NOHUGEPAGE 做局部验证。

#### Host KV 局部小页 kvpages-8kwA86 / ep8m-VahyM1

仅将 host_kv_storage.hpp 两处大页建议改为 MADV_NOHUGEPAGE，保留 slab 对齐，重编 21 个依赖目标，test_safety_guards failures=0。候选服务 SHA256 `8673df0e02c1ece70ab84ad85fd384ddb9e28c5055a6c05d2ec351b32514034f`。八卡 Bridge fixed3，初始 2MiB 块 [954,1072]。C32、C64 首字阶段所有采样均 9/9 进程 THP_enabled=1，compact_stall 和 pgscan_direct 增量均 0，PSI full 增量 0.327/2.795ms。冷检索 55.64s 正确。

C32/C64 加载总时 0.590/0.972s，单次最大 69.96/66.03ms，首字 P50/P95 11.72/19.73s、14.31/26.49s，最晚 20.30/27.82s。C64 尾部预填占 16.30s。共同生成 10.48/13.47s，满载 855.38/1083.39 tok/s，严筛 28/32、62/64，端到端 172.51/433.01 tok/s，6 条截断均复制退化。局部策略单轮达到恢复时间目标；初始碎片状态有差异，长期稳定性尚待验证。C64 有效吞吐和历史正常轮 432.26 接近。

#### 局部小页候选 C128 回归 kv128-2pZbgi

auto（ep8-YBYAZW）、fixed3（ep8-8jxMVu）各跑 256/1024/1024。六轮隔离合计 768/768，活跃峰值均 128，loops=0。256 稳态 4091.7/4371.2；1024 两轮稳态均值 4169.95/4294.45，端到端均值 3657.4/3747.8 tok/s。fixed3 较历史 4307.3 低 0.30%。固定长度测试用于测速，不计完整长答质量。

另取连续 active=128、pending=0 的区间，1024 两轮 auto 为 4056.6/4168.9，fixed3 为 4198.8/4254.8 tok/s。完整落在区间内的 CMD_DSPARK_DP 覆盖 98.92%–99.51% 的时间，fixed3 单步中位 64.11/63.22ms。

#### 八卡 DSpark 分段计时 dptime-U7Jdi6 / ep8-gG4AD9

在 worker RPC 内按 rank 记录草稿及准备、验证、选择、提交。fixed3 三轮隔离均 128/128；1024 两轮基准稳态 4329.1/4408.1，连续满载 27.85/27.83s、4265.6/4335.4 tok/s。计时版仅作诊断。

只取满载窗口内完整 K3（2 个草稿）样本 3488/3528 条，四段均值分别为 3.858/58.062/0.022/0.155ms、3.853/57.025/0.018/0.154ms，验证占四段总时 93.50%/93.41%。八 rank 验证中位数（含少量 K6）极差仅 0.04/0.05ms；包含同步等待，不能据此认定各卡实际计算量一致。按每步产出不变估算，4300→4800 需每步省约 6.4ms，超过草稿阶段全部用时。

#### 验证执行计划检查 sram128-UWpYRM / sh16-Z9mfRP

ep8-bowa1d C128×1024 通过，稳态 4344.9，E2E 3792.0，但 SRAM_PROF 样本为零，汇总脚本空列表越界。ep8-PERH2Y C128×256 通过、稳态 4505.3，但 SH16 active 标记未出现，按门禁停止，不计优化收益。select_verify_plan_batch(16,3) 按 48 个位置选 B_plan=8，SH16 要求 bk.B_local=16，且仅修改后备 SRAM 分支。后续在动态 MoE 路径按实际 B_local 与 k_ver 采样。

#### 动态 MoE 诊断 dyntrace-UPreY1 / ep8-j8wamw

八卡 C128×1024 fixed3 隔离 128/128，稳态 4318.5，E2E 3748.5，实际生成 130975 tokens（#170 在 927 tokens 正常 stop）。连续满载 28.14s，3488 条完整 K3 rank 样本均为 ep8_hc_sh13=1、TG_ver=384。40 层累计主机时间均值：准备 5.705、前段提交 1.649、路由返回等待区间 40.365、CPU 设置 0.362、执行提交 0.191、后段及同步 9.094ms。各段按主机观察界限划分，异步设备计算和集合通信可跨段，不能把 40.365ms 解释为纯通信。健康快照 RoCE 不可纠正计数增量 2。

#### 逐层定位 layertrace-EGgaqu / ep8-b7g3pp

八卡 C128×1024 fixed3 隔离 128/128，稳态 4351.2、E2E 3809.4；连续满载 27.66s。3456 个 K3 rank 样本的 40 层准备/前段/路由等待/CPU设置/提交/后段均值为 5.432/1.659/40.050/0.366/0.187/9.026ms。rank 0 的 432 个完整步中，第 1 层准备均值 5.301ms，第 14 层 0.125ms。第 1 层包含等待 Engram 异步读取、主机到卡传输及启动第 14 层读取，需对照后判别主要来源。模型 Engram 两层权重和比例表各约 94.42GiB；当前读取使用 pread，分片行缓存未命中时每行取权重 256 字节和比例表 8 字节。

#### Engram 第 1 层文件缓存预热 l1warm-QbG2Nn / ep8-H0aSKZ

同一八卡服务 fixed3 C128×1024，预热前一轮、预热后两轮。仅预读第 1 层权重和比例表，耗时 36.82s（不含在请求吞吐中），驻留量 48.69→89.29 GiB，总量 94.415 GiB。三轮隔离合计 384/384，loops=0。384 条测速输出中 382 条到长度上限，另两条 961、939 tokens 正常 stop。

| 指标 | 预热前 | 预热后 1 | 预热后 2 |
|---|---:|---:|---:|
| 稳态 tok/s | 4349.6 | 4729.4 | 4741.5 |
| 连续 128 路满载 tok/s | 4269.92 | 4637.58 | 4664.13 |
| 请求端到端 tok/s | 3768.5 | 4127.5 | 4096.0 |
| rank 0 第 1 层准备 ms/步 | 5.608 | 1.562 | 1.610 |
| rank 0 验证 40 层 ms/步 | 56.907 | 51.513 | 51.547 |

预热后稳态均值 4735.45（+8.87%），持续满载 4650.86（+8.92%），端到端 4111.75（+9.11%）。单次先后对照，系统缓存可被回收；按每轮墙钟省约 2.89s 粗估，约 13 轮同等负载可抵消本次预热成本。需用无逐层计时版本验证重启收益。

#### 第 1 层补读与重启复测 l1fill-2lty5J / ep8-IdWbQi

kvpages-8kwA86 无逐层计时，八卡 fixed3 C128×1024。服务 READY 后按缺页所在 2MiB 块预读两遍，耗时 41.56s（另计），实际读取 94.415+22.121 GiB，驻留由 70.988 增至 94.415 GiB，三轮后依次为 93.780、93.188、92.762 GiB。隔离 384/384，测速 384 路全部生成 1024 tokens，loops=0，三轮 gate PASS。

| tok/s | 一 | 二 | 三 | 均值 |
|---|---:|---:|---:|---:|
| 稳态 | 4709.2 | 4747.1 | 4732.7 | 4729.67 |
| 连续 128 路满载 | 4615.79 | 4663.86 | 4652.48 | 4644.04 |
| 端到端 | 4096.9 | 4120.0 | 4103.0 | 4106.63 |

较同二进制历史 fixed3 均值 4294.45 高 10.13%，与逐层计时版预热后 4735.45 接近。尚无证据表明从 89 GiB 继续补读至全部驻留有额外收益。该组测生成速率，未验收自然语言完整性。

#### 双层预热对照 pairwarm-awEq6R / ep8-JUfd9d

同一八卡服务 fixed3 C128×1024，先单层后双层，各两轮，隔离 512/512、测速 512/512 均输出满 1024 tokens，loops=0。仅预热第 1 层耗时 33.63s；追加第 14 层耗时 70.65s，期间第 1 层驻留降至 90.454 GiB，再补读耗时 18.50s。前后稳态均值 4720.9→4736.9（+0.34%），持续满载 4624.09→4665.51（+0.90%），端到端 4099.3→4099.4 tok/s。差异小于轮间波动，C128 短上下文保留单层预热。双层对照最后仍有第 14 层 94.125 GiB 驻留，后续同机对照需记录两层驻留，不能只看启动预热参数。

#### 常驻读取线程 persist-MjopQE / ep8-1tFxes

PAIR16 8/8 命中，256/1024/1024 三轮隔离 384/384，loops=0。两轮 1024 稳态 4740.7/4766.4，持续满载 4660.90/4677.03，端到端 4073.0/4070.8；#419 在 1020 tokens 正常 stop。较 l1fill 稳态均值 +0.50%，端到端 -0.85%，本轮未记录第 14 层驻留，暂不采用。逐层基线 rank 0 的 432 步中，索引层前 8 个后段累计 5.853ms，包含设备等待，非可直接节省量。

#### 索引层前设备衔接 idxchain-TuU1DO / ep8-hFdK5N

八卡 IDXCHAIN 8/8 命中。仅 B16/K3、无树、无 host KV、下一层压缩长度 ≤512 且非第 14 层时，允许设备 fence 衔接索引层。256/1024/1024 三轮隔离 384/384，loops=0，#644 在 1020 tokens 正常 stop。两轮 1024 稳态 4750.0/4766.4，持续满载 4665.72/4665.01，端到端 4090.4/4099.4。稳态均值 4758.2（较 l1fill +0.60%），端到端均值 4094.9（-0.29%），不足以支持替换。八个后段累计等待并非可直接回收的时间。后续以 kvpages + 第 1 层预热为参照。

#### 单层预热并发对照 warmcurve-zlrR4K

kvpages 八卡，auto ep8-xpAkyY、fixed3 ep8-5blPVn 各按 C128→64→64→128，每路最多 1024 tokens，英文技术写作。隔离 768/768，8 轮 gate PASS、loops=0。下表各两轮均值，DSpark 时间取两轮连续满载窗口内命令中位数的均值。

| 并发/模式 | 稳态 tok/s | 持续满载 tok/s | 端到端 tok/s | DSpark ms/步 |
|---|---:|---:|---:|---:|
| 64 auto | 3124.25 | 3083.41 | 2741.35 | 56.38 |
| 64 fixed3 | 3196.85 | 3156.52 | 2840.50 | 42.35 |
| 128 auto | 4744.30 | 4651.30 | 4097.15 | 57.19 |
| 128 fixed3 | 4712.90 | 4628.15 | 4075.80 | 57.60 |

健康计数需另取 smart_dyn_k_tree6_steps，C64 auto 两轮增加 394/372，fixed3 为 0。整轮每槽每步 2.745 vs 2.129，含隔离和恢复；auto 步耗时增加约 33%，抵消产出提升。C128 auto 仅 5/13 个 tree6 步，主要为 K3。截图没有对应题目、长度及计时定义，不能据此认定同口径达标。

#### 短输入规则序列 shortseq-k4VWG6 / ep8-F2zK7i

auto，第 1 层预热 20.10s。C1 端到端 254.01 tok/s；随后 C64 每路独立标签、换行及完全相同的 1～800 序列，离线逐字核验 64/64，均 stop。102528 tokens / 14.33s，端到端 7155.01 tok/s。SSE 共同区间 12.778s，12 个完整秒每路都有内容，最大间隔 489ms。124 个采样中末点已降为 63 路，原全窗口断言失败，未跑 C128；前 123 点连续满载 12.623s，8020.81 tok/s。共享查找命中 17076 次；`g2m_server_sched.cpp` 按预草稿槽整步的 n_em 累加 `prompt_lookup_tokens_accepted`，102022/102528=99.51% 是这类步的产出占比，不能当作逐 token 草稿接受率。C1 已先输出相同正文，属热共享序列场景。

#### 短序列复测 shortseq-qnAMZq / ep8-E8Ipic

预热 26.52s，C1 端到端 255.62 tok/s。C1→64→128→128→64 全部 385/385 标签及全文逐字正确、stop。四轮共同窗口采样均为目标活跃数且无排队。C64 满载 7982.92/8135.85，端到端 7121.57/7314.31；C128 满载 9472.15/9468.34，端到端 8440.65/8529.95 tok/s。两轮 C128 各有连续 21 个完整秒所有请求均有内容，预草稿步贡献 99.678%/99.687%，仅代表热共享规则序列。

C128 共同区间内最长内容间隔约 105/140ms，收尾最长 1229/1219ms。后两个间隔中完整落入的 CMD_PREFIX_SAVE 分别 104/122 次，共 841.93/960.64ms，CMD_MOVE_SLOT 29/7 次，共 191.56/45.92ms。每轮健康计数均新增 128 次生成后保存。关闭保存的独立实验以实际 saves 增量为准，READY 和 health 静态开关在原代码中写死为 true。

#### 关闭 Prompt Lookup 对照 nolookseq-nQ55DZ / ep8-IwISm7

同一八卡 kvpages、auto、测试顺序及逐字门禁，预热 18.10s，385/385 正确 stop。预草稿产出和共享命中均为零。C1 端到端 254.27。C64 满载 7433.05/7554.62、端到端 6716.08/6824.02；C128 满载 8793.18/8767.43、端到端 7891.92/7866.07。首轮 C128 共同区间 223 个采样中连续 222 个满载，第二轮 224/224，两轮各 23 个完整秒全路推进。

开启查找相对关闭，C64/C128 满载均值 +7.55%/+7.86%，端到端 +6.62%/+7.70%。C128 两轮步耗时中位数均值 87.35→80.34ms，每槽步约 5.98→5.95，收益主要来自步耗时。关闭查找后仍有 1124/1121ms 的最长输出间隔。此前 warmcurve 英文技术写作八轮预草稿步产出仅占 0.28%～3.82%（含隔离和恢复），不宜外推规则序列收益。

#### 全关生成后保存 nopost-XY7gGB / ep8-zV0B3b

C1、C64 共 65/65 逐字正确且 stop，生成后保存为零。C64 端到端 7008.95，离线复核满载 7414.12 tok/s、最大内容间隔 77ms，但共享命中和预草稿产出也为零，触发对照条件断言，未执行 C128。`bridgeexact-du2jf7/g2m_server_sched.cpp:535–541` 在 Radix 成功提交后才向共享查找池登记前缀，全关使 C1 无法给下一轮提供共享正文。不可据此直接估算保持共享查找时的提速。后续对照分别保留 C1 种子、限制每步短会话保存次数。

#### 短请求限额保存 postbudget-LUoeNm / ep8-AHEBbn

DP8 每 rank 16 槽，多请求活跃、短纯文本（输入 ≤256，偶数提交位置 ≤4096）、无明确 stop_keep_cache 时每步最多尝试两次生成后保存，超额跳过。预热 7.57s，385/385 逐字正确 stop。C64 满载 7921.97/8223.03，端到端 7363.51/7742.65；C128 满载 9339.92/9369.81，端到端 8600.79/8865.37。较 ep8-E8Ipic 两轮均值，C128 端到端 +2.92%，满载 -1.22%，最长内容间隔 1229/1219→310/195ms。C128 保存 4/7 次，共享命中 34197/34308 次。首路最后内容至最后请求完成 1.107/0.294s，区间内完整保存命令 27.33/47.72ms，首轮仍有 11 步 DSpark 合计 901.19ms。跳过的 KV 未延迟补存，多轮追问代价仍需验证。

#### 仅保存首条种子 seedonly-iwdZFJ / ep8-L7HXS3

预热 17.58s。C1 保存 1 次，其后四轮生成后保存均为零，385/385 逐字正确 stop。C64 满载 7893.07/8149.22、端到端 7379.43/7744.47；C128 满载 9369.81/9379.28、端到端 8879.75/8944.18，连续 21 个完整秒全路输出，最长内容间隔 151/164ms。C128 相较默认版，端到端均值 8485.30→8911.97（+5.03%），满载 9470.25→9374.55（-1.01%），首路最后内容到最后一路结束 1.530/1.224→0.237/0.167s。后续会话不再新增生成后检查点，仅用于观察收尾开销，非部署策略。

#### 限额保存英文写作回归 budgetcurve-MfMzWl / ep8-uWRur4

auto，C128→64→64→128，四轮隔离 384/384、gate 通过、loops=0。C128 稳态 4453.8/4722.4，持续满载 4385.85/4637.54，端到端 3947.8/4166.1；C64 稳态 3183.7/3239.4，持续满载 3118.81/3160.94，端到端 2758.4/2749.5。C128 端到端均值 4056.95，较默认 auto 4097.15 低 0.98%；C64 均值 2753.95，较 2741.35 高 0.46%。首轮第 14 层驻留仅 2.467 GiB，默认对照 47.662 GiB；首轮满载 DSpark 四等分步均耗时 64.35→60.79→59.39→58.76ms，末轮全程均值 57.23ms。初始缓存及动态深度不同，不能归因于保存限额。实存 93/57/59/94，共 303/384。默认版历史日志按相邻 DSpark 命令之间保存数离线截断，每步最多 2/4/6 次预计保留 304/375/383 次；规则序列对应 26/48/68 次（含首条）。这是固定原时序的估计，不等同实际命中。暂保留默认策略。

#### C128 两轮追问 turns-xXYI78 / ep8-9tXEPo、ep8-WgxaMh

每版先做 C1，再两批独立 C128。首答 1602 tokens，追问带完整历史、要求只返回首行标签；两版共 514/514 首答逐字正确、514/514 追问标签正确且 stop。追问使用非流式接口，延迟为完成时间。默认每批 128/128 路命中 ≥1500 tokens，命中量 212990/212992（每批总量 215552），每批 73 路驻留恢复、55 路加载。追问墙钟 48.771/48.875s，P50 26.925/26.925s，P95 46.942/47.056s；两轮合计 73.792/73.525s。每批 128 次 PREFILL_SLICE 累计 41.16/41.25s。

限额版首答保存 9/7 次，每批 73 路命中、55 路零命中，命中量 121462/121468。追问墙钟 37.874/37.695s，P50 27.318/27.018s，P95 37.802/37.622s；两轮合计 61.766/61.290s。第一批 73 次 PREFILL_SLICE 共 25.70s，另 7 次 PREFILL_DP 共 6.41s。零命中请求可走批量预填，命中请求仍逐路恢复，需优先改善缓存命中后的短尾调度。

#### 驻留会话批量恢复 parkbatch-ei895L / ep8-aySfzQ

八卡每 rank 16 槽，非分页、纯文本、无引导或 prompt logprobs、replay_min_pos=0，已驻留前缀 ≥256、总长 ≤4096、尾长 1–64 时从恢复位置进入批量预填，不重置 KV。保留默认生成后保存。C1→C8→C128→C128，预热 14.79s，首答和追问各 265/265 正确。相较 turns-xXYI78 增加 C8 门禁。两批 C128 首答保存各 128 次，追问各 128 路从驻留槽恢复，缓存 212980/212992（每批总量 215552），整批非流式追问 1.959/1.930s，P50 1.884/1.851s、P95 1.938/1.890s，两轮合计 27.436/26.588s。对比默认版均值，整批追问 48.823→1.945s（约 25.1 倍），两轮合计 73.659→27.012s。默认每批仅 73 路驻留恢复，另 55 路加载，故提速包含驻留复用率变化。

日志 PARKBATCH 共 263 次，八 rank 均命中。两批 C128 的 PREFILL_SLICE 仅 1/0 次，DSpark DP 7/8 次合计 503/498ms，保存命令 129/128 次合计 926/937ms，移动槽位 10/61 次合计 66/404ms。结果适用于完整历史短标签追问，不能外推至自然语言长答或分页百万上下文。

#### 三轮驻留追问 parkdelta-gNlm1h / ep8-lq8gNC、ep8-8JF2bB

对照为 parkbatch，候选在非分页短纯文本、已有 ≥256 token 保存记录、命中覆盖该记录、偶数提交位置较记录增加 ≤32 tokens 等条件下跳过生成后保存。每版 C1→8→128→128，首答及两次追问各 265/265 正确。C128 两批首次追问整批完成 2.094/2.326→0.601/0.917s，第二次 2.311/1.797→1.928/1.834s；两次合计均值 4.264→2.640s（减少 38.1%）。首次追问每批生成后保存 128→0，第二次均保存 128。两版 C128 每批两次追问各 128 路驻留恢复；第二次每路命中 1686/1699 tokens。此结果限驻留槽连续复用，需另验槽位换出。

#### 缓存换出压力对照 churn-SluzBN / ep8-4ddWnz、ep8-v5q4AK

每版 C1→128 首答→追问→插入另一批 C128 完整生成（128/128 驻留槽全部换出，插入墙钟 24.66/24.65s）→第三轮追问。全部 514/514 首答与追问正确。默认保存版（ep8-4ddWnz）首次追问 1.970s，第三轮 34.328s、P50 17.425s、每路缓存 1686，保存 128 次；parkdelta 跳过保存版（ep8-v5q4AK）首次追问 0.916s，第三轮 66.219s、P50 33.436s、每路缓存 1662–1686，第三轮保存 128 次。两版换出后 `park_resumes_total` 增量均为 0、Radix 命中 128，即全部走逐路前缀加载；跳过保存版因检查点覆盖较少、恢复计算更多而慢 1.93 倍。结论：跳过增量保存只适用于驻留槽连续复用，部署需按驻留状态分支——驻留时跳过、换出前保留完整检查点。

#### Prefill 峰值四模式对照 pfpeak-base-97k83Q 等（对标 63.8K）

四模式各测单路 128K 冷、32×16K、64×16K、16×64K 独立冷预填（唯一前缀）：

| 模式 | T1 单路128K | T2 32×16K | T3 64×16K | T4 16×64K 峰值 |
|---|---:|---:|---:|---:|
| base | 27,652 | 16,163 | 16,311 | 47,261 |
| `G2M_PF_MACRO_T=2048` | 25,170 | 16,155 | 16,334 | 47,261 |
| `G2M_CHUNKED_PREFILL_SLICE=4096` | 27,590 | 16,168 | 16,293 | 47,261 |
| combo（+SHARE=90） | 25,487 | 16,194 | 16,181 | 47,261 |

三个环境变量全部无收益。EP8TRACE 分析（base）：全部 486 次 `CMD_PREFILL_SLICE` **零重叠**，span 103.97s 内 busy 88.0s（util 84.7%），`CMD_PREFILL_DP` **一次未触发**——预填在全服范围严格串行，这是并发聚合（16.2K）反而比单路（27.7K）低 41%、且 32 路与 64 路完全相同的根因。

根因定位：`g2m_server_sched.cpp:205 constexpr dp_pf_max_len = 2048u`——超过 2048 tokens 的 prompt 永远不进 DP wave（八卡各预填一条的并行路径），只能走全局串行 slice；且 wave 要求成员 prompt **精确等长**（`prompt_ids.size()==plen`）。wire 侧 `kMaxDpPfTokens=131072` 缓冲本就支持 131072。改动：`dp_pf_max_len → kMaxDpPfTokens`（`dpfpeak-nIKujU`，SHA256 `17c6b58b…`，底座 bridgeexact 源），配 tokenizer 离线构造等长 prompt（`Wxxx` 唯一头 + ` alpha` 填充，断言精确 token 数）。

##### DP wave 双轮对照与根因反转（`dpf-base-GIuIaQ` / `dpf-patched-gUyPdl` / `sramdpf-AQ2S6l`）

| 版本 | 改动 | T1 单路128K | T2 32×12K(等长) | `CMD_PREFILL_DP` | `CMD_PREFILL_SLICE` |
|---|---|---:|---:|---:|---:|
| base | 无 | 25,604 | 12,447 | 0 | 350 |
| patched | `dp_pf_max_len=131072` | 27,427 | 7,292（peak1s=216K） | 17 | 70 |
| sramdpf | + `sram_pf_ok` 去 `!dp_mode` | 27,427 量级 | 7,292 量级（wave 6.06–6.27s 与 patched 完全一致） | 17 | 70 |

- **wave 确实触发了但单命令 6.1s/96K tok**（聚合 15.5K，且阻塞 decode：patched T2 ttft 尾部 30.4s vs base 10.9s）。T3/T4 两轮客户端都在 64 连接突发处 `BrokenPipeError`（服务端 0 报错，91 req 全完成——见 `dpf-base-GIuIaQ/server.log` 尾部），需带重试的 `ep8_dpf_test2.sh` 补测。
- **根因反转（静态考古）**：我们的 8 卡 `profile=throughput` 走 `dsv41_engine.cpp` else 分支 `use_tp4_dense_=false` → `use_hbm_fp8_moe_=true、use_sram_fp8_moe_=false`，而 `sram_pf_ok` 要求 `!use_hbm_fp8_moe_ && use_sram_fp8_moe_` → **`sram_pf_ok` 在本配置恒假**，改它必为无操作（wave 耗时两轮完全一致印证）。真正在 `dp_mode` 下门控的是 `hbm_pf_ok = !(is_dp2_tp4() && dp_mode) && …`；`is_dp2_tp4()=use_tp4_dense_ && dp_groups_>1` 在 DP8 为 false → **`fast_pf128` 在 wave 中很可能本来就真**。wave 慢在 `run_prefill_chunk(pf128_, dp_mode=true)` 的 `use_dp=true` 全局分支（`(!use_tp4_dense_||tp4_fsdp_sp4) && (dp_mode||sp4_mode)` → `prepare_prefill_chunk(use_dp=true)` 的 8 卡全局 AG/all-to-all 路由与 lockstep 同步），不是入口门。已建仪器化探针 `pfprobe-zfYT9n`（SHA256 `cb127309…`，`G2M_PF_PROBE=1` 打印 rank/chunk 级 `hbm_pf_ok/fast_pf128/use_dp`），排队下一轮 8 卡空闲时跑 T2 取真值。

#### C128 DSpark 深度对照 kab-6UNpvz

|策略及证据目录|256 稳态|1024 稳态|1024 端到端|1024 tokens/步|
|---|---:|---:|---:|---:|
|auto ep8-dFUSYG|3873.8|3977.1|3504.7|250.62|
|fixed3 ep8-Jfi8ym|4148.1|4046.7|3561.6|251.52|
|fixed2 ep8-kCdRDk|3668.2|3523.4|3199.6|207.39|
|fixed1 ep8-6SSS9s|3285.9|3038.4|2857.9|127.75|

吞吐单位 tok/s。三种固定策略各两轮隔离均 128/128，吞吐门禁全部通过，实际活跃峰值均 128。fixed3 在 1024 轮生成 131043 tokens，整轮 36.79 秒；累计健康计数 K3 644 步、K6 11 步。相对 auto，256/1024 稳态分别 +7.08%/+1.75%，1024 端到端 +1.62%。单轮差距尚需复测。

#### C128 复测与 C256 限制 k46-5UGGAJ

|策略及目录|256 稳态|1024 稳态两轮|1024 稳态均值|1024 端到端均值（tok/s）|
|---|---:|---:|---:|---:|
|fixed3 ep8-P9eFXw|4435.3|4280.0 / 4334.6|4307.3|3764.4|
|auto ep8-kBmnro|4294.4|4257.9 / 4309.6|4283.8|3743.7|
|fixed6 ep8-DC9JdY|3371.2|3440.5 / 3565.5|3503.0|3022.9|
|fixed4 ep8-TkZE0E|3276.6|3289.6 / 3443.0|3366.3|2964.2|

12 轮均通过隔离和吞吐门禁，活跃峰值均 128。fixed3 长输出均值领先 auto 0.55%，小于各自两轮波动；保留 auto 为默认，fixed3 作对照。K4/K6 每步多产出但净吞吐下降。

ep8-Te9eAj 在 CLI 校验阶段退出，未产生 C256 实测。g2m_server.cpp 以 DP 组数乘每组槽位计算最大并发；DP8 模式限 16 槽，八卡 DP2×TP4 模式最多 64 槽，两者上限均 128。g2m_server.cpp 与 src/dsv41_dspark_batch.cpp 另有大批次 TP4 依赖；不能靠提高队列长度或只改 CLI 达成 256 同时活跃。

#### 八卡交互拓扑对照 ep8-hULgyX

DP2×TP4×EP8，32K、paged=1、每组 64 槽。单路 42 正常结束，C128 在隔离阶段 300 秒超时，活跃峰值 124，未进入吞吐测试。health-256.json：累计仅 2 步解码，FB96/FB128 均 0，批量及 DP 预填关闭，KV 池剩 3607/3855 帧。RoCE 不可纠正计数 +3，链路切换 +0。另在 link-pwosoty1 两次独立快照间（32 秒、192 端口）发现 hbl_0/20 +1，不能据此归因之前的超时。保留 DP8×EP8 主线。

链路复核：75 秒窗口内 hbl_0/20 和 hbl_1/12 各增加 1。历史 DP8 的 fixed4、fixed6 测试也各累计增加 3 且通过，auto、fixed3 复测均为 0。因此错误增量不能单独解释超时，也不能把跨轮速度差全归于 K 值。

#### 长上下文 128 请求基线 ep8-rH41DD

|输入档|共享检索首字 p50/p95 秒|独立冷检索首字 p50/p95 秒|冷输入整轮 tok/s（约）|共享写作原始输出 tok/s|
|---|---:|---:|---:|---:|
|32K|38.77/71.20|78.59/150.21|26012|538.41|
|64K|47.07/85.94|140.14/266.71|29643|453.95|
|128K|56.72/101.32|272.78/516.11|30819|392.14|

共享与独立检索各 384/384 精确答对并正常结束。共享、独立检索、共享写作的活跃采样峰值分别为 2、1、68；128 是同时发起数。写作复用同一文档，384 token 上限，验收只检查开头代码、文本长度和结束类型（允许 length），不能计为完整作文有效吞吐。三档共享检索分别命中 24576、57344、122880，仍有约 7470 tokens/请求未复用。调度器长文按 8192 对齐保存，实验版增加靠近末尾的 256 对齐保存点，待验证命中、首字、冷启动开销与正确性。

#### 尾部缓存对照 tail-rxwKkS / ep8-nsryP7

|档位|共享命中 tokens|共享首字 p50/p95 秒|p50 降幅|共享检索活跃峰值|写作活跃峰值|
|---|---:|---:|---:|---:|---:|
|32K|31744|21.504/37.663|44.5%|4|128|
|64K|64512|27.768/49.761|41.0%|4|128|
|128K|130048|37.277/65.103|34.3%|3|125|

共享检索 384/384 精确通过，每路多复用 7168 tokens。单路冷启动首字 1.364/2.249/4.406 秒，与原版接近；独立冷检索抽查每档 4/4，不代表新版独立 C128。逐条核查两版写作结果，合计 768 条全部 finish=length，原始输出速度仅用于调度诊断，不计有效吞吐。尾部补点仅适用于不超过 131072 tokens 的指定路径，百万上下文另测。

### 八卡空载复核

`ep8-iqKTiF`（interactive，DP2×TP4×EP8，分页 KV，32K）与 `ep8-PxsDG4`（throughput，DP8×EP8，非分页 KV，128K）均开启 DSpark、4096 MiB 前缀缓存、128 个活跃槽、队列 512。两组都答对了 11/37 token 的短题；2048/2074 token 随机词前缀后接算术题时，各自 4 次均未给出正确最终答案，缓存命中均为 0。DP8 的作者 Smoke-8 两种温度共 16/16，平均 2.78 token/步。该结果只覆盖短题。当前使用 1214-UNCENSORED，现网权重版本未知。

启动诊断：`synDeviceAcquireByModuleId` status 8 对应 `synapse_runtime.log` 的 computeFD -12 和 `journalctl -k` 的 order:9 分配失败。检查 `/proc/buddyinfo` 两 NUMA 节点 Normal 区，按需对本轮 EP8 只读分片用 `POSIX_FADV_DONTNEED` 释放文件缓存，待连续内存恢复再起服。

### 八卡预填分界对照

`ep8-DG8j11` 与 `ep8-9c0CFk`（后者设置 `G2M_DECODER_REPLAY_TAIL=0`）均通过 16/16 短题，但 4152、16451 token 的作者检索均失败。固定随机词和末尾算术题，现网 537、2055、4123 token 均只返回 42，本地两轮均未通过。关闭尾段回放不能修复。后者 125、127 token 正常，两个 128 token 样本异常，131 token 仍有答对样本。不同长度使用不同随机词，尚不足以证明严格阈值。`src/dsv41_prefill.cpp:5311–5358` 中 `chunk_sz=min(128,max_prefill_tokens)&~1`，DP 模式的整块 128 可跳过短输入动态路径。下一步对照较小块和默认块。

`ep8-OBeO2a` 在 `ep8-9c0CFk` 基础上只加 `--max-prefill 96`。短题 16/16，长度扫描 15/15，两种 Thinking 共 6/6，4152 和 16451 token 检索均正确，但整轮各需 45.133、188.256 秒（输入量/墙钟 92.0、87.4 tok/s），2K 共享前缀仍报 cached=0。这是正确性参照。连续整数题 C1 1/1（169.3 有效 tok/s），C8 6/8（670.45 有效 tok/s）：1083 行误写 109109，1085 行超过 40 项，两行均到 256 token 截断。C1 与 C8 题目不同，尚需同题串并行对照。

### 历史四卡记录

**结论**：41 机（8×Gaudi2）用 11-08 社区安装 + `DeepSeek-V4.1-Flash-1017-dealignai-tp4-pp1-20261108-201656` 在物理卡 accel0/3/5/7 上 **READY**，接口 `http://10.174.142.41:18552/v1`（容器 `dsv41-1cat-repro`，镜像 `vllm-gaudi-engine:026d5af`，面板 `serve_deepseek_v41.py` 进程，日志 `/data/evidence/1cat-repro-20261220/logs/20261220-063715/`，启动到 READY 共 **1048 s ≈ 17.5 min**）。API key = `sk-fcefd527a6c553783461df49efd1d6ee5fa4a93c62147945`（`community-installation/api-key`），`served_model_name=DeepSeek-V4.1-Flash`，ctx 524288。

### 8.1 起动过程中击破的 4 个坑（按出现顺序）

1. **设备锁 `HPU module 3 already has an owner`**（`serving_resources.prepare_serving_resources` 的 `fuser /dev/accel/accelN` 检查）：
   - 根因：**重启后 accel↔module_id 映射洗牌**。当前映射 **accel0=2, accel1=7, accel2=3, accel3=6, accel4=0, accel5=4, accel6=1, accel7=5**；settings 里硬编码 `HABANA_VISIBLE_MODULES=2,3,0,1` 对不上传入的 accel0/3/5/7（它们的 module_id 是 2,6,4,5），module3 解析到 accel2 但 accel2 不在容器里 → fuser 误判。
   - 修法：`$RUN/settings.json` 改 **`HABANA_VISIBLE_MODULES="4,5,2,6"`**（= accel5,7,0,3 的 module_id，保持 11 月 TP0→card5/TP1→card7/TP2→card0/TP3→card3 顺序）+ 新 `device_lock_dir`。`HLS_MODULE_ID` 由 worker 按 `modules[device_index]` 自动覆盖，不用改。
   - 注：11-10 gated run 是 leased_run，`prepare_serving_resources` 被跳过，所以当时没暴露。
2. **`FileNotFoundError: native/deepseek_v41_unique_build.json`**（`load_native_operators` → `load_unique_expert_operators`，因 3 个默认 True 开关 `MHC_RRMS_POST`/`DSPARK_VOCAB_SOFTMAX`/`DSPARK_W2_REDUCE_N256` 使 `optional` 非空）：
   - 根因：venv（e2266e0）的 `load_native_operators` **无条件**调用 unique 加载；split-clean 树（11-08 14:57）有 3 行修复「base native 已注册的 optional 才跳过，缺的才加载 unique」。base `libdeepseek_v4_gaudi2_kernels.so` 已含这些 op → 不需要 unique build。
   - 修法：把 split-clean 的 3 行**打到 venv**（备份 `.../entrypoints/deepseek_v41.py.bak-unique-skip`）。unique 文件全盘 find 不存在（以前是 gated 隔离目录）。
3. **`ValueError: Prepared shard topology differs from the runtime topology`**：
   - 根因：安装 settings 的 `model=1017-dealignai-prepared` 是 **TP2×PP2 legacy**（manifest: tp2 pp2, pp_layer_ranges [[0,20],[20,40]]）；TP4×PP1 必须用 `DeepSeek-V4.1-Flash-1017-dealignai-tp4-pp1-20261108-201656`（tp4 pp1, [[0,40]], 4 个 engram-tp0..3）。
   - 修法：`$RUN/settings.json` 改 model + sidecars（该目录下 sidecars/ 四个：wo_a_fp8/attention_dense_fp8/engram_fp8/expert_n256）+ `runtime_profile` 指 gated 的 `dual-deployment/prepared-start-205957/runtime.json`（它多带 tp4-pp1 sidecars 4 个 manifest 和模型 manifest 的 sha256 指纹）。
4. **NaN：`RuntimeError: Device loop repair produced a nonfinite hidden state`**（warmup 全过之后，`_initialize_kv_caches` → `_dummy_run(tokens=1)` → `_validate_device_sampling_warmup` → `_validate_device_loop_repair`）：
   - 就是 11-09/11-10 没解决的老 NaN。11-09 `c1-output-probe-040426/failure-analysis.json`：**attention core 输出有限，但 `attention_pre_reduce` 起全 NaN（所有 rank）** → 产生在输出投影段（`_finish_output`/`project_output`）。侧车 safetensors 无 NaN、channel_scale 无 0。
   - **绕法（生效）**：settings env 设 **`VLLM_HPU_DSV41_WOA_OUTPUT_ROUNDTRIP=0` + `VLLM_HPU_DSV41_PREFILL_OUTPUT_PROJECTION=0`**（前者 TP4 fastpath 默认开，后者依赖它否则 `validate_prefill_region_config` 报 "Compiled prefill output projection requires: wo_a output roundtrip"）。关掉后 decode 走 `custom_deepseek_v41_woa_fp8_gaudi2` + BF16 wo_b 线性投影，**C1 warmup 通过 → READY**。
   - 代价：prefill 失去 fp8 编译投影快路径（见 8.2 数字）。**根因未修**（fp8 roundtrip 算子在 1/4-token 冷路径产出 NaN 是确定性还是别的仍未知）。

### 8.2 验收（251 → 10.174.142.41:18552，T=1.0/top_p=0.95/seed=42，stream，include_usage）

| # | prompt tokens | cached | TTFT | prefill | decode | finish | 输出 |
|---|---|---|---|---|---|---|---|
| 冒烟 | 43 | 0 | — | — | — | stop | reasoning "…4…" → content "4" ✓ |
| 冷 16K #1 | 13,122 | 0 | 44.0 s（含首请求 prefill 编译，服务端随后 07:15:08–44 还在 overlap 编译） | ≈298 | 3.83 ms/tok（261 tok/s，155 tok） | stop | 连贯，末尾 FINISHED ✓ |
| 冷 16K #2 | 15,792 | 0 | **10.40 s** | **1,519 tok/s**（服务端 `Avg prompt throughput 1579.3`） | **2.11 ms/tok（473 tok/s，321 tok）** | **stop** | 连贯，末尾 FINISHED ✓ |

对比文档基线（public_api: prefill 8.9K / decode 10.6 ms / TTFT 1.9 s）与线上 1Cat（prefill 20K+ / decode 250-380 tok/s）：**decode 更好、prefill 慢 ~6×**（关快路径的代价；线上有 DSpark + 私有构建）。

### 8.3 运行态备忘

- 容器：`dsv41-1cat-repro`（`--network host --shm-size 64m --pid host --security-opt apparmor=unconfined --security-opt label=disable --cap-add SYS_PTRACE --ulimit memlock=-1:-1`，bind `/data /opt/habanalabs /mnt/models8t /usr/bin/fuser:ro`，device uverbs0-7 + accel0/3/5/7 + controlD0/3/5/7），entrypoint=`$I/venv/bin/python`，cmd=`$I/tools/serve_deepseek_v41.py $I --host 0.0.0.0 --port 18552 --log-root $RUN/logs --settings $RUN/settings.json --max-model-len 524288 --max-num-seqs 32 --max-num-batched-tokens 16384 --engram-residency locked --engram-host-budget-gib 192 --v2 --enable-prefix-caching`。
- run 目录 `/data/evidence/1cat-repro-20261220/`：`settings.json`（MODULES 4,5,2,6 + tp4-pp1 模型 + 两个 roundtrip/投影关 + WOA 等）、`logs/`、`locks/`。
- 从 251 测：`python %TEMP%\opencode\repro41_accept.py <words> <seed> <max_tokens> <label>`。
- **并行会话 g2m**：13:26 起过 8 卡 `g2m_server --ckpt …-1214-UNCENSORED --weights …/dsv41_ep8 --profile throughput --max-seq-len 1048576 --max-slots 8 --kv-paged 1 --port 18080`（占满 8 卡致本服务 worker 挂起 06:26 那次），经用户同意于 14:25 已 TERM+SIGKILL 停掉；**本服务占 accel0/3/5/7，g2m 可随时重启（要卡时让出）**。
- 12-16 重建的 `lib-out`（8664800B）与安装 native（8755600B）不同，未用。

### 8.4 B 线（1Cat-vLLM-Gaudi 正统复刻）12-21 重启过程与实测

**重启失败链（12-21 11:20 起）**：

1. `docker start dsv41-1cat-repro` 失败 → `FileNotFoundError: native/deepseek_v41_unique_build.json`（`load_unique_expert_operators`，因 `settings.json` 带 `VLLM_HPU_DSV41_DSPARK=1` 使 `optional` 列表非空、有 op 缺 → 走 unique 加载）。
2. 把 `addon/`（12-20 20:21–20:25 构建的 `hpu_dsv41_unique_pt2*.so` 209MB + 227B manifest schema 1）用 root docker 拷进 `native/`（native 是 root 拥有，ubuntu 无免密 sudo，必须 `docker run --rm -v /data:/data ... cp`）→ 新错：`RuntimeError: Unique expert database was built for a different base kernel`（`prepare_native_libraries` 读到同名 manifest 但它是 **additive schema**，缺 `base_kernel_sha256`/`libdeepseek_v41_unique_kernels.so`）。
3. **两种 manifest 同名冲突**：`deepseek_v41_unique_build.json` 既是 `prepare_native_libraries`（完整 unique DB）的触发文件，又是 `load_unique_expert_operators`（additive schema 1）的输入，同目录放一份必冲突。
4. **正解**：恢复 native 干净（`docker run --rm -v /data:/data ... rm` 删掉拷入的两文件），**用 12-20 20:23 成功轮的 `baseline.json`（无 DSPARK=1，且含 `WOA_OUTPUT_ROUNDTRIP=0`+`PREFILL_OUTPUT_PROJECTION=0` 绕 NaN）+ `--v2 --enable-prefix-caching`** 重建容器 —— optional 列表无缺 op → 不走 unique → 直通 init。容器重建后已进入权重加载。

**B 线统一测试脚本**：`/data/evidence/1cat-repro-20261220/ep8_vltest.sh`（打 18552，自动读 `/v1/models` 取 model id；prefill 段 T1 单路128K / T2 32×12K等长 / T3 64×12K等长 / T4 16×48K等长 用 `/v1/completions` + tokenizers 精确等长 prompt，与 g2m `ep8_dpf_test*.sh` 完全同口径；decode 段 C1/8/32/64 走 `/v1/chat/completions` bench.py 同款）。`repro_rebuild_1m.sh` 为 1M ctx 升级版备用（block-size 128 / num-gpu-blocks-override 8193 / engram 224G / settings.json——用前注意 DSPARK unique 陷阱）。
- 12-21 vltest 实测（4 卡 baseline.json）：T1 128K **5,189.7** tok/s、T2 32×12K **986.0**、T3 64×12K **1,506.2**、T4 16×48K **1,483.9**；decode C1 23.1 / C8 12.0 / C32 12.9 tok/s（异常低，4 卡且关 fp8 快路径）。12-20 验收 16K prefill 1,519 tok/s / decode 473 tok/s。已停容器释卡。

### 8.5 g2m 12-21：DP wave 探针、1M C128 首测、上游 GaudiRun #002 移植

- **DP wave 探针**（`pfprobe2-WxM0JB`，`G2M_PF_PROBE=1`）：`hbm_pf_ok=1 sram_pf_ok=0 fast_pf128=1 tp4dense=0 e_loc=56`、`chunk_T=256 use_dp=1`；wave 单命令 6.1s=串行单条 0.78s×8 → **wave 聚合≈串行、无净增益且阻塞 decode**。根因坐实为 `use_dp=true` 全局 40 层 AG 路径；DP wave 不再作为并发 Prefill 聚合突破口。
- **1M C128 首测**（`ep8m-IVADnH`，`--max-slots 16 --kv-paged 1`，`max_conc=128`，`admit-a4sg7M/g2m_server`）：cold 1M ttft 125.39s（8 槽时 ~54s，16 槽变慢待查）；list1 13.7s/1609 tok；**list128 128/128 ok、wall 195.7s、E2E 1,052.5 tok/s、满载稳态 2,827.4 tok/s（33.41s 窗口 active=128/pending=0）**、ttft p50/p95 65.27/125.54s、cached 1,039,104、128 路共同输出 33.58s（33/33 个整秒全路推进，6/6 个 5 秒窗口）。对比 C32 E2E 1,128/稳态 2,194、C64 E2E 1,279/稳态 2,629：**C128 稳态首次反超 C64**；E2E 受入场串行尾预填拖累（每路 211-token 尾 0.5s×128）。
- **上游 GaudiRun main（12-19/20）**：`#002`（29d84a01）解锁 `http_batch_prefill` 对 guided / 短尾 Radix / ResumeParked 的并批（`batch_pf_max_len=128`）；`#3`（a9f2141f）Engram RAM residency+NVMe tiered cache。已把 #002 patch 干净打上 relfix 树并构建 `relfix-cH4s8B/build/g2m_server` 0d83a0ab（备份 `/tmp/relfix-bak-002`），再改 `batch_pf_max_len=256` 构建 14d547ee（`ep8m-12hIcf` 跑测中）；注意 relfix 原树缺 bridgeexact 的尾部检查点补丁（cached 边界 1,032,192 vs 1,039,104），#002 与 bridge 需合并验证。
- 报告 §8.4 B 线重启正解：native 清干净（删拷入的 addon manifest）+ `baseline.json` + `--v2 --enable-prefix-caching`。
- **#002+`batch_pf_max_len=256` 试验（负结果）**：relfix+#002+bridge+bp256 二进制 14a9ffea，文档调到 1,032,401 tokens（cached 1,032,192、尾 209≤256 触发并批）→ `ep8m-CprYMk` list128 128/128 ok 但 wall 266.7s、E2E **772.3**、ttft p50/p95 **137.18/198.82s**、无共同窗口（peak_active 126）——比 admit 基线（1,052.5 / 2,827 稳态 / ttft 65.3/125.5）更差。原因：relfix 树缺 dispatch/admit 期间的多项改动（`take=2` 限流 1M 大 prompt、对齐宏块尾检查点 `add_pre(replay_boundary)` 等），不可单归因 #002。要复测需把完整 upstream main + admit/bridge 改动合并。另确认：16 槽冷 1M prefill 仍 ~54.6s（之前 125s 是并发 ninja 编译抢 CPU；`submit_overlap_chain_after_hcl` 10s 超时是偶发 flake，重跑即过）。
- **社区同款问题（12-21 发现）：Radohead/GaudiRun issue #5**（open，2026-12-21 07:50，Discord #deepseek-41 反馈）：>64K(>R_dec) 部分前缀命中 TTFT 悬崖——100% 命中 0.5–4s，99.8–99.9% 命中（尾 ~1038 tok）TTFT **36–100s**、60K 控制组 0.92s。根因审计（main a9f2141）正对应我们树的同款代码：① 多 DP `ResumeParked` 的 `dp_res_cap=16`（`apps/g2m_server_sched.cpp:2289-2294`）把 1,038-token 尾切成 65 轮 16-token `CMD_PREFILL_SLICE`，每轮进 `run_forward_dynamic(T=16, dp_mode=true)` 跑 40 层 + 纯 TPC indexer；② `BorrowAndParkPolicy::should_borrow_prefill_stage_w2` 要求 `delta_len>=2048`（`include/g2m/phase4a_control_laws.hpp:376`），>R_dec 部分命中尾被挡住借 `PrefillStage` → 禁用 SP4/SP8 + 同步 ingest + pf128 2K 索引；③ 缺 restore/tail timing 遥测。作者 P0 修法：bypass dp_res_cap（走 `use_dummy` + PrefillStage + MME prefill）、`start_pos>decode_hbm_cap && delta_len>=128 && total<=stage_max_seq` 提前借 stage、>64K 尾优先 `overlap-pf256_(40L)`、加遥测。本机试改 P0-3 单条（`start_pos>decode_hbm_cap` 时 `delta_len>=128` 即借 stage，`relfix` 树 `63e3a1b1`）：`ep8m-zeF3Eg` list128 128/128 但 wall 337.9s、E2E **609.3**、ttft 136.4/268.5s、`prefix_restore avg 565.9ms`（vs 26ms）→ 单独放宽导致 128 并发抢 PrefillStage/激进回收，需与 P0-1（短尾并批/use_dummy）或限流组合。
- **issue #1（closed 12-19）修复可移植**：① tokenizer `727ce3b`：新增 3 个 O(N) 自定义 splitter（`unicode_regex_split_custom_deepseek_cjk/v4` 等，避免 32K+ 无标点长文因 libstdc++ regex 栈溢出 SIGSEGV）+ wave 式 O(N log N) BPE（原 O(N²)）；② `--max-prefill` 钳到 `[2..256]`（>256 只涨 scratch 挤压 R_dec/hbmL，SP4 macro_T 自动 2048/rank）；③ docker `ulimit -s 32MiB`。本机 relfix 树缺这些（tokenizer.cpp 差 123 行、unicode.cpp 差 318 行、自定义 splitter 数 0 vs 4）→ 百万 C128 的请求解析/分词开销也可随之下降。
- **1Cat-vLLM-Gaudi 可借鉴 PR**：#54 长 prompt 不驱逐已热短 prefill executor 缓存、#46 MoE prefill 尾组对齐 MME batch 粒度、#45 有界 LRU 复用 MoE prefill shape plan、#43 occupancy 桶+MLA 对齐（+5.62%）、#51 TP4 长 prefill token-owned state+deferred Engram、#56 前缀缓存与 TP4 prefill 融合、#59 TP4 DSpark prefix checkpoint。
- **tokenizer 线程本地词缓存（12-21 新最佳）**：上游 main 的 O(N log N) BPE 只有全局 `cache_mutex_`（128 路同 1M prompt 并发分词锁竞争）；把 word-XVRQej 的 thread_local 4096 词缓存并入 `src/tokenizer.cpp`（`dfb7ef9b`）后，`ep8m-SsxE2N`（1M C128，`--max-slots 16 --kv-paged 1`）128/128 ok：wall **176.5s**、E2E **1,167.2 tok/s**（+10.9% vs 1,052.5）、ttft p50/p95 **56.56/107.18s**（-18%）、满载稳态 **2,836.3**、共同输出 38.89s（38/38 个 1s 窗口 128 路全推进、7/7 个 5s 窗口）、peak_active 128。**
- **上游 pristine GaudiRun main 实测**（本机自编译 `/tmp/gr_main/build/g2m_server`，同权重/descriptor，`--profile throughput --max-seq-len 262144 --max-slots 16 --kv-paged 0 --engram-residency off`）：135,039-token 冷 prefill = **26,164 tok/s**（pc4096）/ **27,093**（pc0）→ 与 relfix 27.7K@128K 一致，**README 35.8K 在本机口径复现不出**；stock engram mlock 188.83GiB 在 440G RAM 上只锁到 55GiB 后失败需 `--engram-residency off`；prompt > max-seq 时 `snapshot_kv_radix` 硬 bounds FATAL。
- **take=2 限流对照**：去掉 admit 的 `take=2`（1M 长 prompt 每轮限 2 候选）→ `ea383069` 1M C128 wall 278.1s、E2E **740.7**、ttft 136.6/208.5s（远差于保留 take=2 的 1,167/56.6/107.2），证明 take=2 对 128 并发长 prompt 入场是正面作用，已恢复保留（最终 best `dfb7ef9b`）。
- **1M C32/C64/C128 三档用新 best（dfb7ef9b，`--max-slots 16 --kv-paged 1`，N≈1,032,365–1,032,401）**：

| 档位 | 首字 p50/p95 | wall | E2E tok/s | 满载稳态 tok/s | 共同输出 | 正确性 |
|---|---:|---:|---:|---:|---:|---|
| C32（`ep8m-CoLYZU`） | 12.81/23.05s | 47.7s | 1,079.3 | 2,188.4 | 21.0s（20/20 整秒） | 32/32 |
| C64（`ep8m-CoLYZU`） | 26.01/48.06s | 88.5s | 1,163.8 | 2,630.7 | 30.2s（30/30 整秒） | 64/64 |
| **C128**（`ep8m-SsxE2N`） | **56.56/107.18s** | **176.5s** | **1,167.2** | **2,836.3** | **38.9s（38/38 整秒，7/7 5s）** | **128/128** |

（历史 admit 基线 C32 E2E 1,128/C64 E2E 1,279 但 C128 仅 1,052；新 best 的 C128 E2E 与稳态均为三档最高，距截图 1M C32 3,007 的稳态差约 27%（C32）/6%（C128 稳态）。）
- **overlap-pf256 尾块（新最佳 `17310a8d`）**：在 `dsv41_prefill.cpp` 末尾 overlap-pf128 前插入 `overlap-pf256(40L)`，对 129–255 token 尾用单个 `pf256_` 40L chunk 并允许回写已恢复前缀最多 `256-rem+2` tokens（`replay_min_pos` 守护），消除 `pf128 + 1-token dynamic` 两段。`ep8m-WVIHWi`（1M C128）：128/128 ok、wall **158.4s**、E2E **1,300.4 tok/s**（+11.4% vs 1,167.2）、ttft p50/p95 **46.52/89.85s**（-18%）、稳态 2,832.2、restore 20ms、共同输出 37.5s（37/37 整秒、7/7 5s）、peak_active 128。二进制副本 `g2m_best_ov256_17310a8d`。
- 1M C32/C64 参考用新 best dfb7ef9b（见上表）：C32 E2E 1,079/稳态 2,188，C64 E2E 1,164/稳态 2,631；DSpark 在 C32/C64 均为 ~5.96 tok/step（K6 饱和），稳态提升只能靠批次效率。
- **最终 best（ov256 `17310a8d` + tokenizer tl cache + take=2 + bp128）三档**：C32 E2E **1,161.2**/稳态 2,209.8（ttft 11.73/20.24s，wall 44.3s，`ep8m-A7rrpE`）；C64 E2E **1,260.5**/稳态 2,650.4（ttft 23.33/41.87s，wall 81.7s）；C128 E2E **1,300.4**/稳态 2,832.2（ttft 46.52/89.85s，wall 158.4s，`ep8m-WVIHWi`）。bp256 在 ov256 上复测 1,285.3（略差于 bp128 1,300.4，保留 bp128）；share95 1,305.1（噪声级，不改默认）。
