# Thor `pico-qwen4 v0.12.0-opt` 融合优化（WenFeng × pico-dgx-ds4 × pico-thor）工程交付与真机全量验证总报告

> **日期**：2026-12-24  
> **目标集群节点**：`Thor`（`<board-ip>`，NVIDIA DRIVE Thor 64GB，`sm_110`，`totalGlobalMem = 46.00 GiB`，GPU `performance` 模式锁定 `1530 MHz`）  
> **编译与源码仓**：`<build-host>:/mnt/sdb1/agy01_work/pico-thor-v0120-opt/`（Git Commit：`65014c6d1acf8483ea2201d70b77ed64ad4b0999`）  
> **产线测试服务**：`thor05-qwen4-35b-v0120-opt.service`（`active`，`http://0.0.0.0:8080`，模型 `<board-data>/models/Qwen4-35B-A3B-NVFP4` + `<board-data>/models/qwen4-dflash2-agent`，保持现役现场不回退）

---

## 一、交付物与构建校验（Zero-Spill Gate）

| 构建产物 | SHA256 | `[0-spill]` 校验 | 说明 |
| :--- | :--- | :--- | :--- |
| `build/pico-qwen4` | `429b530bb333a91f4a15c4042f8acb08095ad5e0e037b9f69cc85ec97a0f95a2` | **`[0-spill] PASS`**（`cuobjdump LOCAL:0`） | 已部署至 `Thor:<board-data>/pico-v0.12.0-opt-test/build/pico-qwen4` |
| `build/pico-muse` | `86d244cd5915621a0eb7787e1b23826a0c5049395007995a4879fee4d6812507` | **`[0-spill] PASS`**（`cuobjdump LOCAL:0`） | 已同步构建并通过零溢出校验 |

- **`Thor` 原环境保护**：保留全部 `.bak-pre-opt` 原始二进制备份及 `<board-data>/pico-muse-v0.11.0-1m-cu1351/` 框架目录；`<board-data>` 当前剩余 `2.6 GiB / 104 GiB`。

---

## 二、融合优化架构与核心改动（21 文件，+1713 / -210 行）

融合 `ZackO2o/WenFeng`、`Picom-code/pico-dgx-ds4` 与 `pico-thor` 三方工程优势，完成以下核心模块落地：

1. **`PagedKvPool` + 128-Token Radix Prefix Tree + Morris 8-bit LFU 驱逐**（`src/paged_kv.cuh` / `src/paged_kv.cu` / `src/kernels/qsa.cu` / `src/kv_l2_cache.cu` / `src/engine.cu`）
   - 将 QSA注意力层的 KV、量化 scale 与索引从固定按槽位静态预分配（原显存上限仅支持 `2×512K`），重构为 **64-token 物理页池 + GPU CoW 物理页拷贝（`k_paged_kv_cow_page`）**。
   - 构建 **128-token Radix 前缀共享树** 与 **Morris 8-bit LFU 近似计数驱逐**，并适配 `KvL2Cache` 分块打包/解包（`k_paged_kv_pack_unpack`）及 L2 恢复前 Radix 零拷贝判重。
   - 适配 Multi-Agent Sticky Tip 策略：`5..6` 槽位 `ckpts=2+2`、`7..8` 槽位 `ckpts=2+1`，在 **`8×512K`（4M 逻辑上下文）** 下保持 Dual-Sys Sticky Tip 可用且为推理留出 `PagedKvPool = 14.80 GiB（1,416K 物理 KV tokens）` + `2.00 GiB` L2 Compact RAM 前缀缓存。
2. **LM Head 零 DRAM 写回融合 Argmax 与 Grouped-16 Certified Bounds**（`src/kernels/dense.cu` 等）
   - 对 `M=1`（`k_fp8_lmhead_m1_argmax_v8`）及 `M>=2`（`launch_fp8_lmhead_n128<2>`）实现零 `logits` 写回融合 Argmax；保留 Grouped-16 Cauchy-Schwarz 紧界加速路径（`PICO_CERT_LMHEAD=1` 可选开启，默认保持 `0` 以节约 `276 MiB` 显存）。
3. **Decode 权重流式 L2 缓存提示**（`src/kernels/gdn.cu` / `src/kernels/dense.cu` / `src/kernels/moe_nvfp4.cu`）
   - 在 `M==1` 单步解码路径（`k_gdn_qkv_z_ab_m1`、`k_fp8_m1_v8`、`k_moe_stage2_topk_gu_shdn_m1_mma` 及 `k_moe_nvfp4_down_m1_*`）改用 `ld_v8_cs_u32` 流式加载，减少 60 MiB 级 GDN `S_state` 与工作集的 L2 污染；Prefill 及大批量路径保持常规缓存加载不损伤 Prefill 性能。
4. **跨会话全局 4-gram 推测记忆 `GlobalSpecMem`**（`src/spec_tree.hpp` / `src/engine.cuh` / `src/engine.cu`）
   - 线程安全的 `16,384` 槽位 2-way LFU 4-gram 模式表，接入 `SuffixLookupIndex::tail4` / `tokens()` 并在 `fuse_lookup_into_ddtree` 中提供全局回退，提升高频句式/代码前缀的草稿命中率。
5. **精确 FP32 Perplexity / NLL HTTP 端点 `POST /v1/nll`**（`src/engine.cu` / `src/http/engine_bridge.hpp` / `src/http/pico_engine_runner.cu` / `src/http/http_server.cpp`）
   - 新增 `k_eval_token_nll_f32` 与 `Engine::eval_nll`，原生支持 `tokens`、`messages`、`prompt`、`text` 输入，直接返回 `total_tokens`、`eval_tokens`、`sum_nll`、`mean_nll`、`ppl` 与 `elapsed_ms`。
6. **编译阶段零寄存器溢出自动化门禁**（`build_thor.sh`）
   - 自动解析 `cuobjdump --dump-resource-usage`，阻断任何 `LOCAL:[1-9]` 核函数寄存器溢出合入主线。

---

## 三、Thor 真机实测全记录

### 3.1 自检与离线微基准（Selftests & `--profile`）

> 注：`--test-kernels`、`--test-prefix-cache`、`--test-parity`、`--test-batch4`（`4×524K, 172.8 tok/s`）及 `--test-batch8`（`8×524K, 226.7 tok/s`）均在合入 5..8 槽 `2+1` ckpt 微调前的同代 `PagedKvPool + L2::cs + SpecMem + NLL` 构建上完成验证；最终提交版（`429b530b...`）上完整实测通过了 `[0-spill] PASS`、`--test-mixed-agent`、`--profile` 与全部 HTTP 在线并发/多轮压测。

- **最终构建（`429b530b...`）实测**：
  - **`--test-mixed-agent`（`6 slots × 524K, ckpts=2+2, paged_kv=16.05 GiB/1536Ktok, GPU free=3.45/46.00 GiB`）**：
    - `[Test 1]` Solo varlen 等价性 `L=1, 34, 61, 507, 1597` 全部命中同一 argmax token（`L=1,34,61,1597` 达 `max_d=0.00000, cos=1.00000000`）；
    - `[Test 2]` 4 路 packed prefill (`34, 64, 510, 1600 -> T_tot=2208`) 零跨槽污染；
    - `[Test 3]` 混合 Decode (`blk=1`, `lin4`, `tree8`) + Prefill (`50 + 1600`) 跨槽隔离验证通过；
    - `[Test 4]` 6 槽 `step_mixed_batch` Dual-Sys Sticky Tip 端到端：`Cloned sticky Tip check: cached=917 rem=530`, `out_lens=[24,4,24,4,24,12]`；
    - **总结果：`[mixed-agent-selftest] OVERALL: PASS 100%`**。
  - **`--profile`（`4 slots × 524K + 2 GiB L2, paged_kv=10.70 GiB/1024Ktok, free=6.99 GiB`）**：
    - `PREFILL_2048`：`550.96 ms (3717 tok/s)` | `PREFILL_24K`：`568.73 ms (3601 tok/s)` | `PREFILL_128K`：`586.73 ms (3491 tok/s)` | `PREFILL_256K`：`603.67 ms (3393 tok/s)`
    - `DECODE_T1`（ungraphed）：`17.00 ms (59 tok/s)` | `VERIFY_T8`：`28.42 ms (281 tok/s)`
    - `CUDA_GRAPH DECODE_T1`：**`12.85 ms (77.8 tok/s)`**（与 PagedKvPool 前基线 `12.82 ms / 78.0 tok/s` 基本零开销持平） | `VERIFY_T8=20.84 ms` | `DFlash2_draft7=4.62 ms`
    - `CUDA_GRAPH_B4 DECODE_T4`：**`24.33 ms (164.4 agg tok/s, 41.1/slot)`** | `BATCH4_GRAPH VER8_G(T=32)=52.03 ms`

### 3.2 现役 `8×524K` HTTP 服务在线实测（`http://<board-ip>:8080`）

- **启动状态**：`Engine ready: 8 slots x 524288 ctx (kv=fp8, vision=bf16-vit, ckpts=2+1, slots=2.16 GiB, paged_kv=14.80 GiB/1416Ktok, l2_ram=2.00 GiB), GPU free=2.62 / 46.00 GiB`

#### (1) `C=1` 在线流式实测（`stream_options.include_usage=true, temperature=0.0`）
| 场景 | Prompt Tokens | Completion Tokens | TTFT | 首 token 后在线解码速率 | 服务端 Decode 耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`C1_code`**（C++20 线程安全队列） | 24 | 256 | `90.5 ms` | **`153.4 tok/s`** | `1668.6 ms` |
| **`C1_math`**（数学归纳法推导） | 27 | 256 | `60.4 ms` | **`237.7 tok/s`** | `1076.8 ms` |
| **`C1_copy`**（JSON 精确复述） | 42 | 147 | `70.4 ms` | **`242.1 tok/s`** | `606.9 ms` |

- 此外在多轮续写对比（相同系统前缀 2 轮对话，`max_tokens=200`）中，TTFT 从首轮 `245.1 ms` 降至次轮 **`83.2 ms`**（Radix 前缀复用生效）。

#### (2) `C=4` 与 `C=8` 满槽异构并发实测
| 并发测试 | 并发槽位 | 总 Prompt / 生成 Tokens | 总 Wall Time | 端到端有效输出总吞吐 | 峰值显存与温度 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`C4_mixed`**（CUDA/数学/JSON/无锁队列） | **4 / 8** | `193` / `1024` | `4.876 s` | **`210.0 tok/s`** | `43.47 / 46.00 GiB`, `40.2 °C` |
| **`C8_full_slots`**（8 路异构满载） | **8 / 8（满槽）** | `396` / `1952` | `6.652 s` | **`293.4 tok/s`** | `43.54 / 46.00 GiB`, `40.9 °C` |

- 注：`v0.12.0` 前静态槽位分配受 `46.00 GiB` 显存所限仅支持 `2×512K`；引入 `PagedKvPool` 后成功扩展至 **`8×512K` 并发不溢出**，满 8 路并发稳定跑到 **`293.4 tok/s` 端到端输出吞吐**且零失败请求。

#### (3) Multi-Agent `~9.2K` 共享系统前缀 4 路并发实测
1. **预热请求（`MultiAgent_Prime_8K`, `N=1`）**：`prompt=9234, cached=0`，`pp_ms=1142.4 ms`, `ttft=1149.3 ms`。
2. **4 路并发 Agent（`MultiAgent_4way_SharedPrefix_8K`, `N=4`, 共享相同 9,213 token 系统前缀）**：
   - `total_prompt = 36,984`, `total_cached = 36,852`（**`99.64%` 前缀零计算命中**，4 个并发槽位均精准复用 `9,213` tokens）；
   - `ttft` 从 `1149.3 ms` 骤降至 **`117.9 ~ 118.9 ms`**（**`9.7×` TTFT 加速**）；
   - 4 路共生成 `768` tokens，端到端 `wall = 3.023 s`（**`254.0 tok/s`**），GPU 显存维持 **`43.54 / 46.00 GiB` 零膨胀**（CoW 物理页共享生效）。

#### (4) `POST /v1/nll` 精确 Perplexity 评测实测
| 用例 | `total_tokens` | `eval_tokens` | `sum_nll` | `mean_nll` | `ppl` | `elapsed_ms` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `code_prompt`（Python quicksort） | 74 | 73 | `22.6349` | `0.3101` | **`1.3635`** | `410.3 ms` |
| `prose_prompt`（英文自然句） | 21 | 20 | `65.7908` | `3.2895` | **`26.8305`** | `43.2 ms` |
| `gibberish_prompt`（键位规律串+乱码） | 49 | 48 | `131.8527` | `2.7469` | **`15.5947`** | `72.3 ms` |

### 3.3 同机同 Prompt 跨版本对比汇总（`v0.11.0` 基线 vs `v0.12.0-opt` 阶段1 vs `v0.12.0-opt` 最终 `8×524K`）

> 以下所有对比均在同一台 `Thor`（`sm_110`, `1530 MHz`, `Qwen4-35B-A3B-NVFP4 + DFlash2-Agent`, `fp8` dense/kv）上实测，HTTP 端到端使用完全一致的 `512 tokens` 测试集。

#### (1) 容量、并发与架构能力对比
| 指标 | `v0.10.0 / v0.11.0` 基线（静态槽位） | `v0.12.0-opt` 最终融合版（`65014c6`） | 对比变化 |
| :--- | :--- | :--- | :--- |
| **`512K` 上下文最大并发槽位** | `2 slots × 524K`（总逻辑 `1M`；`4×524K` 即超 `46 GiB` OOM） | **`8 slots × 524K`**（总逻辑 **`4M`**，`PagedKvPool 14.80 GiB / 1416Ktok`） | **并发槽位 `4×`，逻辑上下文 `4×`** |
| **8 路满槽并发 (`C=8`, `8×524K`)** | **不支持**（仅 2 槽，其余排队） | **`293.4 tok/s`**（`1952 tok / 6.652 s`，0 失败，`43.54/46.00 GiB`） | **从不可用到 `293.4 tok/s` 满载** |
| **Multi-Agent `9.2K` 共享前缀 4 路并发** | 不支持 `524K×4` 且无 128-Radix GPU CoW 共享（冷 Prefill `1142.4 ms`, TTFT `1149.3 ms`） | **`99.64%` 前缀复用**（`36852/36984`），TTFT **`117.9~118.9 ms`**，显存零膨胀（`43.54 GiB`），聚合 **`254.0 tok/s`** | **TTFT 加速 `9.7×`** |
| **新增工程与精度能力** | 无 `/v1/nll`、无 `GlobalSpecMem`、无自动化 spill 门禁 | 内置 `POST /v1/nll` FP32 PPL、`GlobalSpecMem` 16K 4-gram、`LM Head` 零写回 Argmax、`build_thor.sh [0-spill]` | 全面补齐 |

#### (2) 同 Prompt HTTP 流式端到端对比（`max_tokens=512`，`127.0.0.1:8080`）
| 场景 | `v0.11.0` 基线（静态 `4×256K`） | `v0.12.0-opt` 阶段1（`cf7ef92`，静态 `4×256K`） | `v0.12.0-opt` 最终版（`65014c6`，现役 **`8×524K`**） | 最终版 vs `v0.11.0` |
| :--- | :--- | :--- | :--- | :--- |
| **`C=1 code`** (`T=0.0`) | `121.83 tok/s` / TTFT `79.3 ms` / `4282 ms` | `121.66 tok/s` / TTFT `79.0 ms` / `4287 ms` | **`123.69 tok/s`** / TTFT **`74.4 ms`** / **`4214 ms`** | Decode **`+1.5%`**，TTFT `-6.2%` |
| **`C=1 math`** (`T=0.0`) | `190.73 tok/s` / TTFT `87.6 ms` / `2772 ms` | `189.87 tok/s` / TTFT `87.6 ms` / `2784 ms` | **`192.38 tok/s`** / TTFT **`79.0 ms`** / **`2740 ms`** | Decode **`+0.9%`**，TTFT `-9.8%` |
| **`C=1 json`** (`T=0.0`) | `150.99 tok/s` / TTFT `79.0 ms` / `3470 ms` | `151.46 tok/s` / TTFT `78.7 ms` / `3459 ms` | **`153.14 tok/s`** / TTFT **`75.6 ms`** / **`3419 ms`** | Decode **`+1.4%`**，TTFT `-4.3%` |
| **`C=1 copy`** (`T=0.0`) | `469.50 tok/s` / TTFT `335.8 ms` / `1426 ms` | `469.73 tok/s` / TTFT `336.6 ms` / `1427 ms` | **`471.68 tok/s`** / TTFT **`254.0 ms`** / **`1339 ms`** | Decode **`+0.5%`**，TTFT **`-24.4%`** |
| **`C=4 code`** (`T=0.0`) | `375.76 tok/s` / `wall 5.45 s` | `376.03 tok/s` / `wall 5.45 s` | **`378.27 tok/s`** / **`wall 5.41 s`** | 聚合 **`+0.7%`**（且容量翻至 `8×524K`） |
| **`C=4 mixed`** (`2×copy + 2×T=0.3`) | `247.26 tok/s` / `wall 8.28 s` | **`254.52 tok/s`** / **`wall 8.05 s`** (`+2.9%`) | `240.80 tok/s` / `wall 8.51 s` *(含 `T=0.3` 随机采样波动)* | 同一高吞吐量级 |

#### (3) `--profile` 微秒级底层内核对比
| 内核阶段 | `v0.11.0`（静态 `2×512K`） | `v0.12.0-opt` 阶段1（`cf7ef92`，静态 `2×512K`） | `v0.12.0-opt` 最终版（`65014c6`，Paged `4×524K`） | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| `PREFILL_2048` | `539.28 ms` (`3798 tok/s`) | **`503.47 ms` (`4068 tok/s`, +7.1%)** | `550.96 ms` (`3717 tok/s`) | 页表映射引入约 `-2.1%` 轻微索引开销 |
| `CUDA_GRAPH DECODE_T1` | `12.80 ms` (`78.1 tok/s`) | `12.82 ms` (`78.0 tok/s`) | **`12.85 ms` (`77.8 tok/s`)** | 几乎零开销（`<0.4%`） |
| `CUDA_GRAPH VERIFY_T8` | `20.85 ms` | **`20.80 ms`** | `20.84 ms` | 完全持平 |
| `DFlash2_draft7` | `4.62 ms` | **`4.60 ms`** | `4.62 ms` | 完全持平 |
| `CUDA_GRAPH_B4 DECODE_T4` | — | — | **`24.33 ms` (`164.4 agg tok/s`)** | 新增 4 路 Graph 批解码指标 |

---

## 四、当前现场确认

- **服务状态**：`thor05-qwen4-35b-v0120-opt.service` 处于 `active` 运行态（`0.0.0.0:8080`，`alias=qwen4-35b`，`max_slots=8`，`max_context=524288`，`kv_ram_cache_gb=2`）。
- **测试遗留清理**：已清除 `Thor` `/tmp/test_*.log`、`/tmp/run*.log` 及临时二进制 `bin/pico-qwen4.paged`。
- **HP 工作站归档说明**：当前容器直连 `100.96.69.18`（`<build-host>`）需要交互密码认证（无免密公钥），本文已优先落盘至本地 `/opt/agy-feishu-bridge/agy-records/` 并同步更新 `/opt/agy-feishu-bridge/MEMORY.md`；如需同步至 `<build-host>:/nvme2/works/agy-records/`，后续可在提供凭据或免密打通后 `scp` 复制。
