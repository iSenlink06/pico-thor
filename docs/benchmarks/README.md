# 测试数据与对比报告（v0.12.0-opt）

本目录收录 `pico-thor v0.12.0-opt` 发布的核心测试数据与对比报告，供网友快速了解性能表现与架构优势。

## 报告清单

| 文件名 | 内容概要 | 关键数据 |
|---|---|---|
| `2026-12-24_Thor_pico-qwen4_PagedKvPool_Radix_SpecMem_融合优化总报告.md` | Thor05 真机全量验证：PagedKvPool + Radix + SpecMem 融合优化，8×524K 满槽并发实测 | **C=8 满槽 293.4 tok/s**（零失败），C=4 异构 210.0 tok/s，Multi-Agent 9.2K 共享前缀 4 路并发 254.0 tok/s（TTFT 9.7× 加速） |
| `2026-12-24_Thor_v0120-opt_无损部署与实测对比报告.md` | pico-muse v0.12.0-opt vs v0.11.0 微秒级核级剖析 + HTTP 端到端对比 | M=1 核心耗时 -1.8%，M=4096 -0.6%；HTTP 端到端 ±0.5% 内持平（Muse 自身已 4-bit NVFP4 LM Head） |
| `2026-12-24_Thor_8x524K_上线验收记录.md` | Thor01 升级上线验收：8×524K 满槽并发 + /v1/nll 端点实测 | **C=8 满槽 275.2 tok/s**（8/8 全成功），/v1/nll ppl=1.1920（91 tokens Python quicksort） |
| `2026-12-24_Thor_Muse_vs_Thor_Qwen4_综合基准对比报告.md` | Muse-1.5-30B vs Qwen4-35B-Abliterated 6 大基准综合评分 + 工作分配基准 | Muse 准确率 +3.44pp（89.31% vs 85.87%），Token 凝练度少吐 42.6%；Qwen4 并发/Prefill 快 3.36× |
| `2026-12-24_A100_170HX_pico-muse_单卡双路真并发评估与改造方案.md` | A100 80GB 单卡双路真并发可行性评估 + 显存核算 + 源码级改造设计 | 单卡 2×512K 方案 ~56.2 GiB（剩余 23.1 GiB），2×1M 方案 ~69.35 GiB（剩余 9.9 GiB）；预计双路总吞吐 52→85-100 tok/s |

## 核心发现摘要

### 1. pico-qwen4：8×524K 满槽并发突破

- **v0.11.0 限制**：静态槽位分配受 46 GiB 显存所限仅支持 2×512K
- **v0.12.0-opt 突破**：引入 PagedKvPool（64-token 物理页池 + GPU CoW）+ 128-Token Radix 前缀树 + Morris 8-bit LFU，扩展至 **8×524K 并发不溢出**
- **实测数据**：
  - C=8 满槽异构并发：**293.4 tok/s** 端到端输出吞吐（零失败请求）
  - C=4 异构并发：210.0 tok/s
  - Multi-Agent 9.2K 共享前缀 4 路并发：254.0 tok/s，TTFT 从 1149.3 ms 骤降至 117.9-118.9 ms（**9.7× 加速**）

### 2. pico-muse：A100 单卡双路真并发设计

- **现状**：v0.11.0 仅维护全局锁 `std::timed_mutex eng_mu`，GPU 一次只能跑 1 个请求
- **v0.12.0-opt 改造**：多 Slot KV & DFlash 状态池 + 多 Slot Batched Decode + 无锁调度循环 + Ampere L2::evict_first
- **显存核算**（A100 80GB）：
  - 单卡 2×512K 方案：~56.2 GiB（剩余 23.1 GiB），高性价比首选
  - 单卡 2×1M 方案：~69.35 GiB（剩余 9.9 GiB），极限每路独立 1M 全无损上下文
- **预期性能**：单路 ~52 tok/s → 双路总吞吐 ~85-100 tok/s（权重读取延迟分摊近半）

### 3. Muse vs Qwen4：工作分配基准

- **Muse 优势场景**：单人独占 Coding / 复杂修 Bug、严格格式/Schema 输出（IFEval 领先 14pp）、多模态图文理解、>512K 到 1M 超长单会话
- **Qwen4 优势场景**：多 Subagent 并发、大文档高频冷 Prefill（32K 快 3.3×）、中文知识问答（C-Eval 94%）、低延迟日常工具调用

## 溯源

- **上游源码**：[tu95/pico-thor](https://github.com/tu95/pico-thor)（MIT License）
- **测试节点**：Thor（DRIVE Thor 64GB, sm_110a）、A100 80GB（sm_80）
- **模型权重**：Qwen4-35B-A3B-NVFP4、Muse-Glimmer-1.5-30B-NVFP4（需自行下载）
- **二进制 SHA256**：见 Release [v0.12.0-opt](https://github.com/iSenlink06/pico-thor/releases/tag/v0.12.0-opt) 资产表

---

**说明**：报告内 systemd unit 文件名（如 `thor01-qwen4-35b-v0100-cu1351.service`）保留板号，属物理实体命名（按仓内既定惯例）；正文内容已脱敏为中性标识（Thor、`<board-ip>`、`<board-data>` 等）。