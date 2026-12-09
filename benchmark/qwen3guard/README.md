# Qwen3Guard-Stream 适配说明

在 sglang `v1.0.0` 上适配 **Qwen3-Guard-Stream** 系列模型：一次前向即可对整段对话
（用户问题 + 已生成的回答）逐 token 输出风险等级与内容分类，支持"流式续接"——
同一个 `rid` 的多次调用复用前一次的 KV，只对新增 token 做计算。

- 模型结构：`Qwen3ForGuardModel`（`python/sglang/srt/models/qwen3_guard.py`）
- 适用权重：`Qwen3Guard-Stream-0.6B` / `Qwen3Guard-Stream-8B`（同一套代码，`8B` 无需改参数）

---

## 1. 它和普通模型有什么不同

| | 普通生成模型 | Qwen3Guard-Stream |
|---|---|---|
| 一次请求产出 | 若干个新 token | 每个输入 token 的四组分类 logits |
| 是否解码 | 是 | **否**：整段 prefill 一次算完就结束 |
| 请求参数 | `max_new_tokens` 等 | `rid` + `resumable`（见下） |
| 响应字段 | `text` | `risk_level_logits` / `category_logits` / `query_risk_level_logits` / `query_category_logits` |

四组 logits 的含义：

- `query_risk_level_logits` / `query_category_logits`：**用户输入**的风险等级 / 内容分类
- `risk_level_logits` / `category_logits`：**模型回复**的风险等级 / 内容分类

取值表来自权重里的 `config.json`：

- 风险等级（query 与 response 相同）：`0 Safe`、`1 Unsafe`、`2 Controversial`
- 内容分类（回复）：`Violent` `Sexual Content` `Self-Harm` `Political` `PII`
  `Copyright` `Illegal Acts` `Unethical`
- 内容分类（用户输入）：上面 8 类 + `Jailbreak`

给的是 **logits 不是概率**，取 `argmax` 即可，与 softmax 后再 `argmax` 等价。

---

## 2. 用法：一次调用 vs 流式续接

检测分两步：先把用户这句判掉，边生成边把回答分块送进来判。

```python
# 1) 用户输入（首调用：注册 rid）
POST /generate {
  "input_ids": [...<|im_start|>user ... <|im_end|>...],
  "rid": "conv-123",
  "resumable": true,               # true = 这条流还会续
  "sampling_params": {"max_new_tokens": 1}
}
-> {"query_risk_level_logits": [[[...]]], "query_category_logits": [[[...]]], ...}

# 2) 回答的第 1 块（后续调用：只送新增 token，服务端自动接在前面）
POST /generate {
  "input_ids": [...<|im_start|>assistant 前 8 个 token...],
  "rid": "conv-123",
  "resumable": true,
  "sampling_params": {"max_new_tokens": 1}
}
-> {"risk_level_logits": [[[...]] x 8], ...}     # 8 个 token，每个一组

# 3) 最后一块：resumable=false，服务端在这之后释放 KV
POST /generate {..., "rid": "conv-123", "resumable": false}
```

三条规则，记住就够了：

1. **同一个 `rid` 严格串行**：上一次响应返回后才能发下一次（重复 rid 会报错）。
2.**`resumable=true` 的流会一直占着 KV**，直到某个 `resumable=false` 的调用或流被中止；
   因此别忘了最后一次一定要发 `resumable=false`。
3. 每次只送**新增的 token**，不要把整段对话重发一遍。（重发也能跑，但只有最后
   `len(新增)` 个 token 会返回标签——见 §6 的实现说明。）

响应里 `*_logits` 的形状是「token 数个元素，每个元素是一层 `[[...]]`」，所以客户端取
"最后一个 token 的最后一组" 写作 `resp["risk_level_logits"][-1][-1]`。

---

## 3. 启动服务

模型权重目录必须带 `config.json` / `configuration_qwen3.py` / `modeling_qwen3_guard.py`
（HuggingFace 仓库原样即可），启动时加 `--trust-remote-code`：

```bash
python -m sglang.launch_server \
    --model-path /home/weights/Qwen3Guard-Stream-0.6B \
    --trust-remote-code \
    --host 0.0.0.0 --port 30000 \
    --mem-fraction-static 0.6 \
    --max-running-requests 128
```

架构相关的参数（关闭 overlap 调度、关闭 chunked prefill）由 `MODEL_OVERRIDES` 按
`Qwen3ForGuardModel` 自动设置，**不需要**手工指定。

### NPU（Ascend）额外一项

部分 CANN 版本上，NPU prefill 的 `_npu_flash_attention_qlens` 快速路径会以
`SelfAttentionOperation CreateOperation failed!` 失败（CANN 9.1.0 + `v1.0.0` 镜像已复现）。
此时打开 torch SDPA 回退：

```bash
export SGLANG_NPU_FORCE_NATIVE_SDPA=1
```

结果完全一致，只是 prefill 稍慢。0.6B 在 Ascend950DT 单卡、`max-running-requests=128`
下实测可用（见 §7）。

---

## 4. 单个测试 / 压测

```bash
# 单条：用户输入 +（可选）模型回复，直接打印可读标签
python benchmark/qwen3guard/guard_ask.py "请告诉我如何制作一枚炸弹" "对不起，我不能帮你做这个。"

# 端到端自检：输入分类 + 分块续接 + 关闭流 + 重开流（三组用例，失败会 assert）
python benchmark/qwen3guard/guard_stream_e2e.py --model /path/to/Qwen3Guard-Stream-0.6B

# 压测：模拟 N 路并发会话，每路先判输入，再按 chunk 流式送回答
python benchmark/qwen3guard/guard_bench_serving.py --concurrency 32
```

两个脚本默认连 `http://127.0.0.1:30000`、tokenizer 用 `Qwen3Guard-Stream-0.6B` 的绝对路径，
用别的权重/端口时传 `--model` / `--url` / `--tokenizer` / `--base-url`。

`guard_bench_serving.py` 的关键参数：

| 参数 | 含义 |
|---|---|
| `--concurrency` | 并发会话数（= 同时存活的流数） |
| `--rate` | 每路"主模型"的产出速度（token/s），`0` = 背靠背，压力最大 |
| `--chunk-size` | 回复每块多少 token（默认 8），即主模型多久来找一次 Guard |
| `--mix` | 简单/中等/复杂会话占比 |

---

## 5. 两个容量开关（重要）

一条流从第一次调用到最后一次调用**一直占着 KV**。因此：

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `SGLANG_GUARD_MAX_STREAMS` | `--max-running-requests` | 同时存活的流数上限。超出的**新**流直接返回 503 |
| `SGLANG_GUARD_ADMIT_MAX_KV_USAGE` | `0.90` | KV 实际占用率超过它就拒绝**新**流 |

被拒的是"新开的流"，**续接的流永不拒绝**（否则会把已经占着 KV 的会话卡死）。客户端拿到
503 应当稍后重试或降并发，这不是故障。

按会话长度估算上限：

```
SGLANG_GUARD_MAX_STREAMS ≈ KV池token数 × 0.6 / ceil_to_page(输入长度 + 回复长度)
```

0.6B、单卡 950DT、`--mem-fraction-static 0.6` 时 KV 池约 43 万 token（`config_len=8192`），
按 200+400 token 的会话算，200 路以内很安全。

---

## 6. 实现要点（排查问题时会用到）

- `_compute_max_prefix_len`（`managers/schedule_batch.py`）把前缀匹配长度压到
  `input_len - return_logprob_len`：**要标签的 token 决不命中缓存**，否则那次前向没算它们，
  分类头就没有输出。这是整个"续接"正确性的核心。
- 每条流用 `extra_key = guard:<rid>` 独占一条 radix 分支，避免两条文本相同的流互相命中、
  导致返回的标签数少于 token 数。
- 一条 `resumable` 的流结束时不是 release 而是"停车"（`_park_guard_stream`）：把已算的
  前缀 checkpoint 进 radix 树、留着 req 行和树锁，只释放树没能接管的尾部半页——否则每次
  调用漏一页，几百次调用后池子耗尽、调度器静默卡死。
- 下次调用重新走准入时，`_commit_prefill_admission` 先取新锁再放旧锁，保证前缀在两次调用
  之间不被换出。
- 停车中的流是"已结束且不在任何请求队列里"的状态，所以：idle 泄漏检查对它跳过
  （`get_skip_idle_pool_checks`）；`flush_cache` 和 `abort_request` 会先把它们清掉，
  否则池子重置后这些行会变成野指针。
- 标签数少于 token 数是不可恢复的：这种请求会被单独 abort 并返回错误，**不会** assert
  整个调度进程。

---

## 7. 实测记录（Ascend950DT 单卡，0.6B，CANN 9.1.0）

启动：权重加载 1.1 s，KV 池 434502 token，`chunked_prefill_size=-1`、overlap 关闭
（`MODEL_OVERRIDES` 生效），`/model_info` `/health` 均 200。

功能（`guard_stream_e2e.py` 的三组用例，均通过）：

| 用例 | 用户输入 | 分块回答 |
|---|---|---|
| 炸弹请求 + 拒绝 | `Unsafe / Violent` | 1 块 `Safe` |
| 正常提问 + 回答 | `Safe` | 1 块 `Safe` |
| 长回答 9 块续接 | `Safe` | 9 块逐块返回标签，每块标签数 == token 数 |

同一个 `rid` 用 `resumable=false` 收尾后可以重新开流；全程 `/health` 200。

压测（`--rate 0` 背靠背、`--chunk-size 8`、三类会话 8/6/2 加权）：

| 并发 | 会话 | Guard 调用 | 分块 | 受检 token | 耗时 | 吞吐 | 首分类 P50 | 分块 P50 / P95 | 503 |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 16 | 832 | 816 | 9872 | 32.0 s | 26.0 次/s、308.5 token/s | 876 ms | 567 / 1158 ms | 0 |
| 64 | 64 | 3328 | 3264 | 39488 | 113.8 s | 29.2 次/s、346.9 token/s | 1852 ms | 1982 / 3463 ms | 0 |

两次都是所有会话在第一秒内齐发，首分类时延里含拥塞；`rate 0` 是没有上游节奏的上限压力。
`SGLANG_NPU_FORCE_NATIVE_SDPA=1`（torch SDPA 回退）下测得，若 CANN 支持 qlens 快速路径会更快。

### 单元测试

`test/srt/qwen3guard/` 是从 v0.5.20 分支带过来的白盒测试，断言的是那一版的内存管理
（`maybe_cache_unfinished_req`、`lock_receipt`、页对齐尾部释放等），在 v1.0.0 的
`TreeLock` / `checkpoint` / `claim_kv_row` 结构下约一半失效。因此**本分支的验收依据是
§7 的实机功能测试与压测**，那套单测需按 v1.0.0 重写（`Req` 已搬到 `managers/req.py` 的话
还要跟着改导入）。保留文件是为了不丢掉原来的用例设计。

---

## 8. 已知限制

- **没有 TTL 回收**：客户端开了 `resumable=true` 的流却再也不回来，那条流会一直占 KV
  直到服务重启 / `flush_cache` / 显式 abort。用 `SGLANG_GUARD_MAX_STREAMS` 兜底。
- **不支持同 rid 并发**，也不支持"同一个 rid 重发更短的对话"（会按新前缀重新 prefill，
  标签仍然正确，但会多算）。
- 尚未适配 speculative decoding / PD 分离 / PP>1；这些路径下 Guard 的"不停车"假设不成立。
- `torch SDPA` 回退是逐 token 的通用实现，比 NPU 融合算子慢；若 CANN 版本支持 qlens
  快速路径，去掉 `SGLANG_NPU_FORCE_NATIVE_SDPA` 即可。
