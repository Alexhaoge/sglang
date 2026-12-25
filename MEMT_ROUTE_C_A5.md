# MemT-1.0 route C on Ascend 950 (A5) with SGLang 1.0

This note records an **experimental, out-of-tree integration** that runs
MemT-1.0-Flash's session-memory module on top of SGLang's native DeepSeek-V4
model on Ascend 950 (A5).  It is a verification/usage note only: **no SGLang
source file is modified by the integration and this branch adds no code**.
The integration lives in the MemT-1.0 plugin repository, branch
[`a5/route-c-memt`](https://github.com/Alexhaoge/MemT-1.0/tree/a5/route-c-memt)
(tip `35a556b9040129b968cd9cd1303366c52bad4a58`).

## What route C does

Route C keeps SGLang's native `DeepseekV4ForCausalLM` (and its native Ascend
kernels, weight loader and quantization) and adds only the BF16 MemT memory:

* The plugin exposes a thin subclass
  `memt_sglang.route_c.models.deepseek_v4.DeepseekV4ForCausalLM` through
  SGLang's external model package mechanism
  (`SGLANG_EXTERNAL_MODEL_PACKAGE=memt_sglang.route_c.models`).  The subclass
  replaces the registry entry for `architectures=["DeepseekV4ForCausalLM"]`.
* After `super().load_weights(...)` succeeds, the subclass calls
  `install_native_memory`: it attaches one BF16 `DeepSeekMemoryBlock` per
  memory layer (20 layers: 4, 6, ..., 42; 300 tensors; 6.72 GiB), installs the
  plugin's attention pre-hook and `wo_b` pre-hook, creates the FP32
  `StatePool`/`MemoryRuntime`, and brackets `model.forward` with
  `MemoryRuntime.begin/finish`.
* The memory read is projected with a BF16 `wo_a` matrix and added in front of
  `wo_b`.  When the native checkpoint keeps `wo_a` quantized (the official A5
  FP8 checkpoint is repacked into MXFP8 via `use_npu_arch35_mxfp8_wo_a`), the
  subclass intercepts the checkpoint's FP8 `wo_a.weight` + `wo_a.scale`
  (`weight_scale_inv`) pair while the stream passes through the native loader
  and keeps one BF16 **shadow** of the dequantized matrix per memory layer
  (`attn.memt_wo_a_bf16`).  The native attention keeps using its quantized
  `wo_a`; only the memory read projection uses the shadow.

Two low-precision modes and one offline path are implemented in the plugin:

| Mode | Backbone | How |
| --- | --- | --- |
| **C-a** (verified) | official native DeepSeek-V4-Flash-0731, FP8 block-128 dense + packed FP4 experts, `--quantization fp8` | native checkpoint loading + BF16 `wo_a` shadow; memory shards loaded from a directory with only `memt-*.safetensors` |
| **C-b** (verified, mechanism only) | MemT-1.0-Flash BF16 checkpoint read in place | `MEMT_ROUTE_C_FEED=online` maps the MemT HF weight stream to the public native DeepSeek-V4 namespace on the fly and splits out the 300 memory tensors; `--quantization mxfp8` quantizes at load time (`wo_a` stays BF16, no shadow needed) |
| converted `backbone/` (not run on NPU) | `route_c_convert.py` output: 34223 native-named tensors + config shim | native loader; memory bundle loaded by the adapter |

## Verified environment (C-a and C-b)

Recorded 2026-12-26 (GMT+8) on one node with **8x Ascend 950DT (96 GiB HBM per
card)**:

| Item | Value |
| --- | --- |
| Image | `swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.3.0.P250-950-20261224` (image id `sha256:9991f8099c5b...`) |
| SGLang | `1.0.2.dev826+g85f2e2f55`, git `85f2e2f5552ac1785e808153ae9009f10fe47f7c` (2026-12-24) |
| CANN / torch | CANN 9.3.0.P250, `torch 2.13.0+cpu`, `torch_npu 2.13.0.post1`, Python 3.12.16 |
| Backbone (C-a) | `/home/weights/DeepSeek-V4-Flash-0731` (156 GB, 48 shards; 43 layers, 256 routed experts, `expert_dtype=fp4`, `quantization_config`: fp8 e4m3, ue8m0, block 128x128) |
| Backbone (C-b) | MemT-1.0-Flash BF16 checkpoint read in place through a generated shim (43 model shards + 2 memt shards + index/tokenizer symlinks, 536.41 GiB; no converted checkpoint written to disk), mapped to native names while loading and quantized to MXFP8 at load time (`--quantization mxfp8`) |
| Memory | MemT-1.0-Flash `memt-00001/00002-of-00002.safetensors` (2 shards, 300 BF16 tensors, 6.72 GiB, layers 4..42) |
| Parallelism | `--tp-size 8 --attn-dp-size 8 --enable-dp-lm-head`, `--moe-a2a-backend ascend_ops` (EP 8), attention TP = 1 (required by the memory hook) |
| Execution | eager: `--disable-decode-cuda-graph --disable-prefill-cuda-graph`, `MEMT_MEMORY_OPS=torch` (pure PyTorch memory ops) |

## C-a launch

The full instructions live in the plugin repository:
[`inference/README_ROUTE_C.md`](https://github.com/Alexhaoge/MemT-1.0/blob/a5/route-c-memt/inference/README_ROUTE_C.md)
and [`inference/docs/ascend_a5.md`](https://github.com/Alexhaoge/MemT-1.0/blob/a5/route-c-memt/inference/docs/ascend_a5.md).
The scripts/helpers referenced below are in that branch.

1. **Model shim**: copy the native `config.json`, add the top-level `"memt"`
   block from `MemT-1.0-Flash/config.json` (keep the native
   `architectures`/`model_type`/`quantization_config`), link the remaining
   native checkpoint entries into the shim directory.  The plugin's
   `inference/tools/route_c_native_shim.py` (standard library only) does this:

   ```bash
   python inference/tools/route_c_native_shim.py \
     --native-model /models/DeepSeek-V4-Flash-0731 \
     --memt-config /models/MemT-1.0-Flash/config.json \
     --output-dir /models/route-c/model-ca
   ```

2. **Memory directory**: a directory containing **only** the two
   `memt-*.safetensors` files (symlinks are fine), e.g.
   `/models/route-c/memory`.

3. **Environment** (in addition to the in-image A5 DeepSeek-V4 DP8 recipe
   carried by the plugin's `inference/start_memt_route_c_npu.sh`):

   ```bash
   export PYTHONPATH=/path/to/memt-a5-route-c-memt/inference:${PYTHONPATH:-}
   export SGLANG_EXTERNAL_MODEL_PACKAGE=memt_sglang.route_c.models
   export MEMT_ROUTE_C_FEED=native                      # C-a; C-b uses online
   export MEMT_ROUTE_C_CONFIG=/models/MemT-1.0-Flash/config.json
   export MEMT_ROUTE_C_MEMORY_DIR=/models/route-c/memory
   export MEMT_ROUTE_C_AUTO_SESSION=1                  # verification only
   export MEMT_ROUTE_C_EVIDENCE=1                      # verification only
   export MEMT_ROUTE_C_EVIDENCE_DIR=/models/route-c/evidence
   export MEMT_ROUTE_C_MAX_SESSIONS=1
   export MEMT_ROUTE_C_MAX_COMMITS=1
   export MEMT_MEMORY_OPS=torch
   export MEMT_EXPERIMENT_PREFILL_GRAPH=0
   export MEMT_EXPERIMENT_DECODE_GRAPH=0
   export MEMT_EXPERIMENT_MEMORY_DECODE_GRAPH=0
   export SGLANG_OPT_FP8_WO_A_GEMM=False
   export SGLANG_OPT_FUSE_WQA_WKV=0
   ```

   The plugin's `inference/start_memt_route_c_npu.sh` sets the complete
   validated A5 environment and these variables from
   `MEMT_ROUTE_C_MODEL`, `MEMT_ROUTE_C_MEMORY_DIR`, `MEMT_ROUTE_C_CONFIG`,
   `MEMT_ROUTE_C_CODE` (see its header for every override).

4. **Launch** (inside the SGLang container; the generic script uses the same
   command; the validated run used these values):

   ```bash
   python -m sglang.launch_server \
     --model-path /models/route-c/model-ca \
     --host 0.0.0.0 --port 30020 \
     --trust-remote-code --page-size 128 \
     --tp-size 8 --attention-backend dsv4 --device npu \
     --watchdog-timeout 9000 \
     --mem-fraction-static 0.60 --max-running-requests 8 \
     --chunked-prefill-size 8192 --max-prefill-tokens 8192 \
     --kv-cache-dtype auto --enable-dp-lm-head --disable-radix-cache \
     --attn-dp-size 8 --reasoning-parser deepseek-v4 \
     --moe-a2a-backend ascend_ops \
     --moe-ascend-ops-config '{"prefill":"allgather","decode":"low_latency"}' \
     --quantization fp8 \
     --disable-decode-cuda-graph --disable-prefill-cuda-graph
   ```

   No SGLang file or command-line flag is patched; the only SGLang-facing
   switches are `SGLANG_EXTERNAL_MODEL_PACKAGE` and the standard NPU recipe.

## C-b launch (verified)

C-b reads the MemT-1.0-Flash BF16 checkpoint in place; no converted or
quantized checkpoint is written to disk.  The full instructions are in the
plugin's `inference/README_ROUTE_C.md`; the essentials:

1. Build the online shim: `route_c_convert.build_shim_config(MemT config)` as
   `config.json` (`model_type=deepseek_v4`, `architectures=["DeepseekV4ForCausalLM"]`,
   top-level `memt`, no `quantization_config`, `expert_dtype=bf16`) plus
   symlinks to the 43 model shards, 2 memt shards, index and tokenizer files.
2. Launch with `MEMT_ROUTE_C_FEED=online` and `--quantization mxfp8` (plus
   `SGLANG_DSV4_FP4_EXPERTS=0`, `SGLANG_DSV4_FP4_DEQUANT=0`,
   `--moe-runner-backend auto`, `SGLANG_OPT_FP8_WO_A_GEMM=False`,
   `SGLANG_OPT_FUSE_WQA_WKV=0`, graphs disabled).  `MEMT_ROUTE_C_MEMORY_DIR` is
   not needed: the 300 memory tensors are split out of the same weight stream.
3. Pass `--tokenizer-path /path/to/DeepSeek-V4-Flash-0731` (same 129280-token
   vocab): the MemT `tokenizer_config.json` points at
   `modeling_memt.MemTDeepseekTokenizer` remote code that the shim does not
   carry; without it SGLang fails in `init_tokenizer` before any weight is
   loaded.  The generic script passes it when `MEMT_ROUTE_C_TOKENIZER_PATH` is
   set.
4. Memory installation is deferred to the first forward for the online feed
   (`MEMT_ROUTE_C_DEFER_INSTALL=1` default): the native loader's
   `postprocess_weights` quantizes the BF16 staging weights first.  Installing
   the 6.72 GiB memory + 2.5 GiB FP32 StatePool at the end of `load_weights`
   left a 96 GiB A5 die at 90.63 GiB allocated and OOM'd inside
   `NPUMXFP8OnlineMoEMethod` (`npu_format_cast`, 512 MiB request).  C-a keeps
   the immediate install.

Verified C-b argv (inside the container):

```bash
python -m sglang.launch_server \
  --model-path /models/route-c/online-shim \
  --tokenizer-path /models/DeepSeek-V4-Flash-0731 \
  --host 0.0.0.0 --port 30010 \
  --trust-remote-code --page-size 128 --tp-size 8 \
  --attention-backend dsv4 --device npu --watchdog-timeout 9000 \
  --mem-fraction-static 0.60 --max-running-requests 8 \
  --chunked-prefill-size 8192 --max-prefill-tokens 8192 \
  --kv-cache-dtype auto --enable-dp-lm-head --disable-radix-cache \
  --attn-dp-size 8 --reasoning-parser deepseek-v4 \
  --moe-a2a-backend ascend_ops \
  --moe-ascend-ops-config '{"prefill":"allgather","decode":"low_latency"}' \
  --quantization mxfp8 \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph
```

## What was verified (C-a and C-b, 8x Ascend 950DT, 2026-12-26)

* All 8 ranks loaded the native checkpoint, built the route-C subclass and
  installed **300 memory tensors / 20 memory blocks** (BF16 weights, FP32
  `StatePool` 2,684,354,560 bytes = 2 x 1.25 GiB per rank on `npu:0..7`); the
  server started and served `/generate`.
* Native `wo_a` at install time was `torch.float8_e4m3fn` with an F8_E8M0
  `[64, 32]` block scale and `use_npu_arch35_mxfp8_wo_a=True`; a BF16 shadow
  `[8192, 4096]` was built for all 20 memory layers.
* A zero-state query (`rid=memt|rc|query|q0`) read exactly zero from all 20
  layers and produced the **same ids and per-token logprobs as a plain non-MemT
  request on the same server** (max diff 0.0).
* `rid=memt|rc|commit:16|c1` wrote a non-zero state in all 20 layers (per-layer
  absmax up to 11.98) and published it; the following query read non-zero from
  all 20 layers and added a residual in front of `wo_b` on all 20 layers (max
  `delta_absmax` 6.176, 260 non-zero injection events on rank 0); its generated
  ids/logprobs differed from the zero-state query.  A second commit changed the
  output again.
* Memory-only NPU smoke (same node, pure PyTorch ops): one memory layer (layer 4,
  real BF16 weights) ran commit/query/multi-sample forward on `npu:0`; outputs
  and state matched the CPU reference within BF16 tolerance (relative L2
  0.49%-1.11%, cosine ~1), initial state untouched, commit updated the state.

**C-b (MemT-1.0-Flash BF16 checkpoint read in place, online `--quantization
mxfp8`, same BF16 memory): mechanism PASS.**

* With the tokenizer path and deferred install fixes, weight load + online name
  mapping + MXFP8 post-processing took ~24.5 s; all 8 ranks log `DEFERRED
  memory install until first forward (online feed; memory_tensors=300)` and then
  on the first forward `INSTALLED memory tensors=300 layers=20
  wo_a_dtype=torch.bfloat16 shadow=None(0 layers, None)
  use_npu_arch35_mxfp8_wo_a=False quant_config=mxfp8
  runtime=AutoSessionRuntime pool_bytes=2684354560 device=npu:0..7`.  HBM
  after install was ~74 GiB/card; the server became ready at 04:56:43 and
  served `/generate`.
* Rank-0 evidence (1707 lines): `mem_read` 360 events, 260 non-zero, max absmax
  7.59375; `inject` 620 events, 260 non-zero delta, max delta 6.904296875; all
  finite.  Ranks 1-7: zero memory delta (requests routed to DP rank 0).  r7's
  `install` evidence line is missing because the evidence directory was cleaned
  between its first forward and later traffic; the server log still has its
  `npu:7` INSTALLED line and r7's later events are present.
* Requests: `q0` (zero-state query, 12-token prompt, greedy 4) =
  `[320,62,80,5809]`, **identical to a plain stock non-MemT request** (ids and
  per-token logprobs, max abs diff 0.0); `commit:16` c1 auto-published; `q1` =
  `[201,1718,5333,1018]` (different ids; max logprob diff 1.755); a second
  commit changed the logprobs again (max diff 0.805 vs q1; ids same).
* C-b differs from C-a in the low-precision path: `wo_a` stays BF16 under
  `--quantization mxfp8` (no shadow, `use_npu_arch35_mxfp8_wo_a=False`), while
  dense linears and MoE experts are quantized to MXFP8 at load time.  The
  backbone is MemT's own BF16 checkpoint, not the official 0731 checkpoint.

## Boundaries (not claimed)

* The C-a backbone is the **official** `DeepSeek-V4-Flash-0731` checkpoint, not
  MemT's trained backbone.  C-a verifies that the memory module mounts, reads
  and writes, and injects a residual in front of `wo_b` on A5; it is **not** a
  MemT quality/accuracy result.
* **C-b** (MemT-1.0-Flash BF16 checkpoint mapped online + `--quantization
  mxfp8`) is **verified on 8x Ascend 950DT as a mechanism run only**: it loads
  and serves, installs 300 memory tensors / 20 blocks, and shows non-zero
  memory reads and `wo_b` residuals after a commit.  No accuracy/quality
  evaluation of the online MXFP8 path was done (no logprob/LoCoMo/
  MemoryAgentBench comparison), and it used the official 0731 tokenizer (same
  vocab) rather than the MemT custom tokenizer class.
* The **converted MemT `backbone/`** has not been run end-to-end on NPU; the
  converter is CPU-tested (index-only mapping and synthetic conversion).
* The session control used for verification is the plugin's
  `AutoSessionRuntime` (`MEMT_ROUTE_C_AUTO_SESSION=1`): single-rank, single-shot
  commit auto-publish keyed by `memt|<session>|<op>|<nonce>` rids on the normal
  `/generate` endpoint.  It is **not** the production MemT lease/HTTP control
  plane (no leases, snapshots, export or cross-rank state).
* Only rank 0 (DP) served the test requests; ranks 1-7 show zero memory reads.
  Each mode has one successful run on record (C-b after two failed launches:
  tokenizer path, then OOM before deferred install); graph capture, concurrency,
  multi-session, long-run stability and performance are untested.  The memory
  ops are the eager PyTorch reference (`MEMT_MEMORY_OPS=torch`).
* A 32-token greedy text prompt showed near-tie ordering differences from a
  stored baseline; native outputs already vary across DP ranks / eager vs
  graph, and non-MemT / zero-state forwards had exactly zero memory delta.  This
  is not an accuracy claim.

## Where the code is

MemT-1.0 plugin branch `a5/route-c-memt`
(<https://github.com/Alexhaoge/MemT-1.0/tree/a5/route-c-memt>, tip
`35a556b9040129b968cd9cd1303366c52bad4a58`):

* `inference/README_ROUTE_C.md` - route-C modes, launch, environment reference,
  verified record.
* `inference/docs/ascend_a5.md` - A5 overview, invariants, CPU tests and the
  2026-12-26 validation record.
* `inference/start_memt_route_c_npu.sh` - generic C-a/C-b launch script
  (`MEMT_ROUTE_C_FEED`, `MEMT_ROUTE_C_TOKENIZER_PATH`, `MEMT_ROUTE_C_DEFER_INSTALL`).
* `inference/tools/route_c_convert.py` - offline HF -> native `backbone/` +
  `memory/` converter; `inference/tools/route_c_native_shim.py` - native model
  shim builder.
* `inference/memt_sglang/route_c/` - `adapter.py`, `wo_a.py`,
  `models/deepseek_v4.py`, `online_feed.py`, `autopilot.py`, `evidence.py`.
* `inference/tests/test_route_c_*.py` - CPU tests (converter, adapter, autopilot,
  online feed, native shim).

SGLang is used unmodified at commit `85f2e2f55` (A5 image above).  Issues found
in this integration should be fixed in the MemT plugin repository; nothing in
this branch changes SGLang behavior.

## Round 2 (2026-12-26 05:08–06:10 GMT+8): accuracy/performance and BF16 feasibility

Same 8x Ascend 950DT node, SGLang `1.0.2.dev826+g85f2e2f55`.  Full numbers,
methods, raw artifacts and caveats are in the MemT plugin repository:
[`inference/docs/ascend_a5_eval_bf16.md`](https://github.com/Alexhaoge/MemT-1.0/blob/a5/route-c-memt/inference/docs/ascend_a5_eval_bf16.md)
(branch `a5/route-c-memt`, tip `35a556b9040129b968cd9cd1303366c52bad4a58`).

### C-a full-model accuracy vs native baseline

8 fixed prompts, greedy `max_new_tokens=32`, `return_logprob=True`,
`logprob_start_len=0`, `routed_dp_rank=0`; same official tokenizer; prompt ids
identical 8/8 (142 tokens); both sides produce 32 output tokens.

| Metric | Result |
| --- | --- |
| prompt token ids identical | **8/8** |
| greedy output ids fully identical | **1/8** prompts |
| token agreement (all aligned positions) | **67/256 = 26.17%** |
| output common-prefix length | 65/256 = 25.39% |
| input logprobs (n=134) overall rel L2 | **5.90%** (> 5%) |
| output logprobs, common prefix (n=65) overall rel L2 | **14.73%** (> 5%); max abs 0.4875 |

**Verdict: does not pass the POC-like thresholds** (logprob relative L2 < 5%,
token agreement >= 99%) in the current C-a configuration.  This is C-a
(official DSV4 FP8/FP4 backbone + BF16 memory, graphs disabled, zero-state
hooks) vs the native baseline (graphs on); it is **not** a C-b
MXFP8-vs-BF16 accuracy result and not a MemT quality evaluation.  Differences
exist from the first generated token (first token same on 7/8 prompts), so an
ablation is needed to separate graph/eager numerics, zero-state memory hooks,
the 20-layer `wo_a` BF16 shadow and scheduling/KV differences.  (Round 1 showed
that within the same C-a server, a zero-state MemT query equals a plain request
ids+logprobs with max diff 0.0.)

### C-a performance vs native baseline

| Case | Baseline mean | C-a mean | Baseline tok/s | C-a tok/s |
| --- | --- | --- | --- | --- |
| `short_seq_32` (5 runs) | 0.793 s | **8.709 s** | 40.37 | **3.67** |
| `medium_seq_64` (3 runs) | 2.226 s | **18.034 s** | 30.31 | **3.55** |
| `medium_conc4_64` (4 workers x 2) | wall 4.904 s | **wall 139.724 s** | aggregate **104.4** | aggregate **3.664** |

Short is ~11x slower, medium ~8.1x, concurrency-4 aggregate ~28.5x lower.
C-a ran with graphs disabled, pure-torch memory ops and serial admission
(`running-req=1`); baseline used graphs and batch-4 decode.  Attribution mixes
several factors (no ablation); the current C-a prototype is far from
production throughput/latency.

### BF16 backbone feasibility (reduced-layer)

* **Full 43-layer BF16 + memory: not feasible on 8x96 GiB.**  Header-based
  estimate (not an actual OOM run): ~**87.41 GiB/rank** resident
  (lm_head-replicated basis; 86.42 GiB DP-sharded), leaving only 4.3–5.3 GiB
  of the 91.75 GiB usable before KV cache, activations, communication and
  temporary buffers.
* **Reduced 5-layer model (layers 0..4, memory layer 4 only), BF16 + memory:
  PASS (feasibility only).**  8 ranks loaded the BF16 backbone in
  3.68–4.07 s (`mem usage=14.04 GB/rank`); `INSTALLED memory tensors=15
  layers=1 wo_a_dtype=torch.bfloat16 shadow=None(0 layers) quant_config=None
  pool_bytes=134217728`; health 200; `q0 -> commit:16 -> q1` succeeded; rank-0
  evidence `mem_read` 9 (4 non-zero, max 2.890625), `inject` 19 (4 non-zero,
  max delta **1.3681640625**), q0/q1 logprob max |delta| 0.2587.
* **Reduced-layer MXFP8 vs BF16** (same 5-layer shim, 4 raw token-id prompts,
  greedy 16 tokens): token agreement **22/64 = 34.375%** (exact 1/4); logprob
  rel L2 (all positions) **0.6866** (RMS abs 0.949); token-agreeing positions
  rel L2 0.1398; BF16 mean 0.6325 s / **25.30 tok/s** vs MXFP8 mean 0.6780 s /
  **23.60 tok/s** (batch 1, single pass, no steady-state warmup).
* **Boundaries:** the 5-layer truncated model is not a usable full model; the
  numbers are feasibility/sensitivity checks, **not** full 43-layer BF16 or
  MXFP8 accuracy/performance results.  Full C-b (43-layer online MXFP8)
  accuracy/performance was not re-run in round 2 (the local 537 GB copy had
  been cleaned; NFS bandwidth did not fit the window).

**Takeaway:** the round-1 mechanism verification (mounting, read/write,
injection) stands, but the current C-a configuration fails the POC-like
accuracy thresholds and is 8–28x slower than the native baseline; full BF16 is
infeasible on this node and the reduced-layer results are feasibility only.
Further work needs accuracy ablation, graph/kernel/performance work and a
full-model C-b evaluation.
