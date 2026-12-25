# MemT-1.0 route C on Ascend 950 (A5) with SGLang 1.0

This note records an **experimental, out-of-tree integration** that runs
MemT-1.0-Flash's session-memory module on top of SGLang's native DeepSeek-V4
model on Ascend 950 (A5).  It is a verification/usage note only: **no SGLang
source file is modified by the integration and this branch adds no code**.
The integration lives in the MemT-1.0 plugin repository, branch
[`a5/route-c-memt`](https://github.com/Alexhaoge/MemT-1.0/tree/a5/route-c-memt)
(tip `aac4bca3870319d9f5d5c35fdc06a0103c140e90`).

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
| C-b (CPU-tested only) | MemT-1.0-Flash BF16 checkpoint | `MEMT_ROUTE_C_FEED=online` maps the MemT HF weight stream to the public native DeepSeek-V4 namespace on the fly and splits out the 300 memory tensors; `--quantization mxfp8` quantizes at load time (`wo_a` stays BF16, no shadow needed) |
| converted `backbone/` (not run on NPU) | `route_c_convert.py` output: 34223 native-named tensors + config shim | native loader; memory bundle loaded by the adapter |

## Verified environment (C-a)

Recorded 2026-12-26 (GMT+8) on one node with **8x Ascend 950DT (96 GiB HBM per
card)**:

| Item | Value |
| --- | --- |
| Image | `swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.3.0.P250-950-20261224` (image id `sha256:9991f8099c5b...`) |
| SGLang | `1.0.2.dev826+g85f2e2f55`, git `85f2e2f5552ac1785e808153ae9009f10fe47f7c` (2026-12-24) |
| CANN / torch | CANN 9.3.0.P250, `torch 2.13.0+cpu`, `torch_npu 2.13.0.post1`, Python 3.12.16 |
| Backbone | `/home/weights/DeepSeek-V4-Flash-0731` (156 GB, 48 shards; 43 layers, 256 routed experts, `expert_dtype=fp4`, `quantization_config`: fp8 e4m3, ue8m0, block 128x128) |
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

## What was verified (C-a, 8x Ascend 950DT, 2026-12-26)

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

## Boundaries (not claimed)

* The C-a backbone is the **official** `DeepSeek-V4-Flash-0731` checkpoint, not
  MemT's trained backbone.  C-a verifies that the memory module mounts, reads
  and writes, and injects a residual in front of `wo_b` on A5; it is **not** a
  MemT quality/accuracy result.
* **C-b** (MemT-1.0-Flash BF16 checkpoint mapped online + `--quantization
  mxfp8`) is implemented and CPU-tested (real-index parity: 1585 source keys ->
  34223 native backbone targets + 300 memory tensors) but had **not been run on
  NPU** at the time of this note.
* The **converted MemT `backbone/`** has not been run end-to-end on NPU; the
  converter is CPU-tested (index-only mapping and synthetic conversion).
* The session control used for verification is the plugin's
  `AutoSessionRuntime` (`MEMT_ROUTE_C_AUTO_SESSION=1`): single-rank, single-shot
  commit auto-publish keyed by `memt|<session>|<op>|<nonce>` rids on the normal
  `/generate` endpoint.  It is **not** the production MemT lease/HTTP control
  plane (no leases, snapshots, export or cross-rank state).
* Only rank 0 (DP) served the test requests; ranks 1-7 show zero memory reads.
  One successful run was recorded; graph capture, concurrency, multi-session,
  long-run stability and performance are untested.  The memory ops are the
  eager PyTorch reference (`MEMT_MEMORY_OPS=torch`).
* A 32-token greedy text prompt showed near-tie ordering differences from a
  stored baseline; native outputs already vary across DP ranks / eager vs
  graph, and non-MemT / zero-state forwards had exactly zero memory delta.  This
  is not an accuracy claim.

## Where the code is

MemT-1.0 plugin branch `a5/route-c-memt`
(<https://github.com/Alexhaoge/MemT-1.0/tree/a5/route-c-memt>, tip
`aac4bca3870319d9f5d5c35fdc06a0103c140e90`):

* `inference/README_ROUTE_C.md` - route-C modes, launch, environment reference,
  verified record.
* `inference/docs/ascend_a5.md` - A5 overview, invariants, CPU tests and the
  2026-12-26 validation record.
* `inference/start_memt_route_c_npu.sh` - generic C-a launch script.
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
