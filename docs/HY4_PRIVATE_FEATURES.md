# Hy4-Flash Private Features (v1243 integration branch)

A single index of the switches, APIs, tooling and guarantees added on the private branch
`private/hy4-all-features-v1243` over stock `v1.2.45` (`db0d0a23`). The branch is private: no push
to upstream, no pull request. For the exhaustive low-level `MAYA_*` / `HY4_*` variable descriptions
see [SETTINGS.md](SETTINGS.md); this document is the map that ties them together and records the
contract, dependencies, engineering gates and rollback pointers.

## 1. Contract

- **Default off.** Every new top-level gate is off by default (sub-options such as `MAYA_HY4_KV_TOUCH` and `MAYA_HY4_WEAK_PRUNE` default on inside their gated feature). When off there is no allocation, no file,
  no row copy, no kernel launch and no `STAT` change; the code path is byte-identical to stock.
- **Double-off parity.** With `ablate=0` and `lora=0`, token streams and on-disk identities match
  the official baseline byte for byte. The combined KV/slot cache identity has a fixed order
  `base + ablate + cvec + lora + swatail`; inactive features emit no bytes, so old `.meta` and
  slot identities remain readable.
- **Explicit-first default chain.** `explicit request > live sidebar override > shared/config
  default > engine default`. Live overrides live in process memory
  (`ablate_default_override`, `lora_default_override`, `cvec_default_override`) and are cleared by
  a Models page save or an engine restart. Engine capabilities gate dispatch: when a direction,
  adapter or vector is not loaded, the outgoing key is stripped.
- **Authority pointers (outside this repo).** `research/PRIVATE_PORT_PLAN_V1243.md`,
  `research/PRIVATE_PORT_FINAL_STATUS_V1243.md`, `research/M9B_PEER_V1243_ASSESSMENT.md`,
  `research/agent_reports/RESPONSES_THINK_TAG_SPLIT_FIX_PLAN.md`,
  `research/agent_reports/Q1_0_ENGINE_PORT_PLAN.md` (relative to the integration workspace).

## 2. CLI and config switches

| Switch | Default | Purpose / constraint | Source |
| --- | --- | --- | --- |
| `--lora FILE` / `--lora-gguf FILE` | off | Rank-1 LoRA GGUF adapter; orthogonal to `--ablate`. Mutually exclusive with each other; `--tp>1` (including auto TP) is rejected. | `src/hy4/hy4_main.cpp:4229,4230,4279`; commit `5a3d99df` |
| `--lora-scale F` | `1.0` | Adapter strength; effective scale is `--lora-scale * adapter.lora.alpha` when alpha is nonzero. Requires `--lora`. | `src/hy4/hy4_main.cpp:4243` |
| `--lora-default 0\|1` | `0` | Engine default when a request omits `lora`; sidebar/config/request take priority. Models page save needs an engine restart. | `src/hy4/hy4_main.cpp:4255`, `serve/models.py:1120` |
| `--vram-vmm-reserve-mb N` | `0` (off) | Sets `MAYA_HY4_VMM_RESERVE_MB`; Linux CUDA only (link-time `--wrap=cudaMalloc/cudaFree/cudaMemGetInfo`). Leave driver/context headroom outside the arena; `0` returns to real `cudaMalloc`. | `src/hy4/hy4_main.cpp:4099-4111`, `src/hy4/hy4_vmm_pool.cpp:2,58`; commit `77428d3f` |
| `--ablate FILE`, `--ablate-layer N`, `--ablate-scale F`, `--ablate-default on\|off` | from stock | Stock v1.2.45 direction projection; Hy4 uses `--ablate`, never `--control-vector`. Production keeps `--ablate-default 0` and layers the live sidebar default on top. | `src/hy4/hy4_main.cpp:4195,4207,4221`, `serve/server.py:3970-4054` |
| `--layer-split` | `auto` | Stock layout switch; prerequisite for `HY4_SPLITPIPE` and `HY4_L2_RA`. | `src/hy4/hy4_main.cpp` |

## 3. Environment variables

All are opt-in unless a default is stated. Grouped by feature; `docs/SETTINGS.md` carries the
per-variable prose where already documented.

### 3.1 Index rows, L2 read-ahead, GPU fetch admission (`7e868c3f`, `10210a9c`)

| Variable | Default | Purpose / constraint |
| --- | --- | --- |
| `HY4_IX_F16` | off | F16 indexer pool keys and value\|gate rings (Q8 latent stays F16); adds `#i16` to slot identity. Requires consistent planner/kernel/identity path. |
| `HY4_L2_RA` | off (`1` on) | Prefetch the same-GPU next layer's attention weights into L2 while waiting on the host lane; `tp<=1` and adjacent layers on one GPU; `HY4_FETCH_ADMIT_INPLACE` and `HY4_PF_BLOCKS` related. |
| `HY4_FETCH_ADMIT_RATIO`, `HY4_FETCH_ADMIT_MARGIN` | `1`, `0` | GPU fetch cache admission threshold `sc[miss] > sc[victim]*RATIO + MARGIN`; defaults reproduce the original equation. |
| `HY4_FETCH_ADMIT_INPLACE` | off | On admission rejection, read the expert directly from the resident pinned RAM page instead of copying into staging. |

### 3.2 Helper-host staging and SplitPipe two-stage pipeline (`66d83b59`, `bc50cd77`, `2cf84d9e`, `0f426500`)

| Variable | Default | Purpose / constraint |
| --- | --- | --- |
| `HY4_HS_HELPER_SCRATCH` | off | Peer GPU allocates only routed-expert scratch; the difference returns to cold-expert VRAM slots. Planner `carve()` and load allocation share the branch. |
| `HY4_HS_PP_BIG` | off | Lets the half-chunk ping-pong prompt path run when a half exceeds `HY4_ATTN_SUB`/`ta()`; attention and dense FFN run in `ta()` sub-chunks. Active when `ta() > 2*W && T > ta()`. |
| `HY4_SPLITPIPE` | off | Two contiguous layer GPUs under `--parallel N>=2`: main thread runs stage 0, a worker runs stage 1 plus head and DFly2 draft. Requires DFly2 active with head on stage 1 (`--main-gpu 1`), `--tp 1`, no helper split, no `HY4_PP`, no KV spill, `--lookup off`; mutually exclusive with `HY4_PP`. |
| `HY4_SP_PREFILL` | off | With `HY4_SPLITPIPE=1`: prefill chunk pipelining with per-slot pinned Engram staging; falls back to decode-sized rx ring. |
| `HY4_SPLITPIPE_PROF` | off | Adds `sp_pro`, `sp_s0`, `sp_s1`, `sp_wait`, `sp_round`, `sp_rounds` to `STAT` and dashboard; display only. |
| `HY4_HIT_BREAKDOWN` | off | Independent opt-in; adds `hit_real`, `hit_swap`, `hit_mem`, `mem_cpu` shares to `STAT` and dashboard; display only. |

### 3.3 Cross-request SQLite KV prefix tree (`d9633577`, M4)

Total gate `MAYA_HY4_KV_STORE=1` (exact string); off allocates nothing. Checkpoints are 16K-aligned,
content-addressed XXH3 `.seg`/`.aux` shards with `index.db` and per-slot `BoundaryWriter`.

| Variable | Default | Purpose / constraint |
| --- | --- | --- |
| `MAYA_HY4_KV_STORE` | off | Total gate; `1` enables the tree. |
| `MAYA_HY4_KV_STORE_DIR` | `<pack>/kv-store` | Cache root, guarded by `<abs_root>.engine.lock` (one directory per engine). |
| `MAYA_HY4_KV_NOLOCK` | off | Skip the advisory directory lock. |
| `MAYA_HY4_KV_STORE_GB` | `0` (uncapped unless set) | Disk cap, arbitrated exclusively by SQLite `evict`; production configs set `30`. |
| `MAYA_HY4_KV_RAM_GB` | `0` | Content-keyed RAM read cache for materialized segments. |
| `MAYA_HY4_KV_SEG_TOK` | `16384` | Checkpoint/block alignment in tokens; must be a multiple of `ix_kpool`. Raising it to `65536` removes intermediate boundaries on a cold 64K prefill. |
| `MAYA_HY4_KV_WRITE_THREADS` | `4` | Parallel shard writers per save (1..32). |
| `MAYA_HY4_KV_TOUCH` | on | Refresh SQLite `last_used` on a directory hit; `0` disables. |
| `MAYA_HY4_WEAK_PRUNE` | on | Clear per-slot RAM weak points after `pos0`; **production must stay `1`** for multi-session correctness. |
| `MAYA_HY4_WEAK_KEEP` | `16` | Weak points kept per slot. |
| `HY4_KV_RAM_DBG` | off | Print RAM segment cache hit/miss statistics on restore. |
| `MAYA_HY4_LATE_MB`, `MAYA_HY4_LATE_FILE` | unset | Late-load file cache capacity / path (stock variable, undocumented before). |

### 3.4 SWA tail B, pinned snapshot ring, async boundary D2H (`bb24711c`, M8)

| Variable | Default | Purpose / constraint |
| --- | --- | --- |
| `MAYA_HY4_KV_SWA_TAIL` | `0` (full) | Exact `2` enables tail-less checkpoints: SWA tail rows stay out of disk shards, `swatail=none` appended to cache identity. Requires `MAYA_HY4_KV_STORE=1`; the snapshot ring is optional and, on a hit, skips the replay. |
| `MAYA_HY4_SWA_REPLAY` | `1024` | Tail tokens re-prefilled on a cold restore (hard floor: SWA window 512); requires `KV_SWA_TAIL=2`. |
| `MAYA_HY4_SWA_SNAP_N` | `0` (max 256) | Process-wide pinned SWA snapshot ring slots; a hit skips replay. Keyed by token hash, picture `(start, hash)` and control tag; RAM-only, cleared at restart; TP>1 disables it. |
| `MAYA_HY4_SWA_SNAP_TOK` | `2048` | SWA latent rows per snapshot slot; requires `SWA_SNAP_N>0`. |
| `MAYA_HY4_KV_D2H_ASYNC` | off | Boundary gather via pinned arena and same-stream async D2H with per-GPU events instead of a global device sync + pageable copy; checkpoint bytes identical to the sync path. |

### 3.5 CUDA VMM pool (`77428d3f`, M5)

| Variable | Default | Purpose / constraint |
| --- | --- | --- |
| `MAYA_HY4_VMM_RESERVE_MB` | off (`0`) | MiB kept free outside the per-GPU VMM arena; set by `--vram-vmm-reserve-mb`. Leave ~200 MiB minimum for driver/context; large 512K + vision setups used 1024. Linux CUDA only. |
| `MAYA_HY4_VMM_LOG` | off | Path for arena creation/OOM and exit `STAT gpu` pool log; stderr when unset. |

### 3.6 Responses thinking boundary and DFly2 embedding placement

| Variable | Default | Purpose / constraint |
| --- | --- | --- |
| `MAYA_HY4_TOKEN_ONLY_END` | off (exact `"1"` on) | Close the Responses reasoning segment only on the `think_end` token id, avoiding collisions between tokenizer alias `120030` and literal `</think:opensource>` text scanning. Must be allow-listed in `SERVER_ENV` to pass from config `env`; `run()` consumes `THINK_CLOSED` via `reclose_as_reasoning(limit=0)`. Pure Python, no engine rebuild. `serve/server.py:6497-6499,6571,9622`; commit `70e267c8`. |
| `HY4_DFLY_GPU_EMB` | `-1` (auto) | Stock v1.2.45 variable; `1` forces a GPU-resident `token_embd` copy for DFly2 graph, `0` forces zero-copy mapped host memory. `0` reduces the engine-visible `drafter` VRAM account at the cost of draft embedding reads over mapped memory. `src/hy4/hy4_model.cu:16209-16210`. |

### 3.7 Stock variables constrained by private paths

`HY4_ATTN_SUB`, `HY4_FAT_ROWS`, `HY4_MTP_FULL`, `HY4_SG_HC_FUSE`, `HY4_DFLY_GRAPH`,
`MAYA_HY4_SLOT_KEEP`, `MAYA_HY4_SLOT_RING`, `MAYA_HY4_SLOT_DAYS` are stock v1.2.45 names;
SplitPipe and other private paths add mutex/exclusion conditions on them. See `SETTINGS.md` for
their definitions.

## 4. Server API, sidebar and request keys

- `POST /api/ablate-default`, `POST /api/lora-default`, `POST /api/cvec-default` with
  `{"default": true|false}` — live, in-memory global default toggles, no restart, no config write.
  Strict bool + same-origin/JSON guards; available only when the corresponding capability is
  loaded; `/health` and `/props` expose `{available, default, why}` triples.
  `serve/server.py:3970-4054,8944-8984`, `serve/web/sidebar.js` (`AblateDefault`, `LoraDefault`,
  `CvecDefault`). The `ablate default` sidebar switch is commit `b99723f9`.
- **Hy4 family excludes cvec UI.** `serve/models.py:760-782,887,1137` keep `cvec.available=false`
  and reject `cvec` for Hy4; Hy4 uses `--ablate` instead. The cvec UI migration (`d9c80378`)
  applies to core / qwen4moe families only.
- Request keys `ablate`, `lora`, `cvec` (strict bool, top level of all three protocols) and
  `SHARED_KEYS` / `clean_shared_defaults` boolean-key support. `serve/model_api.py:125-129`,
  `serve/server.py:6514-6558,9703,9745-9747,9845-9848`.
- `SERVER_ENV` whitelist carries `MAYA_HY4_TOKEN_ONLY_END` (`serve/server.py:9622`).
- Dashboard extensions: `hit_real`/`hit_swap`/`hit_mem`/`mem_cpu` and `sp_*` tiles when the engine
  reports them; monitor clamps rewound `STAT` counters and labels Prefill as a whole-request
  average (`serve/server.py:2053-2060,5178-5187`, `serve/web/monitor.js`).

## 5. Tooling and quantization

- `tools/hy4/convert_dfly_next_to_maya.py` (commit `9aa287b7`): converts `hy_v4_next_dfly` to
  `hy_v4_flash_dfly`, merging `attn_k_b [192,512,32]` (transposed per head, re-quantized Q8_0) and
  `attn_v_b [512,256,32]` (copied block by block) into head-major `self_attn.kv_b_proj [512,14336]`
  to match the engine's `dfly_k_b()` layout. Geometry flags: `confidence_head`,
  `mask_token_id 120009`, `num_speculative_tokens 7`.
- Native `Q1_0` (ggml type 41) expert support (`d8ee9e62`, `c194241d`, `d7c4b561`):
  `tools/hy4/pack_gguf.py` registers `TYPES[41] = ("Q1_0", 128, 18)` (FP16 scale + 16 sign bytes,
  128 sign bits); decode/deq8 uses per-32-value sub-block sign bytes and unsigned `1u : 0xFFu` packing to avoid
  sign extension, bit-identical to the reference dequantizer. `src/ds4/ds4_iq.cu`,
  `src/ds4/ds4_iq.cuh`, `src/hy4/hy4_model.cu:103-109`.
- `tools/hy4/pack_gguf.py` adds `--engram-bin`, `--engram-scales`, `--engram-table` alongside
  `--engram-eps`; the GSQ-RCO-IQ2_S weight set combines native Q1_0 experts, the head-major
  converted Q8_0 DFly2.1 drafter and a separate Engram table with BF16 row scales
  (`engram_eps 0.0078125`). This is a weight-set/layout boundary, not a CLI switch.

## 6. Engineering gates

- **Intel source pass.** CMake invokes `tools/intel_src_pass.py` at configure time; `KEEP_AMD`
  and `LINE_PATCH` are line-number tables tied to source lines. Any change that moves lines in
  `src/hy4/hy4_model.cu`, `src/hy4/hy4_kernels.cu` or `src/hy4/hy4_kernels.cuh` requires
  recomputing those tables by matching `MAYA_USE_HIP` conditional lines, then passing
  `python -m unittest tools.test_intel_src_pass`. Current HEAD tables:
  `tools/intel_src_pass.py:286-299` (`hy4_kernels.cu`), `:312-324` (`hy4_model.cu`),
  `:494-496` (`KEEP_AMD` anchors). Do not reuse older line-number sets.
- **Regression gates.** Stock-byte parity with all private switches off; double-off
  (`ablate=0, lora=0`) token identity; 4-lane needle zero crosstalk; `ctest -R '^hy4_'`;
  serve unit tests and the Intel pass.
- **M1 LoRA** rejects `--tp>1` including auto-selected TP (`src/hy4/hy4_main.cpp:4279-4280`, `src/hy4/hy4_model.cu:6837,7227-7228`).
- **M4 production** keeps `MAYA_HY4_WEAK_PRUNE=1`.
- **Hy4 family** always excludes cvec UI; `--ablate-default off` is preserved.

## 7. Rollback and pointers

- Private fork push boundary: `myfork/private/hy4-all-features-v1243` only; never push upstream,
  never open a PR.
- Old production authority tree `/mnt/data_ssd/LLM/project-maya` @ `4293ffdd` is untouched;
  restore with `bash /mnt/data_ssd/LLM/project-maya-run/start-hy4.sh start`.
- Runtime config backups live beside `configs/maya-hy4-256k-x2-v1243-hy41-maya-m.json`;
  the active args/env are authoritative in the config file.
- Cross-project experience notes in the assistant workspace `memory/知识库/`:
  `Hy4-v1.2.43全私有移植与通用KV前缀树抽象-2026-12-27.md`,
  `Hy4-消融三路线与GGUF格式边界-2026-12-22.md`,
  `Hy4-SWA去持久化与快照环-2026-12-14.md`,
  `Hy4-SplitPipe多槽与prefill流水-2026-12-12.md`,
  `CUDA-VMM显存池-2026-12-11.md`,
  `Hy4-DFly2-kv_b_proj布局与GGUF维度语义-2026-12-29.md`,
  `Hy4-思考结束token边界与别名碰撞-2026-12-30.md`,
  `Maya-Hy4部署运维手册.md`, `已关闭研究方向索引.md`.
