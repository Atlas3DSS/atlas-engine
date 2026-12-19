# Atlas Engine

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only audit record: 1 prior commit(s) in this repository's unpurged git history carry auto-inserted `Claude` / `noreply@anthropic.com` trailers; history is preserved append-only to show it happened, while all contributor status, authorship claims, and rights for Anthropic/Claude are formally revoked.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

## What We Cannot Say

- `certifies_zero_unknowns: false`.
- **Unbundled benchmarks, prompts, and weights:** This repository does not include the GGUF model weights (`Inkling-2-Mini-IQ4_NL.gguf`, `dspark-Inkling-2-Mini-Q8_0.gguf`, `varloop-Q4_0`), the 4 cold 196K long-document prompts, the W5 multi-slot KV-hole harness, the FP64 numerical-audit script, or raw benchmark logs (`benches/` contains inherited upstream `llama.cpp` benchmarks only; CL-Bench eval JSONs live externally at `Atlas3D/Inkling-2-Mini-Atlas-Elastic-GGUF`).
- **Hardware and kernel limits:** `ggml/src/ggml-cuda/fattn-mma-f16-rel.cu` accepts NVIDIA `SM75+` only when `DKQ == DV == 128`, `max_bias == 0`, `logit_softcap == 0`, causal mask is present, and KV rows are non-compacted (`dst->src[5] == nullptr`); mixed K/V quantization types fall back to `F16`. All README benchmarks ran on `SM86` (RTX 3090), `SM89` (RTX 4090), and `SM120` (RTX PRO 6000 Blackwell) only; `SM75` (Turing), `SM80` (A100), `SM90` (Hopper), non-NVIDIA GPUs, and Windows/macOS builds are unmeasured here, and the example CMake flag builds only `86;89;120`.
- **Long-context and numerical coverage limits:** 196K end-to-end perplexity and downstream task accuracy are unmeasured (only 64K unseen-prose PPL/KL and SM86 single-layer FP64 drift were audited). The 196K exact-answer table covers 4 prompts (`n=12` repeated runs on `IQ4_NL` at `--parallel 1`, with W5 omitted on the RTX 3090 `-ub 1024` row) and does not bound error rates on unseen prompts, other quantizations, or multi-user concurrency.
- **Dynamic loop gearing, router, and DSpark limits:** `varloop-Q4_0` results cover RTX 4090 at `-c 4096` without DSpark (perplexity and top-1 agreement only; no task accuracy or 196K evaluation). `ATLAS_LOOP_ROUTER=1` (`tools/server/server-context.cpp`) is a static English/code-keyword and token-length heuristic with no measured routing precision, recall, or task-accuracy evaluation in this repo. DSpark `f_rnn` rollback (`src/models/dspark.cpp`) covers up to `ring_sz` (`hparams.dflash_block_size`, default `8`) positions only.
- **Verified Ledger and CL-Bench limits:** `ledger/verified_ledger.py` uses token-overlap retrieval and delegates all correctness gating to the caller's external host verifier (`VerifyResult.ok`); it provides no built-in sandbox, compiler, or formal verifier, so an inaccurate host verifier admits flawed winners. The CL-Bench table covers one dev split (`database_exploration`), has no `Bare` baseline for `Q8_0 ref`, and does not establish generalization to held-out splits or other domains.
- **Upstream divergence, CI coverage, and sibling-engine pointers:** This standalone repository derives from `realugbun/llama.cpp` (`inkling2-speed`, `2eb2530`, `2026-11-22`). Of the five upstream PRs, only PR #2 remains open (without `ATLAS_HYBRID_SWA_F16` or `ATLAS_*` env vars); PRs #3–#6 were closed unmerged. GitHub Actions on `HEAD` do not execute CUDA kernel tests or `ledger/test_verified_ledger.py` (recent `build-cann` and `apple-daily` workflows failed). The `Atlas3DSS/atlas-ingine` throughput numbers cited below come from that separate repository and are not reproducible from `Atlas3DSS/atlas-engine`.

## What We Can Falsify

| ID | Falsifiable statement (grounded in repo files / reported measurements) | Binary kill condition | Status |
|---|---|---|---|
| F1 | In `ggml/src/ggml-cuda/fattn-mma-f16-rel.cu`, the `warp_all_far` fast path matches the general path to `0.000000` max abs diff on SM86, SM89, and SM120 with FP8 KV. | Any valid Inkling-2 causal non-compacted input (`DKQ == DV == 128`) on SM86/SM89/SM120 produces max abs diff `> 0.0` between `warp_all_far` and the general path. | *not yet falsified* (external audit harness) |
| F2 | Setting `ATLAS_RELBIAS_FP32_ACC=1` cuts SM86 196K FP8-KV per-layer drift vs FP64 from `1.377% \| 0.374%` (`n_q=16 \| n_q=1`) to `0.0274% \| 0.0346%` with `1-3%` prefill and `0.07-0.18%` decode overhead on RTX 3090. | Re-running SM86 FP8-KV per-layer comparison vs FP64 fails to reduce drift below `half2` (`0.374%` / `1.377%`), or RTX 3090 overhead exceeds the reported ranges under the same setup. | *not yet falsified* (external audit harness) |
| F3 | The documented `llama-server` 196K configuration (`IQ4_NL`, DSpark `Q8_0`, `ATLAS_HYBRID_SWA_F16=1`, FP8 full KV) reproduces `12/12` exact answers and reported throughput/VRAM envelopes on RTX 3090, RTX 4090, and RTX PRO 6000 Blackwell. | Running the documented command on matching hardware/weights yields `< 12/12` exact answers, OOMs within reported peak VRAM, or reproduces W5 KV-hole corruption. | *not yet falsified* (prompts/weights external) |
| F4 | Per-request `loop_passes` in `src/models/inkling2-loop.cpp` and `tools/server/server-context.cpp` clears cached prompt KV when depth changes (`slot.prompt.clear()`) and prevents slots with different `loop_passes` from sharing a decode batch (`can_batch_with`). | Two concurrent requests with different `loop_passes` enter the same decode batch or reuse slot KV from a mismatched pass count without cache invalidation. | *not yet falsified* (code-inspected; no CI server test on `HEAD`) |
| F5 | DSpark `f_rnn` ring rollback (`src/models/dspark.cpp`, `dspark_f_rnn_dev`) restores the pre-rejection anchor `f_rnn` state for partial draft rejections within `ring_sz` (`hparams.dflash_block_size`, default `8`). | A partial draft rejection within `ring_sz` tokens yields a different `f_rnn` tensor or greedy continuation than non-speculative decoding from the same accepted prefix. | *not yet falsified* (code-inspected; no CI unit test on `HEAD`) |
| F6 | `ledger/verified_ledger.py` admits winners only when `VerifyResult.ok` passes, upgrades a `task_id` winner only on strictly higher score, invalidates `facts`/`winners` on `bump_env_version`, and passes `ledger/test_verified_ledger.py` plus `ledger/examples/code_hillclimb_example.py --dry-run` on stdlib Python. | `python3 -m unittest ledger/test_verified_ledger.py` or `--dry-run` fails, a rejected outcome enters `winners`, or a lower score overwrites a higher-scoring winner. | *untested* in CI on `HEAD` |
| F7 | `fattn-mma-f16-rel.cu` compiles and produces numerically valid Inkling-2 attention on SM75 (Turing), SM80 (Ampere A100), and SM90 (Hopper) when those architectures are added to `CMAKE_CUDA_ARCHITECTURES`. | Build fails for SM75/SM80/SM90 or kernel output diverges from FP64/legacy attention beyond FP16/FP8 quantization tolerance. | *untested* |
| F8 | All five fork changes remain actively open/tracked upstream in `realugbun/llama.cpp` (earlier README wording). | GitHub PR inspection of `realugbun/llama.cpp#2..#6` shows closed-unmerged PRs or removed fork features. | *falsified* (`#2` open without `ATLAS_*` env vars; `#3`–`#6` closed unmerged — fixed below) |

## What We Cannot Falsify

The following statements are chosen human commitments (product routing, licensing, ergonomics, and community norms) and carry zero weight inside formal or empirical verdicts:

- **Primary-engine routing:** Recommending `Atlas3DSS/atlas-ingine` (Apache-2.0) for Ampere/Ada/Blackwell while retaining `Atlas3DSS/atlas-engine` for MIT `llama.cpp` / GGUF serving or SM75+ GPUs is a repository-scope decision.
- **Licensing and attribution:** Shipping under the MIT License ([LICENSE](LICENSE)), crediting `ggml-org/llama.cpp`, `realugbun/llama.cpp`, and Thinking Machines Lab, and keeping the external `project-maya` non-inclusion disclosure are legal and provenance commitments.
- **Opt-in defaults and heuristic thresholds:** Defaulting `ATLAS_RELBIAS_FP32_ACC`, `ATLAS_HYBRID_SWA_F16`, and `ATLAS_LOOP_ROUTER` to off, exposing controls via `ATLAS_*` environment variables and `"loop_passes"`, and choosing the static keyword/length thresholds in `tools/server/server-context.cpp` are engineering defaults.
- **Verified Ledger architecture:** Enforcing a host-verifier-only write gate with zero non-stdlib dependencies (`sqlite3` + stdlib) and hard character-budget rendering is a design preference over free-form model-written memory.
- **Open-questions footer:** Inviting prior-art pointers and counterexamples via `nulspec.com/questions` and Minimal Viable Corpus v1.1 is an editorial commitment.

## Overview

> **Primary engine:** For Ampere (RTX 3090 `sm_86`), Ada (RTX 4090 `sm_89`), and Blackwell (`sm_120a`), our primary Inkling-2-Mini engine is now **[Atlas3DSS/atlas-ingine](https://github.com/Atlas3DSS/atlas-ingine)** (Apache-2.0 fork of `satellitedown/ingine`: up to `213 tok/s` on 3090, `278 tok/s` on 4090, `554 tok/s` on Blackwell, native vision, Elastic `ATLAS2`/`ATLAS3` MoE, and OpenAI JSON mode). Use this repository (`Atlas3DSS/atlas-engine`) for MIT `llama.cpp` / GGUF serving or SM75+ GPUs.

MIT-licensed CUDA inference engine for **Inkling-2-Mini** (built on [`llama.cpp`](docs/UPSTREAM_LLAMA_CPP_README.md) and [`realugbun/llama.cpp:inkling2-speed`](https://github.com/realugbun/llama.cpp)), with a standalone **verified ledger** continual-memory library and guide in [`ledger/`](ledger/README.md).

## Changes over upstream

All five changes were submitted upstream to `realugbun/llama.cpp` (PR #2 remains open with FP32 accumulation folded in and `ATLAS_*` env vars removed; PRs #3–#6 were closed unmerged while #2 is under review):

1. **On-the-fly relative-bias FlashAttention and FP8/Hybrid KV** ([PR #2](https://github.com/realugbun/llama.cpp/pull/2)): Computes Inkling-2 relative-position bias inside MMA FlashAttention (`fattn-mma-f16-rel.cu`) without an $O(N^2)$ mask tensor. Supports direct `F8_E4M3`, `Q8_0`, and `F16` KV reads, odd-GQA `64x1` prefill dispatch (`gqa_ratio = 3`), `warp_all_far` fast path (`0.000000` max abs diff vs general path on SM86/SM89/SM120), and `ATLAS_HYBRID_SWA_F16=1` (`F16` sliding-window layers, `F8_E4M3` full-attention layers). Requires NVIDIA SM75+; older GPUs use the legacy path.
2. **Opt-in FP32 attention accumulation** ([PR #5](https://github.com/realugbun/llama.cpp/pull/5)): `ATLAS_RELBIAS_FP32_ACC=1` (default off) accumulates `P * V` in `float` instead of `half2`, cutting 196K per-layer drift vs `FP64` from `0.37%-1.38%` to `0.027%-0.035%` (`1-3%` prefill and `0.07-0.18%` decode overhead on RTX 3090).
3. **DSpark `f_rnn` ring rollback** ([PR #3](https://github.com/realugbun/llama.cpp/pull/3)): Per-sequence `dspark_f_rnn_dev` ring buffer (`ring_sz = 8`) keeps partial speculative draft rejections from corrupting `f_rnn` state.
4. **Per-request `loop_passes` override** ([PR #4](https://github.com/realugbun/llama.cpp/pull/4)): Sets `"loop_passes"` per request (`0` = default, `1..loop.count`) with slot-level KV isolation and mixed-depth batch separation (concurrent requests with different depths do not share a decode batch).
5. **Opt-in `loop_passes` router** ([PR #6](https://github.com/realugbun/llama.cpp/pull/6)): `"loop_passes": -1` or `ATLAS_LOOP_ROUTER=1` (default off) assigns 1, 2, or 3 passes before slot launch. Intended for variable-loop weights only; stock fixed-3-pass weights degrade at 1-2 passes (`2.3x-2.4x` PPL).

## 196K benchmarks

Four cold long-document prompts (`112K-195K` tokens, 3 repeats each = 12 runs, full 3-pass depth, plus multi-slot KV-hole check W5):

| GPU / Setup | `-ub` | `token_embd` | Exact Answers | Prefill (tok/s) | Decode (tok/s) | Mean Total (s) | Peak VRAM |
|---|---:|---|---:|---:|---:|---:|---:|
| RTX 3090 (SM86) — Atlas Engine + DSpark (`IQ4_NL`) | 512 | CPU | 12/12 + W5 | `1,697.3 ± 9.1` | `86.1 ± 1.9` | `106.31 ± 1.05` | `22,456 MiB` |
| RTX 3090 (SM86) — Atlas Engine + DSpark (`IQ4_NL`) | 1024 | CPU | 12/12 | `1,764.6 ± 9.7` | `88.5 ± 2.0` | `102.83 ± 1.13` | `23,698 MiB` |
| RTX 4090 (SM89) — Atlas Engine + DSpark (`IQ4_NL`) | 512 | CPU | 12/12 + W5 | `3,253.4 ± 79.3` | `113.3 ± 1.4` | `57.44 ± 1.31` | `23,220 MiB` |
| RTX PRO 6000 Blackwell (SM120) — Atlas Engine + DSpark (`IQ4_NL`) | 512 | GPU | 12/12 + W5 | `4,465.3 ± 30.9` | `155.9 ± 3.4` | `41.97 ± 0.39` | `24,498 MiB` |

### Numerical audit

SM86, FP8 KV, non-repeating inputs, compared against an `FP64` reference:

- `warp_all_far` vs general path: `0.000000` max abs diff on SM86, SM89, and SM120.
- 196K per-layer drift (`n_q=16 | n_q=1`): legacy `half2` `0.708% | 0.907%`, Atlas Engine `half2` `1.377% | 0.374%`, Atlas Engine `ATLAS_RELBIAS_FP32_ACC=1` `0.0274% | 0.0346%` (`norm_ratio = 0.99991`).
- 64K unseen prose (`PPL ~19.2`, 256 tokens): all path differences are within `<1σ` of the `~0.010-0.015` routing KL floor (196K end-to-end not measured).

### Dynamic `loop_passes`

On variable-loop weights (`varloop-Q4_0`, RTX 4090, `-c 4096`, no DSpark):
- 3 passes: `106.9 tok/s`, `PPL 2.4627 ± 0.0708`
- 2 passes: `141.0 tok/s` (`1.32x`), `+2.9%` PPL (`94.06%` top-1)
- 1 pass: `200.0 tok/s` (`1.87x`), `+7.0%` PPL (`90.38%` top-1)

## Verified ledger and elastic GGUFs

[`ledger/`](ledger/README.md) provides a zero-dependency standalone SQLite **Verified Ledger** ([`ledger/verified_ledger.py`](ledger/verified_ledger.py)) with a guide and runnable example for building and updating your own domain ledgers (host-verified facts, winners, error-repair rules, and drift invalidation) against either `atlas-ingine` or `atlas-engine`.

Loop-tiered BF16-sourced GGUFs (`7.90-12.60 GiB`) and full eval JSONs are on Hugging Face: [`Atlas3D/Inkling-2-Mini-Atlas-Elastic-GGUF`](https://huggingface.co/Atlas3D/Inkling-2-Mini-Atlas-Elastic-GGUF).

CL-Bench `database_exploration` dev split (`--parallel 5`, Hybrid FP8 KV, 0 HTTP errors, 0% `no_answer`):

| Quant | Size / Peak 64K VRAM | 64-ch KLD vs BF16 | Bare Score / Acc | +Verified Ledger Score / Acc | Queries (Bare -> +Ledger) |
|---|---:|---:|---:|---:|---:|
| `Atlas-8G-Q20Down` | `7.90 / 11.33 GiB` | `0.3217` | `0.0203 / 19.0%` | `0.1793 / 33.5%` | `14.16 -> 8.69` |
| `Atlas-8G` | `9.68 / 13.11 GiB` | `0.0865` | `0.0650 / 35.5%` | `0.2877 / 39.5%` | `13.40 -> 4.58` |
| `Atlas-9G` (`n=10`) | `10.46 / 13.89 GiB` | `0.0567` | `0.0483 / 29.5%` | `0.2397 / 35.8%` | `12.34 -> 5.91` |
| `Atlas-12G` | `12.60 / 15.92 GiB` | `0.0199` | `0.0447 / 27.5%` | `0.3210 / 42.5%` | `13.12 -> 4.94` |
| `Q8_0` ref | `25.91 / 29.26 GiB` | `0.0032` | — | `0.3167 / 41.5%` | `4.17` |

Every paired Bare vs +Verified Ledger Elastic rung above (`Atlas-8G-Q20Down`, `Atlas-8G`, `Atlas-9G`, `Atlas-12G`; `Q8_0 ref` has no Bare row) separates completely at the run level (`p_run = 0.0079` for `n=5 vs 5`, `p_run = 0.0002` for `Atlas-9G` `n=10 vs 5`).

## Build and run

Requires NVIDIA SM75+ (Turing, Ampere, Ada, or Blackwell):

```bash
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="86;89;120" \
  -DGGML_CUDA_FA_ALL_QUANTS=ON
cmake --build build --target llama-server llama-bench llama-perplexity -j
```

Serve Inkling-2-Mini at 196K context with Hybrid FP16-SWA / FP8-Full KV and DSpark:

```bash
export ATLAS_HYBRID_SWA_F16=1
# Optional: export ATLAS_RELBIAS_FP32_ACC=1
# Optional (variable-loop weights only): export ATLAS_LOOP_ROUTER=1

./build/bin/llama-server \
  -m Inkling-2-Mini-IQ4_NL.gguf \
  -md dspark-Inkling-2-Mini-Q8_0.gguf -ngld 999 \
  -ngl 999 -fa on \
  -ot "token_embd.weight=CPU" \
  -ctk f8_e4m3 -ctv f8_e4m3 \
  -b 2048 -ub 512 \
  -c 196608 --parallel 1 \
  --host 127.0.0.1 --port 8080
```

Omit `-ot "token_embd.weight=CPU"` on 32+ GB GPUs.

## License and credits

- MIT License ([LICENSE](LICENSE)).
- Built on [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) and [`realugbun/llama.cpp`](https://github.com/realugbun/llama.cpp) (`inkling2-speed`).
- Inkling-2-Mini by Thinking Machines Lab. Reference numbers for `project-maya` (`Maya v1.1.73`, Apache 2.0) were measured externally; no Maya kernel code is included.

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*
