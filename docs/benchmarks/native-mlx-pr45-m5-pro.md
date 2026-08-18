# Native MLX runtime: historical baseline and current acceptance status

Date: 2026-08-18

Machine: MacBook Pro (Mac17,9), Apple M5 Pro, 24 GB unified memory

OS: macOS 27.0 (26A5406e)

Toolchain: Xcode 27.0 (27A5209h), Apple Swift 6.4

Dependencies: `mlx-swift` 0.31.6, `mlx-swift-lm` 3.31.4
Build: release

> **PR status: draft; hard acceptance gate failed.** The large tables below are the historical
> baseline captured before the current runtime changes. They are retained for comparison, but are
> not valid final evidence for the current working tree. The 2026-08-18 gate rerun described next
> stopped at exact packed-batch parity, as required by the acceptance plan.

## Current hard-gate rerun

Source: local JJ change stack ending at change `kuxzsqnlrmqs` (`perf: reuse prepared MLX
model`). The pre-documentation working-source diff used for the runs had SHA-256
`37299c82962d0ead7406df86f96cb360d64888c298540eb3f9cbe93e9c9cc695`. This stack has not been
published because the hard gate failed.

Release command shape:

```sh
KEYTYPE_MLX_MODEL_DIR="<model-directory>" \
KEYTYPE_MLX_RUN_MATRIX=1 \
KEYTYPE_MLX_MATRIX_ITERATIONS="<count>" \
swift test -c release --package-path Packages/MLXModelRuntime \
  --filter MLXModelRuntimeTests/testStrategyMatrixBenchmark
```

The pinned Qwen3.5 2B hybrid model preserves exact output only by taking the safe sequential
fallback: zero batch hits and two fallbacks in the measured frontier. An experimental hybrid
packed-cache path changed output and was removed. A pure-KV control isolated the failure from the
Mamba cache: distinct tokens packed into one call changed row 1 while row 0 stayed exact. Reversing
row order still left row 1 wrong, duplicate-token rows were exact, and the model output shape was
the expected `[2, 1, 151936]`. The largest observed first-level logit difference was about `5.01`.

| Candidate control and revision | Format | Iterations | Batch hits / fallbacks | Reference/incremental parity | Packed-batch parity | Result |
| --- | --- | ---: | ---: | --- | --- | --- |
| `mlx-community/Qwen2.5-0.5B-4bit@8b4323d` | 4-bit MLX | 3 | 2 / 0 | pass | fail | reject |
| `mlx-community/Qwen2.5-3B-4bit@76ae310` | 4-bit MLX | 1 | 2 / 0 | pass | fail | reject |
| `mlx-community/SmolLM-1.7B-4bit@c68751f` | 4-bit MLX | 1 | 2 / 0 | pass | fail | reject |
| `mlx-community/Qwen2.5-0.5B-bf16@ef6b695` | BF16 MLX | 3 | 2 / 0 | top-set mismatch; argmax stable | fail | reject |

These short control runs are diagnostic, not publishable latency or quality benchmarks. One sample
cannot support p95 claims, and none of these models is authorized for the catalog. They show that
changing only the model family or removing quantization does not presently satisfy the exact
packed-batch gate.

The safe implementation remains conservative and passes its Release suite: 32 tests passed, with
8 expected live/benchmark skips. The full PR acceptance run, 30-minute soak, publication, and Codex
review were intentionally not performed after this hard gate failed.

## Historical baseline scope and source identity

This artifact covers the complete public benchmark set used for the final native-MLX PR:

- all three pinned MLX catalog bundles and matching GGUF Base quantizations;
- 200-request anchored-logit microbenchmarks for every backend/model pair;
- 30-iteration strategy matrices for every MLX bundle;
- all five committed KeyTypeBench suites for every model;
- paired `reference+full` versus production `incremental+full` differential reports for MLX;
- all-bundle live preflight, focused package tests, and a Release app build.

The model runs used committed parent `94ae5ed6c8f47105ec3a9d09e40258df61be26c2`
plus working source patch SHA-256
`be7fff423846a64df927349dbbf73f96b62185d0f3d93a9e623bac4e75effcd1`.
The benchmark rows record the parent revision because the final changes were still in the JJ
working commit. The artifact records the patch digest to bind the exact benchmark source. After
the runs, only model-load lifecycle/error classification, benchmark source-labeling, tests, and
documentation changed; MLX generation, sampling, and cache behavior did not.

## Model provenance

The MLX entries are pinned `mlx-community` conversions of post-trained Qwen checkpoints. They are
not Qwen-published Base MLX bundles. They remain explicit Experimental choices and are never
automatically recommended. GGUF Base remains the default.

| Model | Repository | Revision | Weight SHA-256 |
| --- | --- | --- | --- |
| 0.8B MLX 6-bit | `mlx-community/Qwen3.5-0.8B-6bit` | `779b383518183ae3af13b26a5cdc829a26f7c937` | `24e8db49de3a266ff8d3a0aa7277244c44982ad9f78584923500de46b0bfb8fe` |
| 2B MLX 4-bit | `mlx-community/Qwen3.5-2B-MLX-4bit` | `93760be4f1f69842a46bc13dbdc0f19e291392a3` | `713fe7e5d3c3965f7106b0d0ee17615f7869c23c8d327996df8c1196fbcf07d5` |
| 4B MLX 4-bit | `mlx-community/Qwen3.5-4B-MLX-4bit` | `32f3e8ecf65426fc3306969496342d504bfa13f3` | `5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db` |

All three MLX manifests share pinned tokenizer files and the verified raw-byte ACPF digest
`26b3789c732204d46b8c7e6e4b8f9f0f`. MLX exposes 248,077 entries; GGUF exposes 248,320. Their
profiles therefore use distinct family-qualified filenames.

## Anchored-logit microbenchmark

Each row uses anchor `The quick brown fox`, eight deterministic suffixes, seed
`0x4D4C585F323030`, and 200 warm requests. MLX uses the production default:
`incremental+full`.

| Model | Backend | Cold load | First request | Warm p50 | Warm p90 | Warm p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B | GGUF | 445.71 ms | 26.43 ms | 9.00 ms | 12.22 ms | 13.36 ms |
| 0.8B | MLX | 1,338.68 ms | 124.27 ms | 8.38 ms | 10.38 ms | 15.81 ms |
| 2B | GGUF | 600.13 ms | 41.02 ms | 14.26 ms | 15.34 ms | 15.71 ms |
| 2B | MLX | 1,403.65 ms | 136.54 ms | 11.38 ms | 15.34 ms | 17.28 ms |
| 4B | GGUF | 926.37 ms | 82.99 ms | 26.59 ms | 29.51 ms | 31.26 ms |
| 4B | MLX | 1,730.35 ms | 341.53 ms | 25.02 ms | 29.25 ms | 31.49 ms |

MLX warm p50 is 6.9%, 20.2%, and 5.9% faster for 0.8B, 2B, and 4B respectively. That narrow
result does not generalize to the tails: MLX p95 is 18.3%, 10.0%, and 0.7% slower. Every MLX cold
load and first request is materially slower. This microbenchmark is not typing-to-overlay latency.

## MLX strategy matrices

Each release row uses 30 iterations and requires exact argmax/top-token parity with the reference.
The workload scores one root, two one-token branches, and two two-token branches.

| Model | Variant | Generation p50 | Generation p95 | First branch | Branch positions | Materialized logits | Full-vocab rows | Batch hits/fallbacks | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.8B | Reference | 49.96 | 54.15 | 18.38 | 10 | 1,240,385 | 5 | 0 / 0 | oracle |
| 0.8B | Incremental | 49.83 | 51.01 | 18.55 | 8 | 1,240,385 | 5 | 0 / 0 | pass |
| 0.8B | + selective | 63.79 | 66.83 | 24.30 | 8 | 1,240,385 | 5 | 0 / 0 | pass |
| 0.8B | + batching | 66.57 | 66.94 | 24.28 | 8 | 1,240,385 | 5 | 0 / 2 | pass |
| 0.8B | + warm-up | 66.38 | 67.52 | 24.27 | 8 | 1,240,385 | 5 | 0 / 2 | pass |
| 2B | Reference | 57.58 | 62.42 | 19.14 | 10 | 1,240,385 | 5 | 0 / 0 | oracle |
| 2B | Incremental | 52.75 | 56.96 | 19.05 | 8 | 1,240,385 | 5 | 0 / 0 | pass |
| 2B | + selective | 61.68 | 63.63 | 21.27 | 8 | 992,564 | 4 | 0 / 0 | pass |
| 2B | + batching | 60.48 | 64.15 | 21.13 | 8 | 992,564 | 4 | 0 / 2 | pass |
| 2B | + warm-up | 62.30 | 65.42 | 21.46 | 8 | 992,564 | 4 | 0 / 2 | pass |
| 4B | Reference | 147.34 | 157.30 | 50.12 | 10 | 1,240,385 | 5 | 0 / 0 | oracle |
| 4B | Incremental | 133.33 | 141.44 | 46.60 | 8 | 1,240,385 | 5 | 0 / 0 | pass |
| 4B | + selective | 138.45 | 145.49 | 49.53 | 8 | 992,564 | 4 | 0 / 0 | pass |
| 4B | + batching | 139.39 | 148.93 | 49.90 | 8 | 992,564 | 4 | 0 / 2 | pass |
| 4B | + warm-up | 141.36 | 189.04 | 49.93 | 8 | 992,564 | 4 | 0 / 2 | pass |

`incremental+full` is the measured winner and the production setting for these hybrid-cache
catalog models. Packed device batching remains implemented for positively identified ordinary KV
caches, but all installed Qwen bundles correctly fall back. Selective transfer also falls back to
full vocabulary when the raw-top boundary is tied; the fallback preserves exact sampler semantics.

## Full KeyTypeBench results

Every model ran all public rows: smoke 36, core 700, edge 300, policy 72, latency 100. Edge used
the same mid-line/FIM opt-in for both sides. MLX reference and production rows used identical
prewarm and decoder settings.

### Exact runtime parity

| MLX model | Smoke | Core | Edge | Policy | Latency | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B | 36/36 | 700/700 | 300/300 | 72/72 | 100/100 | 1,208/1,208 |
| 2B | 36/36 | 700/700 | 300/300 | 72/72 | 100/100 | 1,208/1,208 |
| 4B | 36/36 | 700/700 | 300/300 | 72/72 | 100/100 | 1,208/1,208 |
| **Total** | **108/108** | **2,100/2,100** | **900/900** | **216/216** | **300/300** | **3,624/3,624** |

All 15 differential reports have an empty mismatch list. This proves optimized-runtime parity for
the measured datasets. It is not evidence that the post-trained MLX models are good completion
models.

### Quality and end-to-end evaluator latency

The table reports aggregate utility score and total evaluator p50/p95 in milliseconds. GGUF and
MLX are shown separately because their model provenance differs; no cross-backend quality
superiority claim is valid.

| Model/backend | Smoke | Core | Edge | Policy | Latency |
| --- | --- | --- | --- | --- | --- |
| 0.8B MLX | .397; 98/126 | .171; 175/918 | .293; 70/301 | .917; 0/0 | .086; 75/115 |
| 0.8B GGUF | .369; 68/173 | .172; 76/109 | .315; 68/148 | .917; 0/0 | .087; 76/148 |
| 2B MLX | .369; 101/121 | .169; 202/1,244 | .289; 142/393 | .917; 0/0 | .086; 114/324 |
| 2B GGUF | .369; 121/199 | .200; 175/339 | .334; 117/187 | .917; 0/0 | .135; 140/208 |
| 4B MLX | .386; 269/368 | .201; 451/1,523 | .311; 175/741 | .917; 0/0 | .150; 224/893 |
| 4B GGUF | .508; 280/446 | .198; 346/627 | .334; 406/656 | .917; 0/0 | .109; 516/694 |

The full evaluator shows mixed p50 results and large MLX p95 regressions on core. The current MLX
models therefore remain opt-in Experimental choices; GGUF remains the default.

## Validation commands

```sh
swift test -c release --package-path Packages/AutocompleteCore
swift test -c release --package-path Packages/TokenProfiles
swift test -c release --package-path Packages/ConstrainedGeneration
swift test -c release --package-path Packages/KeyTypeBench
swift test -c release --package-path Packages/ModelManagement
swift test -c release --package-path Packages/MLXProfileBuilder
swift test -c release --package-path Packages/MLXModelRuntime

KEYTYPE_MLX_08B_MODEL_DIR=".../Qwen3.5-0.8B-MLX-6bit" \
KEYTYPE_MLX_2B_MODEL_DIR=".../Qwen3.5-2B-4bit" \
KEYTYPE_MLX_4B_MODEL_DIR=".../Qwen3.5-4B-MLX-4bit" \
swift test -c release --package-path Packages/ModelManagement \
  --filter MLXModelPreflightTests/testAllPinnedBundlesPassLivePreflight

Scripts/xcodebuild-keytype.sh -workspace KeyType.xcworkspace -scheme KeyType \
  -configuration Release -destination 'platform=macOS' CODE_SIGNING_ALLOWED=NO build
```

Runtime benchmarks use `testWarmAnchoredLatencyBenchmark` with the corresponding MLX/GGUF
environment variables. Strategy matrices use `KEYTYPE_MLX_RUN_MATRIX=1` and
`KEYTYPE_MLX_MATRIX_ITERATIONS=30`. Quality runs use the Release `KeyTypeBench` executable and
write the local raw evidence under
`KeyTypeBench-20260603/Results/native-mlx-pr1-20260818/`.

The synthetic positive-capability batching proof is:

```sh
swift test -c release --package-path Packages/MLXModelRuntime \
  --filter MLXModelRuntimeTests/testDeviceBatchingUsesOneForwardPerFrontierDepthForKVOnlyModel
```

It requires two batch hits, four packed rows, three forwards, zero fallbacks, and exact reference
parity.

## Limits

- No energy measurement was captured.
- The runtime microbenchmark is not keyboard-event-to-overlay latency.
- The quality datasets do not turn post-trained MLX conversions into Base checkpoints.
- The current hybrid Qwen cache never takes the packed-row device-batch path.
- Raw-top ties may require full-vocabulary materialization.
- MTP remains out of scope.
