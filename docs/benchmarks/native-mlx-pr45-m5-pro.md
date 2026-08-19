# Native MLX runtime acceptance report

Date: 2026-08-19
Measured code source: `6fc80f0cc69289709510346c91561ebc3c572cdf`
Machine: MacBook Pro (Mac17,9, Apple M5 Pro, 24 GB)

## Product summary

This change adds an opt-in, Experimental native MLX backend for Apple silicon. It ships three
pinned Qwen3.5 bundles, keeps GGUF as the default backend, and preserves the existing completion
policy and visible output. Production uses the safe resident-cache path; experimental selective
logit and packed-batch strategies remain available to benchmarks but are not enabled by the app.

The runtime chooses the safest supported path at each step:

```mermaid
flowchart LR
    A[Anchor prefill] --> B{Reference replay?}
    B -- Yes --> C[Replay branch]
    B -- No --> D{Cache supports exact packing?}
    D -- Yes --> E[Packed device batch]
    D -- No --> F[Incremental one-token decode]
    E --> G{Bounded logits provably exact?}
    F --> G
    G -- Yes --> H[Transfer bounded logits]
    G -- No --> I[Materialize full vocabulary]
    C --> I
    H --> J[Constrained completion]
    I --> J
```

MTP and model replacement are outside this change. The broader model search found no safer
replacement for the pinned catalog; its receipts are in
`docs/benchmarks/native-mlx-model-search-results.md`.

## Reproducibility

All measurements used Release builds on macOS 27.0 (26A5406e), Xcode 27.0 (27A5209h), Apple
Swift 6.4, and arm64. Dependencies were `mlx-swift` 0.31.6 at
`0bb916c67f4b9e5c682cbe02a42c701c93ab5021` and `mlx-swift-lm` 3.31.4 at
`bd4b7434e6bdb588c7ef55706ff8904cb7fd4c57`. The tracked dependency lock digest was
`808246a26a61efb971102855f057ecae3d1e02d0f4f34a1f9ca341946d71f3d6`.

Production decoding used `topK=64`, `topP=0.95`, `temperature=0.8`, branch width 2, the
resident incremental frontier, and full-vocabulary logits. The tokenizer/profile digest was
`26b3789c732204d46b8c7e6e4b8f9f0f`. JSON receipts additionally bind model revision and hash,
dataset digest, runtime options, prewarm state, dependency revision, and toolchain.

| Model | Pinned MLX revision | Weight SHA-256 |
| --- | --- | --- |
| Qwen3.5 0.8B 6-bit | `779b383518183ae3af13b26a5cdc829a26f7c937` | `24e8db49de3a266ff8d3a0aa7277244c44982ad9f78584923500de46b0bfb8fe` |
| Qwen3.5 2B 4-bit | `93760be4f1f69842a46bc13dbdc0f19e291392a3` | `713fe7e5d3c3965f7106b0d0ee17615f7869c23c8d327996df8c1196fbcf07d5` |
| Qwen3.5 4B 4-bit | `32f3e8ecf65426fc3306969496342d504bfa13f3` | `5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db` |

## Backend performance

The matching 200-request benchmark used anchor `The quick brown fox`, eight deterministic
suffixes, and identical percentile conventions. Negative percentages are faster; positive
percentages are slower.

| Model | Backend | Cold load | vs GGUF | First request | vs GGUF | Warm p50 | vs GGUF | Warm p95 | vs GGUF |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B | GGUF | 483.50 ms | — | 25.19 ms | — | 6.20 ms | — | 9.42 ms | — |
| 0.8B | MLX | 1,489.45 ms | +208.1% | 46.66 ms | +85.2% | 6.30 ms | +1.6% | 10.32 ms | +9.6% |
| 2B | GGUF | 723.35 ms | — | 37.86 ms | — | 10.88 ms | — | 12.34 ms | — |
| 2B | MLX | 1,804.84 ms | +149.5% | 127.31 ms | +236.3% | 12.03 ms | +10.6% | 12.98 ms | +5.2% |
| 4B | GGUF | 1,076.04 ms | — | 85.38 ms | — | 24.49 ms | — | 25.89 ms | — |
| 4B | MLX | 2,405.43 ms | +123.5% | 397.96 ms | +366.1% | 18.87 ms | **-23.0%** | 24.72 ms | **-4.5%** |

The defensible headline is **up to 23% faster warm anchored p50**, measured on the 4B bundle.
That is a runtime microbenchmark, not keyboard-event-to-overlay latency. The 0.8B and 2B rows
are slower, and every MLX bundle has a substantially higher cold-load and first-request cost.
Those results are why GGUF remains the default.

## Correctness and runtime behavior

Reference and production modes ran the same complete case and configuration set. Across all
three models, all 3,624 cases matched visible text, ordering, suppression, and argmax exactly.
Every comparison also rejected missing cases, duplicate IDs, incompatible configurations, and
zero overlap.

| Suite | Cases per model | Models | Exact comparisons |
| --- | ---: | ---: | ---: |
| Smoke | 36 | 3 | 108 / 108 |
| Core | 700 | 3 | 2,100 / 2,100 |
| Edge | 300 | 3 | 900 / 900 |
| Policy | 72 | 3 | 216 / 216 |
| Latency | 100 | 3 | 300 / 300 |

The quality scores themselves are unchanged by the runtime. They remain conservative and often
suppress output; this PR makes no claim that MLX changes completion quality.

Synthetic frontier tests reduce decoded branch positions from 20 to 8 at depth 4 (60.0%) and
from 72 to 16 at depth 8 (77.8%). The final counterbalanced live matrices used 30 samples per
variant in five cyclic rounds:

| Model | Strategy | p50 / p95 | vs reference p50 / p95 | Branch positions | Host logits | Full vocab | Batch hits / fallbacks | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.8B | Reference | 47.29 / 67.41 ms | — | 300 | 37,211,550 | 150 | 0 / 0 | oracle |
| 0.8B | Production | 43.46 / 62.23 ms | -8.1% / -7.7% | 240 | 37,211,550 | 150 | 0 / 0 | pass |
| 0.8B | Selective diagnostic | 57.35 / 83.22 ms | +21.3% / +23.5% | 240 | 77,700 | 0 | 0 / 0 | pass |
| 0.8B | Packed diagnostic | 53.67 / 71.38 ms | +13.5% / +5.9% | 240 | 77,700 | 0 | 0 / 60 | fallback pass |
| 0.8B | Warmed diagnostic | 55.87 / 75.90 ms | +18.1% / +12.6% | 240 | 77,700 | 0 | 0 / 60 | fallback pass |
| 2B | Reference | 56.44 / 83.52 ms | — | 300 | 37,211,550 | 150 | 0 / 0 | oracle |
| 2B | Production | 62.69 / 102.48 ms | +11.1% / +22.7% | 240 | 37,211,550 | 150 | 0 / 0 | pass |
| 2B | Selective diagnostic | 66.14 / 87.01 ms | +17.2% / +4.2% | 240 | 69,930 | 0 | 0 / 0 | pass |
| 2B | Packed diagnostic | 63.76 / 91.17 ms | +13.0% / +9.2% | 240 | 69,930 | 0 | 0 / 60 | fallback pass |
| 2B | Warmed diagnostic | 65.71 / 85.96 ms | +16.4% / +2.9% | 240 | 69,930 | 0 | 0 / 60 | fallback pass |
| 4B | Reference | 131.30 / 186.60 ms | — | 300 | 37,211,550 | 150 | 0 / 0 | oracle |
| 4B | Production | 125.00 / 170.89 ms | -4.8% / -8.4% | 240 | 37,211,550 | 150 | 0 / 0 | pass |
| 4B | Selective diagnostic | 146.61 / 197.89 ms | +11.7% / +6.1% | 240 | 69,930 | 0 | 0 / 0 | pass |
| 4B | Packed diagnostic | 142.88 / 188.16 ms | +8.8% / +0.8% | 240 | 69,930 | 0 | 0 / 60 | fallback pass |
| 4B | Warmed diagnostic | 141.32 / 156.16 ms | +7.6% / -16.3% | 240 | 69,930 | 0 | 0 / 60 | fallback pass |

Selective transfer is exact and removes 99.8% of host-transferred logit values, but is not a
consistent latency win. The pinned Qwen KV/Mamba cache declines packed batching and falls back
to incremental decoding: zero hits, 60 safe fallbacks, exact output. Neither diagnostic strategy
is enabled by the app.

## Startup, warmup, and memory

The fresh-process experiment launched 60 independent processes: ten cold and ten prewarmed runs
for each model. `load(prewarm:)` includes warmup, so a lower first-request value does not mean a
lower total startup cost.

| Model | Condition | Load p50 / p95 | Change in load p95 | Ready-to-first p50 / p95 | Change in first p95 | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B | Cold | 1,466.61 / 1,529.18 ms | — | 33.65 / 41.79 ms | — | 847.6 MB |
| 0.8B | Prewarmed | 1,476.59 / 1,504.92 ms | -1.6% | 24.13 / 29.36 ms | **-29.7%** | 847.7 MB |
| 2B | Cold | 1,476.10 / 1,576.42 ms | — | 44.58 / 52.49 ms | — | 1,274.1 MB |
| 2B | Prewarmed | 1,483.06 / 1,647.94 ms | +4.5% | 30.74 / 35.37 ms | **-32.6%** | 1,275.5 MB |
| 4B | Cold | 1,483.23 / 2,000.92 ms | — | 83.69 / 320.57 ms | — | 2,524.0 MB |
| 4B | Prewarmed | 1,542.11 / 2,352.32 ms | +17.6% | 60.14 / 94.41 ms | **-70.5%** | 2,523.9 MB |

Warmup moves work before readiness. It materially improves the next request, especially for 4B,
but increases 2B and 4B load p95 and does not reduce total application startup.

## Progressive presentation and stability

Nine production typing replays cover all model sizes and all slow, normal, and burst pacing.
Across the 3×3 matrix, each pace includes append, healed mid-word, and FIM coverage. Every report
is source-bound and recorded monotonic provisional text, no retraction, final-prefix
compatibility, and cancellable generation.

A clean 30-minute production cancellation soak ran at measured source `6fc80f0c`: 100 reports,
5,407 typing events, and 3,810 cancellations. It recorded no crash,
process error, monotonicity failure, retraction, or final-prefix incompatibility. The soak used
the 4B production evaluator across slow append, normal mid-word, and burst FIM cases; it is a
stability test, not a latency sample.

## Build and test receipt

- All 15 Swift packages built in Release and passed their tests.
- MLXModelRuntime passed 38 tests; 9 live-model tests were intentionally skipped in the package
  suite and exercised separately by live preflight and benchmarks.
- KeyTypeBench passed 35 tests.
- ModelManagement passed 43 tests plus 4 profile-generation tests; 2 optional live tests were
  exercised separately.
- The package suites executed 703 tests: 691 passed and 12 opt-in live or benchmark cases were
  intentionally skipped in the ordinary pass and exercised by the dedicated live runs.
- Live preflight passed for all three pinned bundles using their actual installed paths. An
  earlier run with the catalog ID substituted as the 2B directory name failed as expected and is
  retained as a path-binding diagnostic.
- A clean-checkout Release app build passed with the tracked `Package.resolved` and documented
  `llama.xcframework`.
- The signed application bundle verified as `com.pattonium.KeyType.dev`; app unit tests passed
  81 / 81.
- `git diff --check` passed.

Apple’s signed Xcode Helper now has Device Control access. A clean signed run then passed the
basic launch test and the five-sample launch-performance test. The maintainer stopped the run
during the remaining launch tests, so the full UI suite is incomplete rather than passed. The
separate five-app manual check in TextEdit, Notes, VS Code, Safari, and Chrome is also explicitly
deferred. This report therefore makes no claim that the complete UI suite or those human-observed
overlay, acceptance, focus-switching, relaunch, and transient-load-retry checks have passed.

## Raw commands and evidence

Representative commands:

```sh
# Package gate
swift build -c release --package-path Packages/MLXModelRuntime
swift test -c release --package-path Packages/MLXModelRuntime

# 200-request MLX benchmark
KEYTYPE_MLX_MODEL_DIR="$MODEL" \
KEYTYPE_MLX_RUN_BENCHMARK=1 \
KEYTYPE_MLX_PREWARM=0 \
swift test -c release --package-path Packages/MLXModelRuntime \
  --filter MLXModelRuntimeTests.testWarmAnchoredLatencyBenchmark

# Counterbalanced strategy matrix
KEYTYPE_MLX_MODEL_DIR="$MODEL" \
KEYTYPE_MLX_RUN_MATRIX=1 \
KEYTYPE_MLX_MATRIX_ITERATIONS=30 \
swift test -c release --package-path Packages/MLXModelRuntime \
  --filter MLXModelRuntimeTests.testStrategyMatrixBenchmark
```

Local source-bound receipts are under `.build/validation/final-6fc80f0c/`: package and app logs,
clean-checkout build, preflight, strict differential reports, serial 200-request benchmarks,
counterbalanced matrices, repeated and fresh-process load reports, typing replay, and the clean
30-minute soak. The committed report records their exact results; generated build products and
multi-gigabyte raw logs are intentionally not committed.
