# Native MLX runtime acceptance report

Date: 2026-08-19
Measured code source: `192af525f736597f1a4cfe9b5d0ec8eec997c2fb`
PR #1 status: **draft; not merge-ready**

This report records the final-source measurements currently available. The edit is
documentation-only and is made after the measured source commit; the report itself is
therefore not part of `192af525`. Any published final SHA must rerun or explicitly rebind the
source-bound gates after this documentation change.

The product contract is intentionally conservative:

- GGUF remains the default backend.
- MLX is opt-in and labeled Experimental.
- The three pinned Qwen MLX bundles are unchanged.
- Production MLX uses `incremental+full`.
- Selective logits and packed batching are diagnostic strategies, not shipping-performance
  promises.
- MTP and model replacement remain out of scope.

## Measured headline

The honest warm benchmark claim is **up to 10% faster warm anchored p50** for the 4B MLX
bundle only. The 0.8B result is slower, and the 2B result is slightly slower. This is an
anchored runtime benchmark, not end-to-end keyboard-event-to-overlay latency.

## Provenance

All measurements below used Release builds on one MacBook Pro (Mac17,9, Apple M5 Pro, 24 GB)
running macOS 27.0 (26A5406e), Xcode 27.0 (27A5209h), Apple Swift 6.4, and arm64. Dependencies
were `mlx-swift` 0.31.6 (`0bb916c67f4b9e5c682cbe02a42c701c93ab5021`) and
`mlx-swift-lm` 3.31.4 (`bd4b7434e6bdb588c7ef55706ff8904cb7fd4c57`). The dependency lock digest
was `808246a26a61efb971102855f057ecae3d1e02d0f4f34a1f9ca341946d71f3d6`.

Production decoding was `topK=64`, `topP=0.95`, `temperature=0.8`, branch width 2, and
`incremental+full`. The tokenizer/profile digest was `26b3789c732204d46b8c7e6e4b8f9f0f`.
Source-bound JSON reports also record the model revision, artifact SHA, dataset digest, runtime
options, prewarm state, and toolchain.

| Model | Pinned MLX revision | Weight SHA-256 |
| --- | --- | --- |
| Qwen3.5 0.8B 6-bit | `779b383518183ae3af13b26a5cdc829a26f7c937` | `24e8db49de3a266ff8d3a0aa7277244c44982ad9f78584923500de46b0bfb8fe` |
| Qwen3.5 2B 4-bit | `93760be4f1f69842a46bc13dbdc0f19e291392a3` | `713fe7e5d3c3965f7106b0d0ee17615f7869c23c8d327996df8c1196fbcf07d5` |
| Qwen3.5 4B 4-bit | `32f3e8ecf65426fc3306969496342d504bfa13f3` | `5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db` |

## Acceptance scoreboard

| Area | Current evidence | Status |
| --- | --- | --- |
| Numerical parity | All final-source reference/production differential reports and strategy matrices matched visible output and ordering. | **Pass** |
| Incremental frontier | Synthetic depth 4 reduces branch positions 20 to 8 (60.0%); depth 8 reduces 72 to 16 (77.8%). | **Pass** |
| Selective logits | Exact parity; 99.1–99.8% fewer host-transferred values. It is not a consistent latency win, so it remains diagnostic. | **Pass with limitation** |
| Packed batching | Qwen matrices recorded 0 hits and 60 safe fallbacks per variant run; output parity held through fallback. | **Safe fallback; target deferred** |
| Warm-up | 4B ready-to-first-request p95 fell from 304.062 ms cold to 63.402 ms prewarmed (79.1%). Total startup is reported separately. | **Pass for ready-to-request** |
| Progressive presentation | Slow, normal, and burst replay preserved monotonic provisional output and final-prefix compatibility. | **Replay pass; UI blocked** |
| Stability | A 30m25s cancellation soak completed 144 reports and 7,728 events without a failed invariant or process error. The documentation edit added a `+dirty` receipt after report 52, so a clean final-SHA soak remains required. | **Preliminary pass; final clean run pending** |
| App/UI boundary | Final app unit tests passed; the UI runner did not start because Developer Mode/debug permission was unavailable. Manual overlay QA still needs Accessibility/Input Monitoring confirmation. | **Blocked** |

## 200-request anchored benchmark

Anchor: `The quick brown fox`; eight deterministic suffixes; 200 requests per row; milliseconds.

| Model | Backend | Cold load | First visible | Warm p50 | Warm p90 | Warm p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B | GGUF | 474.03 | 26.21 | 5.45 | 5.93 | 6.14 |
| 0.8B | MLX | 2,005.39 | 157.41 | 9.53 | 10.87 | 11.04 |
| 2B | GGUF | 626.84 | 36.52 | 8.01 | 8.42 | 8.59 |
| 2B | MLX | 1,452.91 | 51.75 | 8.29 | 8.85 | 9.00 |
| 4B | GGUF | 915.39 | 61.96 | 16.19 | 17.04 | 17.36 |
| 4B | MLX | 1,806.72 | 262.68 | 14.55 | 15.44 | 15.62 |

The 4B warm p50 is 10.1% lower with MLX. The 0.8B and 2B MLX warm p50 values are higher
than GGUF by 74.9% and 3.5%, respectively. MLX cold-load and first-visible costs are higher
for all three sizes; GGUF therefore remains the default.

## Counterbalanced strategy matrices

Each matrix used 30 iterations, five cyclic schedule rounds, interleaved load/run/shutdown
blocks, and exact output comparison. Branch is decoded branch-token positions; logits is host
materialization; full is full-vocabulary materialization.

| Model | Variant | p50 / p95 ms | Branch | Logits | Full | Hits / fallbacks | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0.8B | Reference | 36.21 / 54.33 | 300 | 37,211,550 | 150 | 0 / 0 | oracle |
| 0.8B | Incremental | 34.38 / 51.86 | 240 | 37,211,550 | 150 | 0 / 0 | pass |
| 0.8B | Selective | 45.75 / 63.17 | 240 | 77,700 | 0 | 0 / 0 | pass |
| 0.8B | Batching | 46.17 / 64.40 | 240 | 77,700 | 0 | 0 / 60 | fallback pass |
| 0.8B | Warmed | 45.86 / 51.56 | 240 | 77,700 | 0 | 0 / 60 | fallback pass |
| 2B | Reference | 46.69 / 70.15 | 300 | 37,211,550 | 150 | 0 / 0 | oracle |
| 2B | Incremental | 44.56 / 69.02 | 240 | 37,211,550 | 150 | 0 / 0 | pass |
| 2B | Selective | 54.05 / 77.23 | 240 | 69,930 | 0 | 0 / 0 | pass |
| 2B | Batching | 54.51 / 80.22 | 240 | 69,930 | 0 | 0 / 60 | fallback pass |
| 2B | Warmed | 54.38 / 58.62 | 240 | 69,930 | 0 | 0 / 60 | fallback pass |
| 4B | Reference | 86.57 / 128.10 | 300 | 37,211,550 | 150 | 0 / 0 | oracle |
| 4B | Incremental | 81.32 / 128.89 | 240 | 37,211,550 | 150 | 0 / 0 | pass |
| 4B | Selective | 91.33 / 133.33 | 240 | 69,930 | 0 | 0 / 0 | pass |
| 4B | Batching | 90.95 / 139.24 | 240 | 69,930 | 0 | 0 / 60 | fallback pass |
| 4B | Warmed | 90.92 / 94.05 | 240 | 69,930 | 0 | 0 / 60 | fallback pass |

The hybrid Qwen KV/Mamba layout is not a valid packed-row path in this implementation. The
fallback is exact and recorded; no batching speedup is claimed.

## Final-source KeyTypeBench differential suites

For each of the three models, reference and production (`incremental+full`) ran the same complete
case/configuration set. All 15 differential reports passed with no missing cases, duplicate IDs,
configuration mismatches, or visible-output differences:

| Suite | Cases per model | Models | Reports |
| --- | ---: | ---: | ---: |
| Smoke | 36 | 3 | 3/3 pass |
| Core | 700 | 3 | 3/3 pass |
| Edge | 300 | 3 | 3/3 pass |
| Policy | 72 | 3 | 3/3 pass |
| Latency | 100 | 3 | 3/3 pass |

The raw reports are under `KeyTypeBench-20260603/Results/final-192af525/`.

## Load, prewarm, and memory cycles

Each condition used 10 repeated load/shutdown cycles. `load(prewarm:)` includes warm-up in its
load timing, so these numbers do not claim that total startup became shorter.

| Model | Condition | Load p95 ms | Ready-to-first p95 ms | Shutdown p95 ms | Peak RSS MB |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.8B | Cold | 4,917.418 | 196.415 | 0.045 | 887.3 |
| 0.8B | Prewarmed | 1,566.081 | 29.406 | 0.028 | 886.2 |
| 2B | Cold | 1,444.978 | 44.181 | 0.032 | 1,318.6 |
| 2B | Prewarmed | 1,453.285 | 36.082 | 0.040 | 1,322.2 |
| 4B | Cold | 1,741.111 | 304.062 | 0.110 | 2,569.9 |
| 4B | Prewarmed | 1,511.400 | 63.402 | 0.054 | 2,575.3 |

## Production typing replay

The final-source 4B replay used `incremental+full` and exercised append, healed mid-word, and
FIM cases. Every report had monotonic provisional output, no retraction, and final-prefix
compatibility.

| Pace / case | Events | Cancellations | Event-to-first-visible p50 / p95 ms |
| --- | ---: | ---: | ---: |
| Slow append, `docs-overview-email-append-001` | 94 | 2 | 181.744 / 238.976 |
| Normal healed mid-word, `docs-prompt-midword-001` | 45 | 44 | 335.706 / 335.706 |
| Burst FIM, `docs-prompt-fim-001` | 22 | 21 | 0 / 0 |

Burst FIM produced no eligible visible candidate in this replay; zero latency is therefore not
a performance claim.

## Cancellation soak

The production 4B evaluator ran 48 complete slow-append, normal-mid-word, and burst-FIM cycles
for 30 minutes 25 seconds:

- 144 JSON reports and 7,728 typing events;
- 3,581 cancelled generations and 4,147 completed generations;
- zero monotonicity, retraction, or final-prefix-compatibility failures;
- no replay process failure or invalid report.

The first 52 reports identify clean source `192af525`; the remaining 92 identify
`192af525+dirty` because this documentation-only report edit was made while the same compiled
binary continued running. The runtime code did not change, but this split means the run is not the
required final clean-SHA publication soak. That run must happen after the UI/manual gate and final
documentation commit are settled.

## Build and test evidence

- All 15 Swift packages built and passed their Release suites. The recorded counts include
  MLXModelRuntime 38 tests with 9 expected live/configuration skips, ModelManagement plus
  MLXModelProfileGeneration 43 + 4 tests with 2 expected live skips, and ModelRuntime 23 tests
  with 1 expected benchmark skip. Other package counts are recorded in the final package logs.
- Final-source live preflight passed for all three pinned MLX bundles in 7.557 seconds.
- A clean-checkout Release app build passed (`** BUILD SUCCEEDED **`) using the tracked workspace
  `Package.resolved` and the documented external `llama.xcframework`.
- Final app unit tests passed 81/81. The UI test runner was killed before bootstrap, so the app
  test gate is not a pass. A signed UI rerun also lacked a local Mac Development certificate.
- `git diff --check` was clean before this documentation-only edit.

## Manual QA and remaining blockers

The following have not been falsely marked complete:

- Developer Mode/debug permission is required for the UI runner to start.
- Accessibility and Input Monitoring confirmation is required for real overlay verification.
- Manual checks in TextEdit, Notes, VS Code, Safari, and Chrome remain open: overlay appearance,
  exact Tab acceptance, type-through, cancellation, focus/application switching, model selection,
  relaunch, and transient-load retry.
- The preliminary 30-minute cancellation soak passed, but its receipt became `+dirty` after this
  documentation-only edit; a clean final-SHA soak remains required.
- A final source commit containing this report must be followed by the complete final gate, then
  PR publication and fresh review. PR #1 must remain draft until those gates pass.

## Evidence locations

Source-bound evidence is under `.build/validation/final-192af525/`, including the 200-request
benchmarks, counterbalanced matrices, preflight log, clean app build, package logs, app-test logs,
load-cycle JSON, typing replay JSON, and the completed preliminary `soak-30m/` directory. Model-search and
catalog decisions are consolidated in `docs/benchmarks/native-mlx-model-search-results.md`.
