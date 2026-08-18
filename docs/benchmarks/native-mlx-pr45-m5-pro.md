# Native MLX runtime acceptance report

Date: 2026-08-18

Final source under review: `720a4ab0b76f`

PR status: **draft**. This report is intentionally not a merge recommendation. The code is
correctness-safe and the conservative production path is in place, but the full performance target
is not met. The final local stack has not been pushed to the existing PR, which remains draft and
has not been sent for a fresh Codex review.

The product contract is unchanged:

- GGUF is the default backend.
- MLX is opt-in and remains Experimental.
- The three pinned Qwen MLX bundles below are unchanged.
- Production MLX uses `incremental+full`.
- MTP is absent and out of scope.
- Unknown or incompatible cache layouts fall back to the sequential path.

## What is implemented

```text
request
  -> validate model/profile/token IDs
  -> reuse prepared model and resident anchor/frontier
  -> decode only the new branch token
  -> bounded device-side logit selection
  -> [Qwen hybrid cache: safe fallback]
  -> exact host ordering and normalized presentation
```

The implementation also adds cancellable bounded warm-up, validation receipts, shared onboarding
and controller preparation, source-bound KeyTypeBench reports, counterbalanced strategy matrices,
load-cycle measurement, production typing replay, and transactional frontier publication.

## Provenance

All measurements were Release builds on one machine:

| Field | Value |
| --- | --- |
| Machine | MacBook Pro (Mac17,9), Apple M5 Pro, 24 GB unified memory |
| OS | macOS 27.0 (26A5406e) |
| Toolchain | Xcode 27.0 (27A5209h), Apple Swift 6.4 |
| MLX package | `mlx-swift` exact 0.31.6, revision `0bb916c67f4b9e5c682cbe02a42c701c93ab5021` |
| MLX language package | `mlx-swift-lm` exact 3.31.4, revision `bd4b7434e6bdb588c7ef55706ff8904cb7fd4c57` |
| Dependency lock | `808246a26a61efb971102855f057ecae3d1e02d0f4f34a1f9ca341946d71f3d6` |
| Production/default runtime | `incremental+full`; topK 64; topP 0.95; temperature 0.8; branch width 2 |
| Matrix overrides | `reference+full`, `incremental+full`, `incremental+selective`, `batched+selective`, and warmed `batched+selective` |
| Benchmark seed | `0x4D4C585F323030` for the 200-request anchored run |
| MLX tokenizer | 248,077 entries; tokenizer/ACPF digest `26b3789c732204d46b8c7e6e4b8f9f0f` |

The final replay, load-cycle, and soak JSON reports embed `720a4ab0b76f` and the model metadata.
The 200-request runs, matrices, and live p95 gates were also run after checking out that clean code
commit and leaving the JJ working copy empty. Those XCTest reporters do not embed a source field;
the binding therefore comes from the invocation context, and their exact printed outputs are
included in the final command transcript below.

### Pinned model bundles

| Model | MLX repository | Revision | Weight SHA-256 |
| --- | --- | --- | --- |
| 0.8B, 6-bit | `mlx-community/Qwen3.5-0.8B-6bit` | `779b383518183ae3af13b26a5cdc829a26f7c937` | `24e8db49de3a266ff8d3a0aa7277244c44982ad9f78584923500de46b0bfb8fe` |
| 2B, 4-bit | `mlx-community/Qwen3.5-2B-MLX-4bit` | `93760be4f1f69842a46bc13dbdc0f19e291392a3` | `713fe7e5d3c3965f7106b0d0ee17615f7869c23c8d327996df8c1196fbcf07d5` |
| 4B, 4-bit | `mlx-community/Qwen3.5-4B-MLX-4bit` | `32f3e8ecf65426fc3306969496342d504bfa13f3` | `5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db` |

These are pinned `mlx-community` conversions of post-trained Qwen checkpoints, not Qwen-published
Base MLX bundles. The catalog was not changed to improve a benchmark result.

## Hard acceptance scoreboard

| Gate | Evidence | Result |
| --- | --- | --- |
| Numerical parity | Reference, incremental, selective, and safe-fallback matrix outputs matched on the measured workloads; current KeyTypeBench unit tests passed, but the full final-source smoke/core/edge/policy/latency suites were not rerun | **Incomplete** |
| Incremental frontier | Synthetic depth 4: 20 to 8 branch positions (60.0% fewer); depth 8: 72 to 16 (77.8% fewer). Live p95 improved for all three bundles | **Pass** |
| Selective logits | 99.79–99.81% fewer host values and zero full-vocabulary fallbacks, but p95 regressed 19.2% / 12.8% / 5.3% | **Fail: latency** |
| Hybrid batching | Ordinary Qwen matrices recorded 0 hits and 60 fallbacks for every size; packed controls changed output | **Fail; deferred** |
| Warm-up | Final source-bound 4B load cycle improved first-request p95 from 63.21 ms to 46.54 ms (26.4%, below the required 30%) | **Fail** |
| Progressive presentation | Slow, normal, burst replay and 573-report soak preserved monotonicity, final-prefix compatibility, and cancellation safety | **Pass in replay; UI boundary blocked** |
| Stability | 30-minute production evaluator soak completed without a crash or invalid report | **Pass for evaluator soak** |
| Real overlay/manual QA | UI runner was stopped by Gatekeeper/TCC DeveloperTool rejection; menu-bar-only overlay was not observable through the available desktop automation | **Blocked** |

Any failed hard gate keeps the PR in draft.

## 200-request anchored benchmark

Anchor: `The quick brown fox`; eight deterministic suffixes; 200 warm requests; same request shape
and percentile method for GGUF and MLX. Times are milliseconds.

| Model | Backend | Cold load | First visible | Warm p50 | Warm p90 | Warm p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B | GGUF | 339.66 | 26.87 | 4.86 | 5.03 | 5.11 |
| 0.8B | MLX | 1,218.98 | 32.15 | 5.18 | 5.35 | 5.43 |
| 2B | GGUF | 514.99 | 32.09 | 7.27 | 7.38 | 7.44 |
| 2B | MLX | 1,237.08 | 36.08 | 6.77 | 6.95 | 7.07 |
| 4B | GGUF | 680.94 | 55.32 | 14.75 | 14.96 | 15.16 |
| 4B | MLX | 1,314.29 | 116.37 | 12.63 | 13.26 | 13.41 |

MLX warm p50 is lower for 2B and 4B but 6.6% higher for 0.8B. MLX load and first-visible costs are
higher for every size. This is not keyboard-event-to-overlay latency and does not justify changing
the GGUF default. The MLX/GGUF pairs were not run in a counterbalanced backend order, so small
cross-backend differences may include run-order drift.

## Counterbalanced strategy matrices

Each matrix used 30 iterations with a deterministic five-round cyclic schedule. Variants were
interleaved and each occupied each schedule position once per cycle. `branch` is decoded branch
token positions; `logits` is host-materialized values; `full` is full-vocabulary materializations.

| Model | Variant | p50 ms | p95 ms | First ms | Branch | Logits | Full | Batch hits/fallbacks | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.8B | Reference | 31.60 | 47.95 | 10.96 | 300 | 37,211,550 | 150 | 0 / 0 | oracle |
| 0.8B | Incremental | 30.31 | 45.44 | 10.86 | 240 | 37,211,550 | 150 | 0 / 0 | pass |
| 0.8B | Selective | 40.24 | 57.15 | 14.92 | 240 | 77,700 | 0 | 0 / 0 | pass |
| 0.8B | Batched | 40.36 | 57.84 | 14.92 | 240 | 77,700 | 0 | 0 / 60 | pass via fallback |
| 0.8B | Warmed | 40.34 | 45.41 | 14.94 | 240 | 77,700 | 0 | 0 / 60 | pass via fallback |
| 2B | Reference | 41.35 | 61.31 | 14.43 | 300 | 37,211,550 | 150 | 0 / 0 | oracle |
| 2B | Incremental | 39.19 | 61.08 | 14.13 | 240 | 37,211,550 | 150 | 0 / 0 | pass |
| 2B | Selective | 48.12 | 69.14 | 18.09 | 240 | 69,930 | 0 | 0 / 0 | pass |
| 2B | Batched | 48.40 | 68.32 | 18.22 | 240 | 69,930 | 0 | 0 / 60 | pass via fallback |
| 2B | Warmed | 48.12 | 55.44 | 18.25 | 240 | 69,930 | 0 | 0 / 60 | pass via fallback |
| 4B | Reference | 77.68 | 108.71 | 26.43 | 300 | 37,211,550 | 150 | 0 / 0 | oracle |
| 4B | Incremental | 73.96 | 108.11 | 26.24 | 240 | 37,211,550 | 150 | 0 / 0 | pass |
| 4B | Selective | 81.71 | 114.42 | 28.66 | 240 | 69,930 | 0 | 0 / 0 | pass |
| 4B | Batched | 81.71 | 114.84 | 28.73 | 240 | 69,930 | 0 | 0 / 60 | pass via fallback |
| 4B | Warmed | 81.55 | 92.58 | 28.69 | 240 | 69,930 | 0 | 0 / 60 | pass via fallback |

### Live incremental p95 gate

| Model | Reference p95 | Incremental p95 | Change | Required |
| --- | ---: | ---: | ---: | --- |
| 0.8B | 74.37 ms | 61.20 ms | -17.71% | <= 3% regression |
| 2B | 94.45 ms | 80.02 ms | -15.28% | <= 3% regression |
| 4B | 173.72 ms | 140.72 ms | -19.00% | <= 3% regression |

The synthetic frontier workload proves the planned reduction at depths 4 and 8. The installed
Qwen bundles are hybrid KV/Mamba models, so their packed-row path is deliberately not counted as a
success merely because the safe fallback remains exact.

The dedicated p95 gate used 20 samples per strategy, so its tail estimate is weaker than the
30-sample counterbalanced matrix. It also ran the reference block before the incremental block.
Treat it as supporting evidence alongside the counterbalanced matrix, not a standalone latency
claim.

## Cold load, warm-up, and repeated shutdown

Source-bound 4B load-cycle reports used ten fresh load/shutdown iterations per condition:

| Condition | Load p50 | Load p95 | First request p50 | First request p95 | Shutdown p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold | 1,214.13 ms | 1,344.94 ms | 51.45 ms | 63.21 ms | 0.025 ms |
| Prewarmed | 1,238.97 ms | 1,258.30 ms | 38.53 ms | 46.54 ms | 0.025 ms |

The source-bound result is a 26.4% first-request p95 reduction, below the 30% gate. Peak resident
memory was 2,572.58 MB cold and 2,569.59 MB prewarmed. Ten within-process cycles are useful for
detecting growth and shutdown failures, but they are not a substitute for ten independent cold
boots.

## Production typing replay and soak

All final replay reports are schema 3 and identify source `720a4ab0b76f`, the 0.8B pinned bundle,
the model hash, tokenizer digest, decoder settings, toolchain, and dataset digest.

| Pace/case | Events | Cancelled | Event-to-first-visible p50/p95 | Invariants |
| --- | ---: | ---: | ---: | --- |
| Slow append, `docs-overview-email-append-001` | 94 | 0 | 95.20 / 159.98 ms | monotonic, no retraction, final-prefix: pass |
| Normal healed mid-word, `docs-prompt-midword-001` | 45 | 0 | 32.05 / 74.67 ms | monotonic, no retraction, final-prefix: pass |
| Burst FIM, `docs-prompt-fim-001` | 22 | 19 | 0 / 0 ms | monotonic, no retraction, final-prefix: pass |

The final 30-minute evaluator soak is in `.build/validation/soak-30m-720a4ab0/`:

- 573 source-bound reports, 30,751 typing events, and 29,794 cancellations.
- 191 reports each for append, healed mid-word, and FIM cases, all using burst pacing in the soak.
- Every report had `allProvisionalMonotonic=true`, `allNoRetraction=true`, and
  `allFinalPrefixCompatible=true`.
- No crash, nonzero replay exit, stale final-prefix resurrection, or invalid JSON was observed.

This is a production evaluator/cancellation soak, not proof that a real overlay appeared on screen.

## Build and test evidence

Release builds and tests passed for all 15 Swift packages on the pre-final validation stack. The
only later package change was the replay-compatibility metric in KeyTypeBench; that package was
rerun on `720a4ab0b76f` and passed 35/35. MLXModelRuntime was also rerun on the final source and
passed 37/37 with nine expected live/benchmark skips. The baseline package test totals were:

```text
AppCompatibility 36   AutocompleteCore 89   CompletionUI 57
ConstrainedGeneration 141   KeyTypeBench 35   MLXModelRuntime 37 (9 expected live skips)
MLXProfileBuilder 3   MacContextCapture 98   ModelManagement 43 + 4 (2 live skips)
ModelRuntime 23 (1 live skip)   Personalization 24   ProfileBuilder 5
Prompting 17   TextInsertion 23   TokenProfiles 71
```

Total: 706 package tests, with twelve expected live/benchmark skips noted above.

The full app Release build and three-bundle live preflight were rerun against the final source and
passed; their exact commands and outcomes are included below. The app Release suite passed 80/80 on the
immediately preceding lifecycle revision; the final-source rerun launched the host app but never
started an XCTest worker and was stopped after more than five minutes. That failed attempt is not
counted as final-source test evidence. `git diff --check` was clean before this documentation-only
update.

The UI runner could not reach a test: Gatekeeper/TCC rejected the DeveloperTool/XCTest runner
before test execution. Disabling signing changes Apple's XCTRunner and was not used as a fake pass.
Manual TextEdit/browser/editor overlay QA is consequently still open; the menu-bar-only app did not
expose a verifiable overlay through the available desktop automation.

## Historical quality evidence (not a current gate)

The following results are retained from the earlier full KeyTypeBench run under
`KeyTypeBench-20260603/Results/native-mlx-pr1-20260818/`. They were produced before the final
source-bound replay changes and are not a current user-quality claim. The 15 old differential
reports had 3,624/3,624 measured runtime rows matching, but the post-trained MLX conversions and
GGUF Base models have different provenance.

The required final-source smoke, core, edge, policy, and latency suite rerun remains incomplete and
is a merge blocker. Passing the 35 current KeyTypeBench unit tests does not replace those model
evaluations.

| Model/backend | Smoke utility | Core utility | Edge utility | Latency utility |
| --- | ---: | ---: | ---: | ---: |
| 0.8B MLX | .397 | .171 | .293 | .086 |
| 0.8B GGUF | .369 | .172 | .315 | .087 |
| 2B MLX | .369 | .169 | .289 | .086 |
| 2B GGUF | .369 | .200 | .334 | .135 |
| 4B MLX | .386 | .201 | .311 | .150 |
| 4B GGUF | .508 | .198 | .334 | .109 |

These numbers are useful for follow-up model investigation, not for deciding that MLX is better.
GGUF remains the safe default.

## Packed-batching diagnostic shortlist

The exact packed-cache gate failed on every tested control. The row-1 output changed even in a
pure-KV control; reversing row order did not restore parity, while duplicate-token rows were exact.
The Qwen output shape was the expected `[2, 1, 151936]`. No replacement is authorized by this
report.

| Diagnostic model | Format | Measured packed result | Decision |
| --- | --- | --- | --- |
| `Qwen2.5-0.5B-4bit@8b4323d` | MLX 4-bit | 2 hits, 0 fallbacks; parity fail | Reject |
| `Qwen2.5-3B-4bit@76ae310` | MLX 4-bit | 2 hits, 0 fallbacks; parity fail | Reject |
| `SmolLM-1.7B-4bit@c68751f` | MLX 4-bit | 2 hits, 0 fallbacks; parity fail | Reject |
| `Qwen2.5-0.5B-bf16@ef6b695` | MLX BF16 | top-set mismatch; packed parity fail | Reject |

These were short controls from the earlier diagnostic session, not catalog candidates. Their raw
terminal logs were not retained, so they are a follow-up shortlist rather than final acceptance
evidence. If the batching gate remains a requirement, the next step is to rerun this shortlist with
source-bound reports and obtain Ezra's explicit choice before changing model choice, quantization,
or provenance.

## Reproduction and evidence locations

The main commands are documented in `docs/07-performance.md`. Source-bound JSON evidence is under
`.build/validation/`, including:

- `load-cycle-4b-{cold,prewarm}-720a4ab0.json`;
- `typing-{slow,normal,burst-fim}-720a4ab0.json`;
- `soak-30m-720a4ab0/report-*.json`;
- final package, app build, app test, and KeyTypeBench logs from the preceding validation stage.

The final 200-request, matrix, and live-p95 commands printed their exact results to the validation
transcript and are reproduced in this report. Similarly named older `.build/validation/*.log`
files are historical and must not be mistaken for the `720a4ab0b76f` rows above.

### Final command transcript

Every performance command below ran in Release from an empty JJ working copy whose parent was
`720a4ab0b76f`. The later package, preflight, and app-build checks used the same source parent with
only this report modified.

| Size | MLX directory | GGUF file |
| --- | --- | --- |
| 0.8B | `$HOME/Library/Application Support/KeyType/Models/MLX/Qwen3.5-0.8B-6bit` | `$HOME/Library/Application Support/KeyType/Models/Qwen3.5-0.8B-Base.i1-Q6_K.gguf` |
| 2B | `$HOME/Library/Application Support/KeyType/Models/MLX/Qwen3.5-2B-4bit` | `$HOME/Library/Application Support/KeyType/Models/Qwen3.5-2B-Base.i1-Q4_K_M.gguf` |
| 4B | `$HOME/Library/Application Support/KeyType/Models/MLX/Qwen3.5-4B-MLX-4bit` | `$HOME/Library/Application Support/KeyType/Models/Qwen3.5-4B-Base.i1-Q4_K_M.gguf` |

```sh
KEYTYPE_MLX_MODEL_DIR="<model-directory>" KEYTYPE_MLX_RUN_BENCHMARK=1 \
  swift test -c release --package-path Packages/MLXModelRuntime \
  --filter MLXModelRuntimeTests/testWarmAnchoredLatencyBenchmark

KEYTYPE_LLAMA_MODEL_PATH="<model.gguf>" KEYTYPE_LLAMA_RUN_BENCHMARK=1 \
  swift test -c release --package-path Packages/ModelRuntime \
  --filter PrefillLatencyBenchmarkTests/testWarmAnchoredLatencyBenchmark
```

```text
0.8B MLX  cold=1218.98 first=32.15 p50=5.18 p90=5.35 p95=5.43
0.8B GGUF cold=339.66  first=26.87 p50=4.86 p90=5.03 p95=5.11
2B MLX    cold=1237.08 first=36.08 p50=6.77 p90=6.95 p95=7.07
2B GGUF   cold=514.99  first=32.09 p50=7.27 p90=7.38 p95=7.44
4B MLX    cold=1314.29 first=116.37 p50=12.63 p90=13.26 p95=13.41
4B GGUF   cold=680.94  first=55.32 p50=14.75 p90=14.96 p95=15.16
```

```sh
KEYTYPE_MLX_MODEL_DIR="<model-directory>" KEYTYPE_MLX_RUN_MATRIX=1 \
  KEYTYPE_MLX_MATRIX_ITERATIONS=30 \
  swift test -c release --package-path Packages/MLXModelRuntime \
  --filter MLXModelRuntimeTests/testStrategyMatrixBenchmark
```

```text
0.8B Reference   31.60|47.95|10.96|150|300|37211550|150|0|0|1631.62|oracle
0.8B Incremental 30.31|45.44|10.86|150|240|37211550|150|0|0|1634.78|pass
0.8B Selective   40.24|57.15|14.92|150|240|77700|0|0|0|1637.83|pass
0.8B Batched     40.36|57.84|14.92|150|240|77700|0|0|60|1640.84|pass
0.8B Warmed      40.34|45.41|14.94|150|240|77700|0|0|60|1628.66|pass
2B Reference     41.35|61.31|14.43|150|300|37211550|150|0|0|2487.66|oracle
2B Incremental   39.19|61.08|14.13|150|240|37211550|150|0|0|2490.77|pass
2B Selective     48.12|69.14|18.09|150|240|69930|0|0|0|2493.89|pass
2B Batched       48.40|68.32|18.22|150|240|69930|0|0|60|2496.95|pass
2B Warmed        48.12|55.44|18.25|150|240|69930|0|0|60|2484.66|pass
4B Reference     77.68|108.71|26.43|150|300|37211550|150|0|0|2673.92|oracle
4B Incremental   73.96|108.11|26.24|150|240|37211550|150|0|0|2673.92|pass
4B Selective     81.71|114.42|28.66|150|240|69930|0|0|0|2673.92|pass
4B Batched       81.71|114.84|28.73|150|240|69930|0|0|60|2677.14|pass
4B Warmed        81.55|92.58|28.69|150|240|69930|0|0|60|2673.92|pass
```

The matrix columns after the variant are p50, p95, first-visible, forward calls, branch positions,
materialized logits, full-vocabulary rows, batch hits, batch fallbacks, peak RSS MB, and parity.

```sh
KEYTYPE_MLX_MODEL_DIR="<model-directory>" KEYTYPE_MLX_RUN_P95_GATE=1 \
  KEYTYPE_MLX_P95_ITERATIONS=20 \
  swift test -c release --package-path Packages/MLXModelRuntime \
  --filter MLXModelRuntimeTests/testLiveIncrementalP95RegressionGate
```

```text
0.8B reference_p95=74.37 incremental_p95=61.20 change=-17.71%
2B   reference_p95=94.45 incremental_p95=80.02 change=-15.28%
4B   reference_p95=173.72 incremental_p95=140.72 change=-19.00%
```

Final package, preflight, and app-build checks:

```sh
swift test -c release --package-path Packages/KeyTypeBench
swift test -c release --package-path Packages/MLXModelRuntime

KEYTYPE_MLX_08B_MODEL_DIR="$HOME/Library/Application Support/KeyType/Models/MLX/Qwen3.5-0.8B-6bit" \
KEYTYPE_MLX_2B_MODEL_DIR="$HOME/Library/Application Support/KeyType/Models/MLX/Qwen3.5-2B-4bit" \
KEYTYPE_MLX_4B_MODEL_DIR="$HOME/Library/Application Support/KeyType/Models/MLX/Qwen3.5-4B-MLX-4bit" \
  swift test -c release --package-path Packages/ModelManagement \
  --filter MLXModelPreflightTests/testAllPinnedBundlesPassLivePreflight

Scripts/xcodebuild-keytype.sh build -project KeyType.xcodeproj -scheme KeyType \
  -configuration Release -destination 'platform=macOS,arch=arm64' \
  CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO
```

```text
KeyTypeBench: 35 tests executed, 0 failures
MLXModelRuntime: 37 tests executed, 9 skipped, 0 failures
Pinned-bundle live preflight: 1 test passed in 6.029 seconds
KeyType Release app: BUILD SUCCEEDED
```

The next merge decision requires a clean warm-up result, an exact-parity batching design or an
explicitly accepted fallback scope, successful UI/manual overlay evidence, and a fresh complete gate
run on the final published SHA. Until then, PR #1 remains draft and no Codex review or GitHub update
is requested.
