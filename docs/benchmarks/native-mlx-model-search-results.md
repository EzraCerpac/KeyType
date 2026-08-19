# Native MLX model search and replacement decision

**Decision:** keep the current three pinned Qwen3.5 bundles unchanged, keep GGUF as the
default backend, and keep MLX production options at `incremental + full`. None of the ten
tested candidates is a safe replacement or unlocks the packed-batching acceptance gate.

No model catalog, runtime, or profile code was changed by this search. The model-search work
is evidence for the PR decision, not a product promotion.

## Evidence boundary

The runs were performed on 2026-08-18/19 with Release builds on Apple silicon, using
`mlx-swift-lm` 3.31.4 at commit
[`bd4b7434e6bdb588c7ef55706ff8904cb7fd4c57`](https://github.com/ml-explore/mlx-swift-lm/tree/bd4b7434e6bdb588c7ef55706ff8904cb7fd4c57).
The KeyTypeBench manifests bind runs to the source commit, macOS/Xcode/Swift toolchain,
dataset digest, decoding configuration, prewarm state, model artifact, tokenizer/profile
identity, and dependency revision. Candidate discovery ran in parallel, so timing is screening
evidence rather than an acceptance-grade cross-model ranking.

The fixed smoke fixture has 24 positive and 12 negative cases. It measures visible continuation
safety: correct inserts, wrong shown results, and required suppressions. A candidate stops when
the production smoke result is clearly unsafe. The older six-candidate search and the newer
four-candidate search used the same production evaluator and suppression policy; the newer
smoke dataset digest is
`d88b012fd09234691122e8626e94825e665478af8883b1b30fe96d4b1961544f`.

## Tested candidates

| Candidate | Immutable MLX revision | Release load/profile | Smoke result | Packed path | FIM contract | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 E2B 4-bit | `a280baf4aece348bd0f561ca43b9d47cc66d8498` | Pass | 1/24 correct; 5.00% precision; 52.78% wrong-show | 0 hits / 10 fallbacks in authoritative 5-run rerun; exact | No native markers | Reject |
| Gemma 4 E4B 4-bit | `1560521ede4c3196854c19b6a77fcc2db8d4e289` | Pass | 1/24 correct; 4.76% precision; 55.56% wrong-show | 0 hits / 60 fallbacks; exact | No native markers | Reject |
| Qwen3 1.7B 4-bit | `3b1b1768f8f8cf8351c712464f906e86c2b8269e` | Pass | No smoke: stopped after packed parity failure | 60 hits; parity failed | Not evaluated | Reject |
| Granite 3B Code Base 4-bit | `f55bfe8cccff2ac0285f3d5ad45ab63495a0896e` | Pass | 1/24 correct; 4.35% precision; 61.11% wrong-show | 60 hits; parity failed | Marker spelling incompatible | Reject |
| StarCoder2 3B 4-bit | `d90b61f0a26e018c1505ea6ed0fdfeca4e649789` | Pass | 1/24 correct; 4.35% precision; 61.11% wrong-show | 60 hits; parity failed | Incompatible spelling; 75/75 FIM cases suppressed | Reject |
| OpenELM 1.1B 4-bit | `f4647eca6da435fc803021b31d34307b6579dd38` | Pass | 0/24 correct; 0% precision; 55.56% wrong-show | 60 hits; parity failed | No native markers | Reject |
| LFM2.5 1.2B Base 4-bit | `62229eff399b76cac591361d5c0706c4598ab44a` | Pass; ACPF 6/6 | 0/24 correct; 24/24 positive wrong-show | Not promoted; hybrid cache | `<|fim_pre|>`, `<|fim_mid|>`, `<|fim_suf|>` | Reject |
| Ministral 3 3B Base 2512 4-bit | `853f50105f14039a2acba1d9d380efdecc674dd4` | Pass; ACPF 6/6 | 1/24 correct; 22/24 positive wrong-show | Not promoted; text-only load | `[PREFIX]`, `[MIDDLE]`, `[SUFFIX]` | Reject |
| SmolLM3 3B Base 4-bit | `cebef1c4f68858eb168f2b32a096a1b6efed40bb` | Pass; ACPF 6/6 | 1/24 correct; 21/24 positive wrong-show | Not promoted; ordinary KV | No native markers | Reject |
| Granite 4.1 3B Base, local 4-bit conversion | source `dacb9cb9157bec98e99b09f285c92a4d58405c96`; converted artifact below | Pass; ACPF 6/6 | 6/24 correct; 17/24 positive wrong-show | Not promoted; ordinary KV | Exact KeyType spelling | Best new lead, still reject |

All five older candidates that reached smoke preserved the secure-field and policy suppression
cases. Qwen3 has no smoke score because its packed result failed exact parity first. The newer
four candidates also preserved all 12 negative suppressions, but their visible positive results
were unsafe. “Correct” therefore means a complete visible candidate accepted by the fixed
production evaluator, not merely a fluent model output.

## Artifact receipts for newer candidates

| Candidate | Artifact/source and immutable identity | Verified bytes and SHA-256 |
| --- | --- | --- |
| LFM2.5 | MLX `62229eff399b76cac591361d5c0706c4598ab44a`; source `LiquidAI/LFM2.5-1.2B-Base` revision `f6a5d174bc3e52bd0df245d69133f9930b4828d8` | `model.safetensors`: 658,540,250; `2146a01147ffb8b926df8c5bc9b7fd07e1edd7b2606c39e8e7da743670af1b50` |
| Ministral 3 | MLX `853f50105f14039a2acba1d9d380efdecc674dd4`; source `mistralai/Ministral-3-3B-Base-2512` revision `6f9c4b12a95b139af68670a6713616b757923735` | `model.safetensors`: 2,769,327,572; `63a086a26e81304295a2fd5fb2f97afd4b1498208648c50c5c08d4fb98019d4c` |
| SmolLM3 | MLX `cebef1c4f68858eb168f2b32a096a1b6efed40bb`; source `HuggingFaceTB/SmolLM3-3B-Base` revision `d78a42f79198603e614095753484a04c10c2b940` | `model.safetensors`: 1,730,051,993; `5e9240fd6f023f0fa986da08d515eb1a44db2e91649902fda9c181d6b153df06` |
| Granite 4.1 source | `ibm-granite/granite-4.1-3b-base` revision `dacb9cb9157bec98e99b09f285c92a4d58405c96` | Shard 1: 4,918,153,128; `6f689cdf8d8bcde2d8ea60eb1d767d56f8dcbdb243cecde92ff9f8836de2645f`; shard 2: 1,887,561,680; `f9e80cae16101f1c6dd83a746056334286d82cf260e5f0020601bd304ec73b7e` |
| Granite 4.1 conversion | Local MLX 4-bit conversion with `mlx-lm` 0.31.3 | `model.safetensors`: 1,914,497,987; `7bd5f93087c1b46c8ab03c33dd6c3e0d8e8cfefd43d99ce1caff64daa8a71446` |

Profile receipts are retained in the raw evidence directories. Newer profile families and
tokenizer digest prefixes were: LFM `lfm2-5-1-v64400` / `79dfc5d71989c18d`, Ministral
`ministral-3-3b-base-2512-4bit-v131072` / `a63dc02b9c8c5502`, SmolLM3
`smollm3-3b-base-4bit-v128256` / `5e467bfcbed3406f`, and Granite 4.1
`granite-4-v100352` / `5275e60770de3a73`.

Gemma artifact receipts were: E2B 3,581,101,896 bytes, SHA-256
`1b75a001977eeadfe0c82eabde23d470530c311b6a8c279a3c2382aafc2a2d5b`, tokenizer digest
`3eb0c2c0dc634897d5247f8a4f3b5fb4`; E4B 5,217,361,182 bytes, SHA-256
`53bf49ec9ab2968a9916123dc60cd6e76ff2b3a06932542f5fd958eb13636504`, same tokenizer digest.

## Runtime and quality findings

The safe incremental path preserved exact output for every tested family. Selective materialization
also preserved exact output and reduced host logit transfer by approximately 99.1%–99.8%, but was
not a consistent latency win. Keep it diagnostic until a separate performance decision is made.

Packed batching produced two classes of result:

- Gemma's rotating/sliding-window cache correctly declined the optimization and fell back to
  incremental decoding. The authoritative E2B capability rerun recorded 0 hits / 10 fallbacks;
  its earlier direct 30-run result is superseded. E4B's row is from a 30-iteration matrix.
- Qwen3, Granite, StarCoder2, and OpenELM entered the packed path but changed outputs versus the
  reference oracle. Their faster timings are invalid because exact parity failed.

The newer candidates exposed no justified adaptation:

- LFM2.5's hybrid `MambaCache`/`KVCacheSimple` structure remains a safe fallback case. Its FIM
  aliases differ from KeyType, but append-mode quality failed before aliases could help.
- Ministral loaded through the pinned text-only path, safely ignoring vision weights, but its
  FIM aliases and append-mode quality both failed the cheap gate.
- SmolLM3 is an ordinary-cache control with no FIM markers and unsafe append results.
- Granite 4.1 is the strongest new lead: official base provenance, ordinary KV, and exact FIM
  spelling. It still showed 17 wrong visible completions in 24 positive cases.

## Recommendation and scope boundary

1. Leave the catalog unchanged. Keep the existing Qwen3.5 artifacts and GGUF default.
2. Keep MLX opt-in with production strategy `incremental + full`; unsupported cache shapes must
   fall back safely. Do not promote selective or packed timing claims.
3. Fix packed-cache correctness before using another model search to justify batching. The tested
   replacements did not provide a valid batching path; this evidence does not generalize beyond
   these candidates.
4. Do not add FIM aliases or model-specific adapters for the rejected candidates. A future alias
   must verify one-token encode/decode identity and visible-output parity first.
5. Do not spend more time on Gemma 4 8-bit/BF16 variants yet. Higher precision would not change
   the demonstrated marker contract or cache capability; any quality claim requires a new
   measurement.

Only Gemma E2B and Qwen3 reached an early 200-request/cold-load screening run. No candidate
reached typing replay, manual QA, or soak. Those expensive gates remain appropriate only after a
candidate passes exact parity, base-continuation quality, tokenizer/profile, and memory gates.

## Deferred screening candidates

The web search also screened but did not test OpenELM-3B BF16, gated Meta Llama 3.2, Qwen3.5
OptiQ, Gemma 3n instruct, EXAONE-4.0-32B, Mellum-4B, Phi-2, Stable Code, and other chat,
gated, oversized, or hybrid-cache artifacts. They remain out of scope because of provenance,
license, size, missing FIM contract, unsupported `model_type`, or base-continuation mismatch.

## Primary sources and raw evidence

- [Gemma 4 E2B MLX revision](https://huggingface.co/mlx-community/gemma-4-e2b-4bit/tree/a280baf4aece348bd0f561ca43b9d47cc66d8498) and [E4B revision](https://huggingface.co/mlx-community/gemma-4-e4b-4bit/tree/1560521ede4c3196854c19b6a77fcc2db8d4e289)
- [Qwen3 MLX revision](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/tree/3b1b1768f8f8cf8351c712464f906e86c2b8269e), [Granite 3B revision](https://huggingface.co/mlx-community/granite-3b-code-base-4bit/tree/f55bfe8cccff2ac0285f3d5ad45ab63495a0896e), [StarCoder2 revision](https://huggingface.co/mlx-community/starcoder2-3b-4bit/tree/d90b61f0a26e018c1505ea6ed0fdfeca4e649789), and [OpenELM revision](https://huggingface.co/mlx-community/OpenELM-1_1B-4bit/tree/f4647eca6da435fc803021b31d34307b6579dd38)
- [LFM2.5 Base MLX revision](https://huggingface.co/mlx-community/LFM2.5-1.2B-Base-4bit/tree/62229eff399b76cac591361d5c0706c4598ab44a), [Ministral 3 revision](https://huggingface.co/mlx-community/Ministral-3-3B-Base-2512-4bit/tree/853f50105f14039a2acba1d9d380efdecc674dd4), and [SmolLM3 revision](https://huggingface.co/mlx-community/SmolLM3-3B-Base-4bit/tree/cebef1c4f68858eb168f2b32a096a1b6efed40bb)
- [Granite 4.1 official Base source](https://huggingface.co/ibm-granite/granite-4.1-3b-base/tree/dacb9cb9157bec98e99b09f285c92a4d58405c96); the similarly named [community bundle](https://huggingface.co/mlx-community/granite-4.1-3b-4bit/tree/b1b476b5a17c46b7d6cd663b4a8ed44b66720aef) is instruct-derived and was not used as base evidence
- [Pinned `mlx-swift-lm` 3.31.4 registry](https://github.com/ml-explore/mlx-swift-lm/blob/bd4b7434e6bdb588c7ef55706ff8904cb7fd4c57/Libraries/MLXLLM/LLMModelFactory.swift)

Raw local receipts remain under `.build/validation/model-search/`, `.build/validation/gemma-search/`,
and `.build/validation/newer-model-search/`.
