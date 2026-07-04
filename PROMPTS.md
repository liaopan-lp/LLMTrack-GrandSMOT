# Prompt Engineering Details

This document catalogues every prompt used across the LLMTrack framework
([arXiv:2601.06550](https://arxiv.org/abs/2601.06550), Appendix 0.H), and
points to where each lives in the codebase. The verbatim strings are kept
in-code so the prompt engineering is auditable; do not duplicate them elsewhere.

## 0.H.1 Prompts for Tracking and Inference

**File:** [`mmdet/datasets/prompts.py`](mmdet/datasets/prompts.py)

For open-world multi-object tracking and online inference, the prompt is
optimized into a concise **unified template** with explicit temporal memory.
The model learns the expected narrative density during instruction tuning, so a
minimalist instruction suffices. To suppress temporal hallucination and
maintain identity coherence across frames, the historical narrative
`<past_description>` (the recursive linguistic memory buffer `S_{t-1}`) is
embedded explicitly into the current prompt.

The **video-level query is prepended before the instance-level queries**
(macro-before-micro), so causal attention lets instance descriptions condition
on the global video narrative. This follows Eq. (4):

```
P_t = [I; "Previous State:" ⊕ S_{t-1}; "Current Observation:" ⊕ M_t^env ⊕ {h_t^i}]
```

### Unified Prompt with Temporal Memory

```
[Video-Level Query]

Describe the video in detail. The previous description of this video was <past_description>

In the video, There are some objects that require you to describe:
[Instance-Level Queries (Iterated for N tracked objects)]

Object 1: Describe the object in the video and what it did. The previous description of this object was <past_description>

Object 2: Describe the object in the video and what it did. The previous description of this object was <past_description>

…
```

### Optional Prompt for Interaction Deduction

```
Deduce the specific social interactions between the tracked targets based on their behaviors.
```

Ultra-short; triggers the LLM's emergent interaction deduction (Section 0.A).

### Exception for TAO Dataset

TAO keeps the original exhaustive **category-list prompt** (800+ categories,
long-tail) for zero-shot classification on rare/unseen categories. The TAO
category vocabulary is assembled by `SMOTDataset`
([`mmdet/datasets/smot_dataset.py`](mmdet/datasets/smot_dataset.py)), not by
the unified-prompt builder.

### How the detector consumes these prompts

[`mmdet/models/detectors/grounding_dino_tracking.py`](mmdet/models/detectors/grounding_dino_tracking.py)
historically stored the 0.H.1 prompts only as opaque Qwen2 token-ID tensors
(`object_describe_input_ids`, `object_interactions_input_ids`,
`video_describe_input_ids`; token `151643` = Qwen2 ``` ` `` pad). Those tensors
encode exactly the strings above and are kept for backward compatibility with
trained checkpoints. The readable strings now live in
`mmdet/datasets/prompts.py`; `GroundingDINOTracking._tokenize_readable_prompts`
tokenizes them at init for auditing.

## 0.H.2 Prompts for Dataset Generation and Extension

**Files:** [`dataset_generation/config.yaml`](dataset_generation/config.yaml)
(BenSMOT) and [`dataset_generation/tao_config.yaml`](dataset_generation/tao_config.yaml)
(TAO). These are **already in the repo** and are not duplicated here.

| Dataset | Prompt | Config key |
|---------|--------|------------|
| BenSMOT | video caption | `prompts.video_caption` |
| BenSMOT | instance caption | `prompts.instance_caption` |
| TAO | video-level caption | `tao_video_caption` |
| TAO | instance-level caption | `tao_instance_caption` |
| TAO | rewrite (video / instance) | `caption_rewrite_video` / `caption_rewrite_instance` |
| TAO | temporal synthesis (video / instance) | `video_synthesis` / `instance_synthesis` |

## 0.H.3 Prompts for Datasets Evaluation (GPT-4o judge)

**File:** [`eval_tracking/gpt4o_eval.py`](eval_tracking/gpt4o_eval.py)

GPT-4o is used as an impartial automated judge. To ensure statistical
significance while managing compute, the paper samples **300 BenSMOT sequences
(~10%)** and **100 TAO sequences**.

Four key dimensions: **Completeness**, **Internal Consistency**, **Clarity**,
**Faithfulness**.

### Prompt for TAO Evaluation (Versatile Mode)

Single-text scoring, JSON schema, all scores in `[0, 10]` (decimals allowed).
See `TAO_EVAL_SYSTEM_PROMPT` + `score_tao_versatile()`.

### Prompt for BenSMOT Evaluation (Comparative Pair Mode)

Text-pair scoring with **strictly directional** faithfulness
(`faithfulness_A_to_B`, `faithfulness_B_to_A`) and a Likert-style rubric.
"Notes First": the `notes` field is generated first to reason before scoring.
See `BENSMOT_EVAL_SYSTEM_PROMPT` + `score_bensmot_pair()`.

## 0.H.4 Prompts for Fine-grained GPT-4o Evaluation (Video-ChatGPT style)

**File:** [`eval_tracking/gpt4o_eval.py`](eval_tracking/gpt4o_eval.py)

Five fine-grained semantic dimensions, each a System Prompt + User Prompt.
Each dimension returns a Python-dict string `{'score': N}` with an integer
0-5 and no other text.

1. **Correctness of Information** — factual consistency. `CORRECTNESS_SYSTEM_PROMPT`.
2. **Detail Orientation** — completeness + specificity. `DETAIL_SYSTEM_PROMPT`.
3. **Contextual Understanding** — alignment with overall video context. `CONTEXT_SYSTEM_PROMPT`.
4. **Temporal Understanding** — correct temporal sequence of events. `TEMPORAL_SYSTEM_PROMPT`.
5. **Consistency** — consistency across two similar questions sharing one correct description. `CONSISTENCY_SYSTEM_PROMPT`.

Use `score_finegrained(dimension, ...)` for one dimension, or
`score_all_finegrained(...)` for all five.

### Metric context (paper §5.1)

- **GPT-S** = GPT-4o Semantic Score, 1-5 Likert; validated vs human with
  Spearman ρ = 0.82.
- **Object Instance Filtering** — caption score computed only over the
  detected subset `D`; missed instances `U` are masked and scored 0:
  `Final_Caption_Score = (1/|D|) Σ_{i∈D} Metric(C_i, C_i^GT)`.
  See `aggregate_with_instance_filtering()`.
- **ID-switch handling** — a GT instance fragmented into `k` predicted
  tracklets is scored as `M = max over tracklets of Metric(C_k, C_GT)`.
  See `aggregate_id_switch()`.
- N-gram metrics (BLEU / METEOR / CIDEr) already live in
  [`eval_tracking/eval_vu.py`](eval_tracking/eval_vu.py).

## Detection-side prompts (pretraining / grounding)

- **Region phrase prompt** (detection pretraining):
  [`mmdet/datasets/transforms/text_transformers.py`](mmdet/datasets/transforms/text_transformers.py)
  — `"<image>\nDescribe the region in a phrase."` with system
  `"You are a helpful assistant."`.
- **Detection text prompt** (open-set grounding):
  `grounding_dino_tracking.py` — `'Detect all objects that should be detected in the image'`.
