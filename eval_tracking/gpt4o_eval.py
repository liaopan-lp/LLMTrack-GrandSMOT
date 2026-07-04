# Copyright (c) OpenMMLab. All rights reserved.
"""GPT-4o caption-quality judge for LLMTrack (arXiv:2601.06550).

Implements the two GPT-4o evaluation protocols from the paper:

* **0.H.3 Datasets Evaluation** -- four-dimension scoring on Completeness,
  Internal Consistency, Clarity, Faithfulness (each 0-10, decimals allowed).
  Two modes:
    - **TAO Versatile Mode** -- single-text scoring with a JSON schema.
    - **BenSMOT Comparative Pair Mode** -- directional faithfulness between a
      text pair (A vs B), with a Likert-style rubric.

* **0.H.4 Fine-grained GPT-4o Evaluation** (Video-ChatGPT style) -- five
  semantic dimensions (Correctness, Detail Orientation, Contextual
  Understanding, Temporal Understanding, Consistency), each scored integer 0-5
  and returned as a Python-dict string ``{'score': N}``.

Metric context (paper §5.1):
* GPT-S = GPT-4o Semantic Score, 1-5 Likert; validated vs human Spearman rho=0.82.
* Object Instance Filtering: caption score computed only over the detected
  subset D (missed instances U masked, scored 0):
      Final_Caption_Score = (1 / |D|) * sum_{i in D} Metric(C_i, C_i^GT).
* ID-switch handling: a GT instance fragmented into k predicted tracklets is
  scored as  M = max over tracklets of Metric(C_k, C_GT).
* N-gram metrics (BLEU / METEOR / CIDEr) already live in ``eval_tracking/eval_vu.py``.

This module depends only on the ``openai`` package and stdlib. It does NOT need
the (broken) local CUDA env to run the judge itself -- only captions + GT are
required. The prompts below are verbatim from Appendix 0.H.3 / 0.H.4.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

try:  # optional dependency; only needed to actually call the API
    from openai import OpenAI
except Exception:  # pragma: no cover - keep import-safe without openai
    OpenAI = None


# ---------------------------------------------------------------------------
# 0.H.3 -- Datasets Evaluation prompts (verbatim)
# ---------------------------------------------------------------------------

TAO_EVAL_SYSTEM_PROMPT = """You are a strict and objective text-quality judge for dataset caption evaluation.

Task type: {task_type} | Evaluation mode: {evaluation_mode}
[Rules]

1. Only judge based on the provided text input. Do not browse the web or read external files.
2. Return ONLY valid JSON following the schema. No markdown, no prose.
3. All scores must be in [0, 10]. Decimal values are allowed.
4. Completeness: Coverage of important entities, scene context, and verifiable details.
5. Internal Consistency: Self-consistency and logical coherence within each text.
6. Clarity: Readability, sentence quality, and unambiguous references.
7. Faithfulness (Pair-mode only): Treat the counterpart as ground truth; penalize invented or contradictory concrete details. Omission alone is not a faithfulness error (penalize completeness instead).

[Input Data]

{input_block}"""


BENSMOT_EVAL_SYSTEM_PROMPT = """You are a strict and objective text-quality judge for dataset caption evaluation.

Task type: {task_type}
[Scoring Rubric]

• 9.0 - 10.0: Flawless / Excellent.
• 7.0 - 8.9: Good, but with minor issues or slight redundancy.
• 5.0 - 6.9: Mediocre, containing noticeable errors or significant omissions.
• < 5.0: Poor, severe hallucinations, or completely illogical.

[Evaluation Logic]

1. Notes First: Generate the "notes" field FIRST to reason through the evaluation before assigning numeric scores.
2. Faithfulness (Strictly Directional):
• faithfulness_A_to_B: Assume B is absolute ground truth. Does A invent things not in B?
• faithfulness_B_to_A: Assume A is absolute ground truth. Does B invent things not in A?
3. Constraint: Do not reward guessed details. If details conflict with the counterpart, aggressively lower faithfulness and do not inflate completeness.

[Input Data]

Text A: {text_A}

Text B: {text_B}"""


# JSON schema returned by the TAO versatile-mode judge.
TAO_VERSATILE_JSON_SCHEMA = {
    "completeness": "number in [0, 10]",
    "internal_consistency": "number in [0, 10]",
    "clarity": "number in [0, 10]",
    "faithfulness": "number in [0, 10] (pair-mode only; 0 otherwise)",
    "notes": "string",
}


# ---------------------------------------------------------------------------
# 0.H.4 -- Fine-grained GPT-4o Evaluation prompts (Video-ChatGPT style)
# ---------------------------------------------------------------------------

# Dimension 1: Correctness of Information
CORRECTNESS_SYSTEM_PROMPT = """You are an intelligent chatbot designed for evaluating the factual accuracy of generative outputs for video-based description pairs. Your task is to compare the predicted description with the correct description and determine if they are factually consistent. Here is how you can accomplish the task:

## INSTRUCTIONS:
• Focus on the factual consistency between the predicted description and the correct description. The predicted description should not contain any misinterpretations or misinformation.
• The predicted description must be factually accurate and align with the video content.
• Consider synonyms or paraphrases as valid matches.
• Evaluate the factual accuracy of the prediction compared to the correct description."""

# Dimension 2: Detail Orientation
DETAIL_SYSTEM_PROMPT = """You are an intelligent chatbot designed for evaluating the detail orientation of generative outputs for video-based description pairs. Your task is to compare the predicted description with the correct description and determine its level of detail, considering both completeness and specificity. Here is how you can accomplish the task:

## INSTRUCTIONS:
• Check if the predicted description covers all major points from the video. The response should not leave out any key aspects.
• Evaluate whether the predicted description includes specific details rather than just generic points. It should provide comprehensive information tied to specific elements of the video.
• Consider synonyms or paraphrases as valid matches.
• Provide a single evaluation score that reflects the level of detail orientation, considering both completeness and specificity.
• Do NOT give higher scores simply because the predicted description is longer. Only reward details that are consistent with the correct description."""

# Dimension 3: Contextual Understanding
CONTEXT_SYSTEM_PROMPT = """You are an intelligent chatbot designed for evaluating the contextual understanding of generative outputs for video-based description pairs. Your task is to compare the predicted description with the correct description and determine if the generated response aligns with the overall context of the video content. Here is how you can accomplish the task:

## INSTRUCTIONS:
• Evaluate whether the predicted description aligns with the overall context of the video content. It should not provide information that is out of context or misaligned.
• The predicted description must capture the main themes and sentiments of the video.
• Consider synonyms or paraphrases as valid matches.
• Provide your evaluation of the contextual understanding of the prediction compared to the correct description."""

# Dimension 4: Temporal Understanding
TEMPORAL_SYSTEM_PROMPT = """You are an intelligent chatbot designed for evaluating the temporal understanding of generative outputs for video-based description pairs. Your task is to compare the predicted description with the correct description and determine if they correctly reflect the temporal sequence of events in the video content. Here is how you can accomplish the task:

## INSTRUCTIONS:
• Focus on the temporal consistency between the predicted description and the correct description. The predicted description should correctly reflect the sequence of events as they are presented in the video content.
• Consider synonyms or paraphrases as valid matches, but only if the temporal order is maintained.
• Evaluate the temporal accuracy of the prediction compared to the correct description."""

# Dimension 5: Consistency
CONSISTENCY_SYSTEM_PROMPT = """You are an intelligent chatbot designed for evaluating the consistency of generative outputs for similar video-based description pairs. You will be given two very similar questions, a common correct description and predicted descriptions for the two questions. Your task is to compare the predicted descriptions and determine if they are consistent. Here is how you can accomplish the task:

## INSTRUCTIONS:
• Focus on the consistency between the two predicted descriptions and the correct description. Both predicted descriptions should correspond to the correct description and to each other, and should not contain contradictions.
• Both predicted descriptions must be consistent with each other and the correct description, in terms of the information they provide about the video content.
• Consider synonyms or paraphrases as valid matches, but only if they maintain consistency in conveyed information.
• Evaluate the consistency of the two predicted descriptions compared to the correct description."""


def _finegrained_user_prompt_single(question: str, answer: str, pred: str,
                                    score_name: str,
                                    highest_level: str) -> str:
    """User prompt for the single-pair dimensions (1-4).

    Identical formatting across Correctness / Detail / Context / Temporal; the
    per-dimension *score name* and *highest-level phrase* are taken verbatim
    from the paper (0.H.4):
      - Correctness -> 'factual accuracy' score, 'highest level of factual consistency'
      - Detail      -> 'detail orientation' score, 'highest level of detail orientation'
      - Context     -> 'contextual understanding' score, 'highest level of contextual understanding'
      - Temporal    -> 'temporal accuracy' score, 'highest level of temporal accuracy'
    """
    return f"""Please evaluate the following video-based description pair:

Question: {question}

Correct Description: {answer}

Predicted Description: {pred}

Provide your evaluation only as a {score_name} score where the {score_name} score is an integer value between 0 and 5, with 5 indicating the {highest_level}. Please generate the response in the form of a Python dictionary string with keys 'score', where its value is the {score_name} score in INTEGER, not STRING. DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python dictionary string. For example, your response should look like this: {{'score': 4}}."""


def _finegrained_user_prompt_consistency(question1: str, question2: str,
                                         answer: str, pred1: str,
                                         pred2: str) -> str:
    """User prompt for the Consistency dimension (two similar questions)."""
    return f"""Please evaluate the following video-based description pair:

Question 1: {question1}

Question 2: {question2}

Correct Description: {answer}

Predicted Description to Question 1: {pred1}

Predicted Description to Question 2: {pred2}

Provide your evaluation only as a consistency score where the consistency score is an integer value between 0 and 5, with 5 indicating the highest level of consistency. Please generate the response in the form of a Python dictionary string with keys 'score', where its value is the consistency score in INTEGER, not STRING. DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python dictionary string. For example, your response should look like this: {{'score': 4}}."""


# Registry of the five fine-grained dimensions. Each entry maps a dimension
# key to (system_prompt, user_prompt_builder, score_name, highest_level_phrase).
# Dimensions 1-4 share the single-pair user prompt; dimension 5 (consistency)
# uses the two-question prompt. The score_name / highest_level phrases are the
# verbatim per-dimension wording from paper Appendix 0.H.4 (note Correctness is
# irregular: 'factual accuracy' score but 'factual consistency' as the anchor).
FINEGRAINED_DIMENSIONS = {
    "correctness": (CORRECTNESS_SYSTEM_PROMPT, _finegrained_user_prompt_single,
                    "factual accuracy", "factual consistency"),
    "detail": (DETAIL_SYSTEM_PROMPT, _finegrained_user_prompt_single,
               "detail orientation", "detail orientation"),
    "context": (CONTEXT_SYSTEM_PROMPT, _finegrained_user_prompt_single,
                "contextual understanding", "contextual understanding"),
    "temporal": (TEMPORAL_SYSTEM_PROMPT, _finegrained_user_prompt_single,
                 "temporal accuracy", "temporal accuracy"),
    "consistency": (CONSISTENCY_SYSTEM_PROMPT,
                    _finegrained_user_prompt_consistency, "consistency",
                    "consistency"),
}


# ---------------------------------------------------------------------------
# GPT-4o client + response parsing
# ---------------------------------------------------------------------------

def build_client(api_key: Optional[str] = None,
                 base_url: Optional[str] = None) -> "OpenAI":
    """Build an OpenAI client. ``api_key`` defaults to ``OPENAI_API_KEY``."""
    if OpenAI is None:
        raise ImportError(
            "The `openai` package is required to call the GPT-4o judge. "
            "Install it with `pip install openai`.")
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "No API key provided. Set OPENAI_API_KEY or pass api_key=...")
    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def _chat(client, system_prompt: str, user_prompt: str,
          model: str = "gpt-4o", temperature: float = 0.0,
          max_tokens: int = 512, seed: Optional[int] = 0) -> str:
    """Single chat-completion call returning the assistant text."""
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return resp.choices[0].message.content.strip()


def parse_score_dict(text: str) -> Optional[int]:
    """Extract ``{'score': N}`` (integer 0-5) from a model response.

    Returns ``None`` if no integer score can be recovered. Handles both single
    and double quotes and tolerates surrounding prose (though the prompt asks
    for none).
    """
    if not text:
        return None
    # Try strict dict parsing first.
    m = re.search(r"\{[^{}]*['\"]?score['\"]?\s*[:=]\s*(\d+)[^{}]*\}", text,
                  re.IGNORECASE)
    if m:
        return max(0, min(5, int(m.group(1))))
    # Fallback: first bare integer in the response.
    m = re.search(r"\b([0-5])\b", text)
    return int(m.group(1)) if m else None


def parse_versatile_json(text: str) -> Optional[Dict[str, Any]]:
    """Parse the TAO versatile-mode JSON response.

    The judge is asked to return ONLY JSON. We tolerate fenced code blocks and
    trailing prose by extracting the largest balanced ``{...}`` substring.
    """
    if not text:
        return None
    # Strip markdown fences if present.
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    # Find the first balanced object.
    start = candidate.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(candidate)):
        if candidate[i] == "{":
            depth += 1
        elif candidate[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(candidate[start:i + 1])
                except json.JSONDecodeError:
                    return None
                # Coerce numeric fields to float, clamp to [0, 10].
                out = {}
                for k in ("completeness", "internal_consistency",
                          "clarity", "faithfulness"):
                    v = obj.get(k)
                    if v is None:
                        continue
                    try:
                        out[k] = max(0.0, min(10.0, float(v)))
                    except (TypeError, ValueError):
                        continue
                if "notes" in obj:
                    out["notes"] = str(obj["notes"])
                return out
    return None


# ---------------------------------------------------------------------------
# 0.H.3 public scorers
# ---------------------------------------------------------------------------

def score_tao_versatile(text: str, task_type: str = "video_caption",
                        evaluation_mode: str = "versatile",
                        client: Optional["OpenAI"] = None,
                        model: str = "gpt-4o") -> Optional[Dict[str, Any]]:
    """TAO versatile-mode judge (0.H.3).

    Scores a single text on Completeness / Internal Consistency / Clarity /
    Faithfulness (each 0-10, decimals allowed). ``text`` is inserted into the
    ``[Input Data]`` block of the system prompt.
    """
    client = client or build_client()
    input_block = text
    system = TAO_EVAL_SYSTEM_PROMPT.format(
        task_type=task_type, evaluation_mode=evaluation_mode,
        input_block=input_block)
    # Versatile mode only needs the system prompt + an empty/minimal user turn
    # to trigger scoring; reuse the system block as the evaluation contract.
    raw = _chat(client, system, "Return ONLY valid JSON following the schema.",
                model=model)
    return parse_versatile_json(raw)


def score_bensmot_pair(text_a: str, text_b: str,
                       task_type: str = "video_caption",
                       client: Optional["OpenAI"] = None,
                       model: str = "gpt-4o") -> Optional[Dict[str, Any]]:
    """BenSMOT comparative-pair-mode judge (0.H.3).

    Scores a text pair (A vs B) with directional faithfulness
    (faithfulness_A_to_B, faithfulness_B_to_A) plus Completeness / Internal
    Consistency / Clarity and a free-form ``notes`` field. Each numeric score
    is 0-10 (decimals allowed) per the rubric.
    """
    client = client or build_client()
    system = BENSMOT_EVAL_SYSTEM_PROMPT.format(
        task_type=task_type, text_A=text_a, text_B=text_b)
    raw = _chat(client, system, "Return ONLY valid JSON following the schema.",
                model=model)
    parsed = parse_versatile_json(raw) or {}
    # Pair mode additionally carries directional faithfulness fields.
    # Re-parse the raw text for the directional keys if present.
    if raw:
        for key in ("faithfulness_A_to_B", "faithfulness_B_to_A"):
            m = re.search(rf"['\"]?{key}['\"]?\s*[:=]\s*([0-9]+\.?[0-9]*)",
                          raw)
            if m:
                try:
                    parsed[key] = max(0.0, min(10.0, float(m.group(1))))
                except ValueError:
                    pass
    return parsed or None


# ---------------------------------------------------------------------------
# 0.H.4 public scorers
# ---------------------------------------------------------------------------

def score_finegrained(dimension: str, *, question: str, answer: str,
                      pred: str, question2: Optional[str] = None,
                      pred2: Optional[str] = None,
                      client: Optional["OpenAI"] = None,
                      model: str = "gpt-4o") -> Optional[int]:
    """One of the five Video-ChatGPT-style fine-grained dimensions (0.H.4).

    Args:
        dimension: one of ``correctness``, ``detail``, ``context``,
            ``temporal``, ``consistency``.
        question / answer / pred: the description triple. For the
            ``consistency`` dimension, ``question2`` and ``pred2`` are also
            required (two similar questions share one correct description).
    Returns:
        Integer score 0-5, or ``None`` if unparsable.
    """
    if dimension not in FINEGRAINED_DIMENSIONS:
        raise ValueError(
            f"Unknown dimension '{dimension}'. Choose from "
            f"{list(FINEGRAINED_DIMENSIONS)}.")
    system_prompt, builder, score_name, highest_level = FINEGRAINED_DIMENSIONS[dimension]
    if dimension == "consistency":
        if question2 is None or pred2 is None:
            raise ValueError(
                "The 'consistency' dimension requires question2 and pred2.")
        user_prompt = builder(question2=question2, pred2=pred2,
                              question1=question, answer=answer, pred1=pred)
    else:
        user_prompt = builder(question=question, answer=answer, pred=pred,
                              score_name=score_name, highest_level=highest_level)
    client = client or build_client()
    raw = _chat(client, system_prompt, user_prompt, model=model)
    return parse_score_dict(raw)


def score_all_finegrained(question: str, answer: str, pred: str,
                          question2: Optional[str] = None,
                          pred2: Optional[str] = None,
                          client: Optional["OpenAI"] = None,
                          model: str = "gpt-4o") -> Dict[str, Optional[int]]:
    """Run all five fine-grained dimensions for one (or two) description pairs.

    The ``consistency`` dimension is only computed when ``question2``/``pred2``
    are supplied; otherwise it is reported as ``None``.
    """
    out: Dict[str, Optional[int]] = {}
    for dim in FINEGRAINED_DIMENSIONS:
        if dim == "consistency" and (question2 is None or pred2 is None):
            out[dim] = None
            continue
        out[dim] = score_finegrained(
            dim, question=question, answer=answer, pred=pred,
            question2=question2, pred2=pred2, client=client, model=model)
    return out


# ---------------------------------------------------------------------------
# Aggregation helpers (Object Instance Filtering + ID-switch handling, §5.1)
# ---------------------------------------------------------------------------

def aggregate_with_instance_filtering(
        per_instance_scores: List[float],
        num_gt_instances: int) -> float:
    """Final_Caption_Score = (1/|D|) * sum_{i in D} Metric(C_i, C_i^GT).

    Missed instances U (= num_gt_instances - len(per_instance_scores)) are
    masked and scored 0, so they do not dilute the average over detected ones.
    """
    if not per_instance_scores:
        return 0.0
    return float(sum(per_instance_scores)) / len(per_instance_scores)


def aggregate_id_switch(tracklet_scores: List[float]) -> float:
    """ID-switch handling: M = max over tracklets of Metric(C_k, C_GT).

    A single GT instance fragmented into k predicted tracklets is scored by the
    best-scoring tracklet, not the mean (which would penalize fragmentation).
    """
    if not tracklet_scores:
        return 0.0
    return float(max(tracklet_scores))


__all__ = [
    "TAO_EVAL_SYSTEM_PROMPT",
    "BENSMOT_EVAL_SYSTEM_PROMPT",
    "TAO_VERSATILE_JSON_SCHEMA",
    "CORRECTNESS_SYSTEM_PROMPT",
    "DETAIL_SYSTEM_PROMPT",
    "CONTEXT_SYSTEM_PROMPT",
    "TEMPORAL_SYSTEM_PROMPT",
    "CONSISTENCY_SYSTEM_PROMPT",
    "FINEGRAINED_DIMENSIONS",
    "build_client",
    "score_tao_versatile",
    "score_bensmot_pair",
    "score_finegrained",
    "score_all_finegrained",
    "parse_score_dict",
    "parse_versatile_json",
    "aggregate_with_instance_filtering",
    "aggregate_id_switch",
]
