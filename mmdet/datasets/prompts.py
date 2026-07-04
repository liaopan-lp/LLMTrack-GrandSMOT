# Copyright (c) OpenMMLab. All rights reserved.
"""Verbatim tracking / inference prompts from LLMTrack (arXiv:2601.06550),
Appendix 0.H.1.

This module exposes the **human-readable** prompt strings that the training and
inference phases actually use. The detector historically stored these prompts
only as opaque Qwen2 token-ID tensors (see ``object_describe_input_ids``,
``object_interactions_input_ids`` and ``video_describe_input_ids`` in
``mmdet/models/detectors/grounding_dino_tracking.py``). Those tensors encode
exactly the minimalist instructions below; keeping the strings here makes the
prompt engineering auditable and dataset-agnostic.

Reference:
    Paper Appendix 0.H.1 "Prompts for Tracking and Inference".
    The unified prompt structure follows Eq. (4):
        P_t = [I; "Previous State:" \\oplus S_{t-1}; "Current Observation:" \\oplus M_t^env \\oplus {h_t^i}]
    i.e. the **video-level query is prepended before the instance-level queries**
    (macro-before-micro, causal attention).
"""

from typing import List, Optional

# ---------------------------------------------------------------------------
# 0.H.1 Unified Prompt with Temporal Memory
# ---------------------------------------------------------------------------

# Video-level query (one per forward pass). ``<past_description>`` is the
# recursive linguistic memory buffer S_{t-1} for the whole video.
VIDEO_LEVEL_QUERY = (
    "Describe the video in detail. "
    "The previous description of this video was <past_description>"
)

# Bridge sentence that introduces the instance-level queries. It is placed
# *after* the video-level query and *before* the iterated instance queries,
# realizing the macro-before-micro ordering required by Eq. (4).
INSTANCE_LEVEL_BRIDGE = (
    "In the video, There are some objects that require you to describe:"
)

# Per-instance query template (iterated for the N tracked objects).
# ``<past_description>`` here is the per-instance memory buffer S_{t-1}^i.
INSTANCE_LEVEL_QUERY_TEMPLATE = (
    "Object {idx}: Describe the object in the video and what it did. "
    "The previous description of this object was <past_description>"
)

# ---------------------------------------------------------------------------
# 0.H.1 Optional Prompt for Interaction Deduction
# ---------------------------------------------------------------------------

# Ultra-short, triggers emergent social-interaction deduction without adding
# significant token burden (see Section 0.A of the paper).
INTERACTION_DEDUCTION_PROMPT = (
    "Deduce the specific social interactions between the tracked targets "
    "based on their behaviors."
)

# ---------------------------------------------------------------------------
# 0.H.1 Exception for TAO Dataset
# ---------------------------------------------------------------------------

# TAO keeps the original exhaustive category-list prompt (800+ categories,
# long-tail) for zero-shot classification on rare categories. The TAO category
# vocabulary is already hardcoded at ``mmdet/datasets/smot_dataset.py`` (~L77),
# so this constant only documents the *behavior*; the actual category list is
# assembled by the dataset, not by this prompt builder.
TAO_CATEGORY_LIST_PROMPT_NOTE = (
    "TAO uses the original exhaustive category-list prompt (800+ categories) "
    "for zero-shot classification on rare/long-tail categories. The category "
    "vocabulary is assembled by SMOTDataset, not by build_unified_tracking_prompt."
)


def build_unified_tracking_prompt(
    video_past_description: str = "",
    instance_past_descriptions: Optional[List[str]] = None,
    add_interaction_deduction: bool = False,
) -> str:
    """Build the unified temporal-memory tracking prompt (paper Appendix 0.H.1).

    The structure follows Eq. (4): the **video-level query is prepended before
    the instance-level queries** (macro-before-micro), so that causal attention
    lets the instance descriptions condition on the global video narrative.

    Args:
        video_past_description (str): S_{t-1} for the whole video. The recursive
            linguistic memory buffer; empty string on the first clip.
        instance_past_descriptions (list[str] | None): per-instance S_{t-1}^i
            memory buffers, one per tracked object. ``None`` / empty produces a
            video-only prompt.
        add_interaction_deduction (bool): append the optional ultra-short
            interaction-deduction prompt (Section 0.A).

    Returns:
        str: the assembled unified prompt.

    Note:
        The minimalist instruction is sufficient because the model learns the
        expected narrative density during instruction tuning; the historical
        narrative ``<past_description>`` is embedded explicitly to suppress
        temporal hallucination and maintain identity coherence across frames.
    """
    parts: List[str] = []

    # [Video-Level Query] -- macro, prepended first.
    parts.append("[Video-Level Query]")
    parts.append(VIDEO_LEVEL_QUERY.replace(
        "<past_description>", video_past_description))

    if instance_past_descriptions:
        parts.append(INSTANCE_LEVEL_BRIDGE)
        # [Instance-Level Queries (Iterated for N tracked objects)]
        parts.append("[Instance-Level Queries (Iterated for N tracked objects)]")
        for i, past in enumerate(instance_past_descriptions, start=1):
            parts.append(INSTANCE_LEVEL_QUERY_TEMPLATE.format(idx=i).replace(
                "<past_description>", past))
        # The paper writes the trailing "…" to indicate the template iterates;
        # we materialize all instances instead, so no literal ellipsis is needed.

    if add_interaction_deduction:
        parts.append(INTERACTION_DEDUCTION_PROMPT)

    return "\n\n".join(parts)


def build_instance_query(idx: int, past_description: str = "") -> str:
    """Single instance-level query, convenience wrapper around the template."""
    return INSTANCE_LEVEL_QUERY_TEMPLATE.format(idx=idx).replace(
        "<past_description>", past_description)


# Map the opaque token-ID tensors in the detector to their readable strings,
# for documentation / comment purposes. The detector keeps the tensors for
# backward compatibility with trained checkpoints; the strings above are the
# source of truth for the prompt design.
TENSOR_TO_PROMPT = {
    # ``object_describe_input_ids`` -> single-instance "describe the object"
    "object_describe_input_ids": INSTANCE_LEVEL_QUERY_TEMPLATE,
    # ``object_interactions_input_ids`` -> interaction deduction (compound form
    # used during training; semantically equivalent to INTERACTION_DEDUCTION_PROMPT)
    "object_interactions_input_ids": INTERACTION_DEDUCTION_PROMPT,
    # ``video_describe_input_ids`` -> video-level "describe the video"
    "video_describe_input_ids": VIDEO_LEVEL_QUERY,
}


__all__ = [
    "VIDEO_LEVEL_QUERY",
    "INSTANCE_LEVEL_BRIDGE",
    "INSTANCE_LEVEL_QUERY_TEMPLATE",
    "INTERACTION_DEDUCTION_PROMPT",
    "TAO_CATEGORY_LIST_PROMPT_NOTE",
    "TENSOR_TO_PROMPT",
    "build_unified_tracking_prompt",
    "build_instance_query",
]
