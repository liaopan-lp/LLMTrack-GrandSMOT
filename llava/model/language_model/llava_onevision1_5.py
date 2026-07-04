# Copyright 2024 Hao Zhang
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""LLaVA-OneVision-1.5 (Qwen3-VL-4B) backend wrapper for LLMTrack.

This mirrors the existing Qwen2 integration contract in
``llava/model/language_model/llava_qwen.py`` so the detector can treat the two
cognitive backends (Qwen2-VL-0.5B and Qwen3-VL-4B / LLaVA-OneVision-1.5)
uniformly. The vendored HF modeling
(``llava/model/language_model/modeling_llavaonevision1_5.py``) carries the
project-specific LoRA / PLoRA / cross-attention extensions on its text model;
this wrapper exposes the ``tracking_forward`` / ``tracking_generate`` /
``detection_forward`` / ``detection_generate`` / ``forward`` API the detector
calls, and reuses ``LlavaMetaForCausalLM`` (model-agnostic) for the
multimodal soft-query injection at ``IMAGE_TOKEN_INDEX=-200``.

Architecture notes (see memory: llmtrack-ov15-architecture):
* The HF conditional-generation class ``LLaVAOneVision1_5_ForConditionalGeneration``
  has ``.model`` (``LLaVAOneVision1_5_Model``) -> ``.language_model``
  (``LLaVAOneVision1_5_TextModel``, the Qwen3-VL text backbone) and ``.lm_head``.
* ``get_model()`` returns the **text model** (``.language_model``) so that
  ``LlavaMetaForCausalLM.prepare_inputs_labels_for_multimodal_tracking`` can
  access ``self.get_model().embed_tokens`` -- exactly as the Qwen2 path does.
* The forward path scatters image / video features at ``image_token_id`` /
  ``video_token_id`` positions (same masked_scatter pattern as Qwen2's
  ``IMAGE_TOKEN_INDEX=-200``), so ``prepare_inputs_labels_for_multimodal_tracking``
  works unchanged.
"""

from typing import List, Optional, Tuple, Union

import torch

from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput

from ..llava_arch import LlavaMetaForCausalLM
from .modeling_llavaonevision1_5 import (
    Llavaonevision1_5Config,
    LLaVAOneVision1_5_ForConditionalGeneration,
)


class LLaVAOneVision1_5ForCausalLM(LLaVAOneVision1_5_ForConditionalGeneration,
                                   LlavaMetaForCausalLM):
    """LLaVA-OneVision-1.5 backend exposing the LLMTrack tracking/detection API.

    Subclasses the HF ``LLaVAOneVision1_5_ForConditionalGeneration`` (which
    already owns ``.model``, ``.lm_head``, ``get_input_embeddings`` and the
    image/video scatter forward) and mixes in ``LlavaMetaForCausalLM`` for the
    model-agnostic ``prepare_inputs_labels_for_multimodal_*`` methods.
    """

    config_class = Llavaonevision1_5Config

    def __init__(self, config):
        super().__init__(config)
        # ``model_type`` stays "llavaonevision1_5"; mirror the Qwen2 wrapper's
        # rope_scaling reset for cleanliness.
        config.rope_scaling = None

    def get_model(self):
        # Return the text model so LlavaMetaForCausalLM's embed_tokens access
        # (and the detector's build_lora / build_cross_attention calls, which
        # are delegated through LLaVAOneVision1_5_Model) resolve correctly.
        return self.model.language_model

    # ------------------------------------------------------------------
    # Standard multimodal forward (training / DPO)
    # ------------------------------------------------------------------
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        tags: Optional[List[str]] = None,
        modalities: Optional[List[str]] = ["image"],
        dpo_forward: Optional[bool] = False,
        cache_position=None,
        im_mask=None,
        cross_attention_input=None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if inputs_embeds is None:
            (input_ids, position_ids, attention_mask, past_key_values,
             inputs_embeds, labels) = self.prepare_inputs_labels_for_multimodal(
                input_ids, position_ids, attention_mask, past_key_values,
                labels, pixel_values, image_sizes, tags)

        if dpo_forward:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
            hidden_states = outputs[0]
            logits = self.lm_head(hidden_states)
            return logits, labels

        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            im_mask=im_mask,
            cross_attention_input=cross_attention_input,
        )

    # ------------------------------------------------------------------
    # Detection forward / generate (soft-query injection)
    # ------------------------------------------------------------------
    def detection_forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        image_queries: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position=None,
        query_masks=None,
        cross_attention_input=None,
        each_query_lens=None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if inputs_embeds is None:
            (input_ids, position_ids, attention_mask, past_key_values,
             inputs_embeds, labels, new_im_mask_padded) = \
                self.prepare_inputs_labels_for_multimodal_detection(
                    input_ids, position_ids, attention_mask, past_key_values,
                    labels, image_queries, query_masks)

        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            im_mask=new_im_mask_padded,
            cross_attention_input=cross_attention_input,
        )

    # ------------------------------------------------------------------
    # Tracking forward / generate (recursive temporal-memory soft-query)
    # ------------------------------------------------------------------
    def tracking_forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        image_queries: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position=None,
        query_masks=None,
        cross_attention_input=None,
        each_query_lens=None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if inputs_embeds is None:
            (input_ids, position_ids, attention_mask, past_key_values,
             inputs_embeds, labels, new_im_mask_padded) = \
                self.prepare_inputs_labels_for_multimodal_tracking(
                    input_ids, position_ids, attention_mask, past_key_values,
                    labels, image_queries, query_masks, each_query_lens)

        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            im_mask=new_im_mask_padded,
            cross_attention_input=cross_attention_input,
        )

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        tags: Optional[List[str]] = None,
        modalities: Optional[List[str]] = ["image"],
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        if images is not None:
            (inputs, position_ids, attention_mask, _, inputs_embeds, _) = \
                self.prepare_inputs_labels_for_multimodal(
                    inputs, position_ids, attention_mask, None, None,
                    images, image_sizes, tags)
        else:
            inputs_embeds = self.get_model().embed_tokens(inputs)

        return super().generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds, **kwargs)

    @torch.no_grad()
    def detection_generate(
        self,
        input_ids: torch.LongTensor = None,
        image_queries: Optional[torch.FloatTensor] = None,
        query_masks=None,
        cross_attention_input=None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)

        (input_ids, position_ids, attention_mask, _, inputs_embeds, labels,
         new_im_mask_padded) = self.prepare_inputs_labels_for_multimodal_detection(
            input_ids, position_ids, attention_mask, None, None,
            image_queries, query_masks)

        return super().generate(
            position_ids=position_ids, inputs_embeds=inputs_embeds,
            im_mask=new_im_mask_padded,
            cross_attention_input=cross_attention_input, **kwargs)

    @torch.no_grad()
    def tracking_generate(
        self,
        input_ids: torch.LongTensor = None,
        image_queries: Optional[torch.FloatTensor] = None,
        query_masks=None,
        cross_attention_input=None,
        each_query_lens=None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        """Autoregressive generation with
        ``prepare_inputs_labels_for_multimodal_tracking`` (video/track queries)."""
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)

        (input_ids, position_ids, attention_mask, _, inputs_embeds, labels,
         new_im_mask_padded) = self.prepare_inputs_labels_for_multimodal_tracking(
            input_ids, position_ids, attention_mask, None, None,
            image_queries, query_masks, each_query_lens)

        return super().generate(
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            im_mask=new_im_mask_padded,
            cross_attention_input=cross_attention_input,
            **kwargs,
        )

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None,
                                      inputs_embeds=None, im_mask=None,
                                      cross_attention_input=None, **kwargs):
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        image_queries = kwargs.pop("image_queries", None)
        inputs = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values,
            inputs_embeds=inputs_embeds, **kwargs)
        if images is not None:
            inputs["images"] = images
        if image_sizes is not None:
            inputs["image_sizes"] = image_sizes
        if image_queries is not None:
            inputs["image_queries"] = image_queries
        if im_mask is not None:
            inputs["im_mask"] = im_mask
        if cross_attention_input is not None:
            inputs["cross_attention_input"] = cross_attention_input
        return inputs


# NOTE: we intentionally do NOT re-register "llavaonevision1_5" here. The
# vendored ``modeling_llavaonevision1_5.py`` already registers the config and
# the HF base class (required for ``trust_remote_code`` auto_map). The detector
# instantiates this wrapper directly via
# ``LLaVAOneVision1_5ForCausalLM.from_pretrained(lmm)``, so auto-registry
# resolution is unnecessary and a duplicate register() call could raise.

