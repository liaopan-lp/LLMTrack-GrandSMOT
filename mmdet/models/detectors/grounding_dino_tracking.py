# Copyright (c) OpenMMLab. All rights reserved.
import copy
import re
import warnings

import numpy as np
from typing import Dict, Optional, Tuple, Union, List
from collections import defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.ops.nms import nms
from mmcv.ops import MultiScaleDeformableAttention
from mmengine.runner.amp import autocast
from torch import Tensor
import transformers
import math
from mmdet.registry import MODELS
from mmdet.structures import OptSampleList, SampleList
from mmdet.utils import ConfigType
from ..layers import SinePositionalEncoding
from ..layers.transformer.grounding_dino_layers import (
    GroundingDinoTransformerDecoder, GroundingDinoTransformerEncoder)
from .dino import DINO
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy
from mmdet.models.layers.transformer.utils import coordinate_to_encoding, MLP
from llava.constants import IGNORE_INDEX
from fairscale.nn.checkpoint import checkpoint_wrapper
from mmdet.structures.track_data_sample import TrackDataSample, TrackSampleList
from mmengine.structures import InstanceData
from mmtrack.models.builder import build_tracker, build_motion

# Tracking / inference prompt token-ID tensors (paper Appendix 0.H.1).
#
# These tensors encode the *minimalist* tracking prompts as Qwen2 token IDs
# (token 151643 = Qwen2 ``<|endoftext|>`` pad). They are kept verbatim for
# backward compatibility with trained checkpoints. The human-readable strings
# they encode live in ``mmdet/datasets/prompts.py`` and are mapped below:
#   object_describe_input_ids   -> INSTANCE_LEVEL_QUERY_TEMPLATE ("Object N: Describe the object...")
#   object_interactions_input_ids -> INTERACTION_DEDUCTION_PROMPT ("Deduce the specific social interactions...")
#   video_describe_input_ids    -> VIDEO_LEVEL_QUERY ("Describe the video in detail. The previous description...")
# The unified prompt structure follows paper Eq. (4): the video-level query is
# prepended before the instance-level queries (macro-before-micro, causal attn).
# 一种比较节约计算资源的方式
object_describe_input_ids = torch.tensor([74785,   1128,    279,   6171,    304,    419,   3082,   1521,    304,
            279,   2766,   4269,     13, 151643, 151643, 151643, 151643, 151643,
         151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643,
         151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643,
         151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643,
         151643, 151643, 151643, 151643, 151643])


object_interactions_input_ids = torch.tensor([840,  20772,    279,  16230,   1948,   1493,   1378,   6171,    304,
            279,   2766,     13,   3411,   3059,    304,  19283,   5665,   4020,
           3561,     11,   1075,     25,   1752,    220,     16,     12,     17,
            374,    364,  11184,   3133,     13,     15,     17,      6,    323,
           1752,    220,     17,     12,     16,    374,    364,  11184,     13,
            348,     13,     15,     21,      6])


video_describe_input_ids = torch.tensor([840,  20772,   1128,   8573,    304,    419,   2766,     11,  18202,
            678,   2989,   4357,    323,   5424,     13, 151643, 151643, 151643,
         151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643,
         151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643,
         151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643,
         151643, 151643, 151643, 151643, 151643])




def union_of_bboxes(box1, box2):
    """Calculates the union of two bounding boxes."""
    # box format: [x1, y1, x2, y2]
    x1 = torch.min(box1[0], box2[0])
    y1 = torch.min(box1[1], box2[1])
    x2 = torch.max(box1[2], box2[2])
    y2 = torch.max(box1[3], box2[3])
    return torch.stack([x1, y1, x2, y2])


def gen_sineembed_for_position(pos_tensor):
    # n_query, bs, _ = pos_tensor.size()
    # sineembed_tensor = torch.zeros(n_query, bs, 256)
    scale = 2 * math.pi
    dim_t = torch.arange(128, dtype=pos_tensor.dtype, device=pos_tensor.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / 128)
    x_embed = pos_tensor[:, :, 0] * scale
    y_embed = pos_tensor[:, :, 1] * scale
    pos_x = x_embed[:, :, None] / dim_t
    pos_y = y_embed[:, :, None] / dim_t
    pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
    pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
    if pos_tensor.size(-1) == 2:
        pos = torch.cat((pos_y, pos_x), dim=2)
    elif pos_tensor.size(-1) == 4:
        w_embed = pos_tensor[:, :, 2] * scale
        pos_w = w_embed[:, :, None] / dim_t
        pos_w = torch.stack((pos_w[:, :, 0::2].sin(), pos_w[:, :, 1::2].cos()), dim=3).flatten(2)

        h_embed = pos_tensor[:, :, 3] * scale
        pos_h = h_embed[:, :, None] / dim_t
        pos_h = torch.stack((pos_h[:, :, 0::2].sin(), pos_h[:, :, 1::2].cos()), dim=3).flatten(2)

        pos = torch.cat((pos_y, pos_x, pos_w, pos_h), dim=2)
    else:
        raise ValueError("Unknown pos_tensor shape(-1):{}".format(pos_tensor.size(-1)))
    return pos


def gen_sineembed_for_position_2d(pos_tensor):
    # n_query, bs, _ = pos_tensor.size()
    # sineembed_tensor = torch.zeros(n_query, bs, 256)
    scale = 2 * math.pi
    dim_t = torch.arange(128, dtype=pos_tensor.dtype, device=pos_tensor.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / 128)
    x_embed = pos_tensor[:, 0] * scale
    y_embed = pos_tensor[:, 1] * scale
    pos_x = x_embed[:, None] / dim_t
    pos_y = y_embed[:, None] / dim_t
    pos_x = torch.stack((pos_x[:, 0::2].sin(), pos_x[:, 1::2].cos()), dim=2).flatten(1)
    pos_y = torch.stack((pos_y[:, 0::2].sin(), pos_y[:, 1::2].cos()), dim=2).flatten(1)
    if pos_tensor.size(-1) == 2:
        pos = torch.cat((pos_y, pos_x), dim=1)
    elif pos_tensor.size(-1) == 4:
        w_embed = pos_tensor[:, 2] * scale
        pos_w = w_embed[:, None] / dim_t
        pos_w = torch.stack((pos_w[:, 0::2].sin(), pos_w[:, 1::2].cos()), dim=2).flatten(1)

        h_embed = pos_tensor[:, 3] * scale
        pos_h = h_embed[:, None] / dim_t
        pos_h = torch.stack((pos_h[:, 0::2].sin(), pos_h[:, 1::2].cos()), dim=2).flatten(1)

        pos = torch.cat((pos_y, pos_x, pos_w, pos_h), dim=1)
    else:
        raise ValueError("Unknown pos_tensor shape(-1):{}".format(pos_tensor.size(-1)))
    return pos


def box_xyxy_to_cxcywh(x):
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2,
         (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


def convert_grounding_to_cls_scores(logits: Tensor,
                                    positive_maps: List[dict]) -> Tensor:
    """Convert logits to class scores."""
    assert len(positive_maps) == logits.shape[0]  # batch size

    scores = torch.zeros(logits.shape[0], logits.shape[1],
                         len(positive_maps[0])).to(logits.device)
    if positive_maps is not None:
        if all(x == positive_maps[0] for x in positive_maps):
            # only need to compute once
            positive_map = positive_maps[0]
            for label_j in positive_map:
                scores[:, :, label_j -
                             1] = logits[:, :,
                                  torch.LongTensor(positive_map[label_j]
                                                   )].mean(-1)
        else:
            for i, positive_map in enumerate(positive_maps):
                for label_j in positive_map:
                    scores[i, :, label_j - 1] = logits[
                                                i, :, torch.LongTensor(positive_map[label_j])].mean(-1)
    return scores


def find_noun_phrases(caption: str) -> list:
    """Find noun phrases in a caption using nltk.
    Args:
        caption (str): The caption to analyze.

    Returns:
        list: List of noun phrases found in the caption.

    Examples:
        >>> caption = 'There is two cat and a remote in the picture'
        >>> find_noun_phrases(caption) # ['cat', 'a remote', 'the picture']
    """
    try:
        import nltk
        # nltk.download('punkt', download_dir='~/nltk_data')
        # nltk.download('averaged_perceptron_tagger', download_dir='~/nltk_data')
    except ImportError:
        raise RuntimeError('nltk is not installed, please install it by: '
                           'pip install nltk.')

    caption = caption.lower()
    tokens = nltk.word_tokenize(caption)
    pos_tags = nltk.pos_tag(tokens)

    grammar = 'NP: {<DT>?<JJ.*>*<NN.*>+}'
    cp = nltk.RegexpParser(grammar)
    result = cp.parse(pos_tags)

    noun_phrases = []
    for subtree in result.subtrees():
        if subtree.label() == 'NP':
            noun_phrases.append(' '.join(t[0] for t in subtree.leaves()))

    return noun_phrases


def remove_punctuation(text: str) -> str:
    """Remove punctuation from a text.
    Args:
        text (str): The input text.

    Returns:
        str: The text with punctuation removed.
    """
    punctuation = [
        '|', ':', ';', '@', '(', ')', '[', ']', '{', '}', '^', '\'', '\"', '’',
        '`', '?', '$', '%', '#', '!', '&', '*', '+', ',', '.'
    ]
    for p in punctuation:
        text = text.replace(p, '')
    return text.strip()


def run_ner(caption: str) -> Tuple[list, list]:
    """Run NER on a caption and return the tokens and noun phrases.
    Args:
        caption (str): The input caption.

    Returns:
        Tuple[List, List]: A tuple containing the tokens and noun phrases.
            - tokens_positive (List): A list of token positions.
            - noun_phrases (List): A list of noun phrases.
    """
    noun_phrases = find_noun_phrases(caption)
    noun_phrases = [remove_punctuation(phrase) for phrase in noun_phrases]
    noun_phrases = [phrase for phrase in noun_phrases if phrase != '']
    print('noun_phrases:', noun_phrases)
    relevant_phrases = noun_phrases
    labels = noun_phrases

    tokens_positive = []
    for entity, label in zip(relevant_phrases, labels):
        try:
            # search all occurrences and mark them as different entities
            # TODO: Not Robust
            for m in re.finditer(entity, caption.lower()):
                tokens_positive.append([[m.start(), m.end()]])
        except Exception:
            print('noun entities:', noun_phrases)
            print('entity:', entity)
            print('caption:', caption.lower())
    return tokens_positive, noun_phrases


def get_rec_phrase(caption: str):
    import nltk
    from nltk import pos_tag, word_tokenize
    from nltk.tree import Tree
    from nltk.corpus import stopwords
    # 下载nltk所需的数据
    # nltk.download('averaged_perceptron_tagger')
    # nltk.download('punkt')
    # nltk.download('stopwords')
    tokens = word_tokenize(caption)
    pos_tags = pos_tag(tokens)

    # 定义简单的语法，名词性短语NP作为主语
    grammar = r"""
      NP: {<DT>?<JJ>*<NN|NNS>}   # 定义名词性短语
    """

    cp = nltk.RegexpParser(grammar)
    tree = cp.parse(pos_tags)

    # 遍历解析树，寻找名词短语NP
    noun_phrases = None
    for subtree in tree:
        if isinstance(subtree, Tree) and subtree.label() == 'NP':
            subject = " ".join([word for word, pos in subtree.leaves()])
            if subject.lower() not in stopwords.words('english'):  # 排除停用词
                # print("主语:", subject)
                noun_phrases = subject
                break
    if noun_phrases is None:
        noun_phrases = caption
    tokens_positive = []
    for m in re.finditer(noun_phrases, caption):
        tokens_positive.append([[m.start(), m.end()]])
    if len(tokens_positive) == 0:
        return [[[0, len(caption) - 1]]], [caption]

    return tokens_positive, [noun_phrases]


def create_positive_map(tokenized,
                        tokens_positive: list,
                        max_num_entities: int = 256) -> Tensor:
    """construct a map such that positive_map[i,j] = True
    if box i is associated to token j

    Args:
        tokenized: The tokenized input.
        tokens_positive (list): A list of token ranges
            associated with positive boxes.
        max_num_entities (int, optional): The maximum number of entities.
            Defaults to 256.

    Returns:
        torch.Tensor: The positive map.

    Raises:
        Exception: If an error occurs during token-to-char mapping.
    """
    positive_map = torch.zeros((len(tokens_positive), max_num_entities),
                               dtype=torch.float)

    for j, tok_list in enumerate(tokens_positive):
        for (beg, end) in tok_list:
            try:
                beg_pos = tokenized.char_to_token(beg)
                end_pos = tokenized.char_to_token(end - 1)
            except Exception as e:
                print('beg:', beg, 'end:', end)
                print('token_positive:', tokens_positive)
                raise e
            if beg_pos is None:
                try:
                    beg_pos = tokenized.char_to_token(beg + 1)
                    if beg_pos is None:
                        beg_pos = tokenized.char_to_token(beg + 2)
                except Exception:
                    beg_pos = None
            if end_pos is None:
                try:
                    end_pos = tokenized.char_to_token(end - 2)
                    if end_pos is None:
                        end_pos = tokenized.char_to_token(end - 3)
                except Exception:
                    end_pos = None
            if beg_pos is None or end_pos is None:
                continue

            assert beg_pos is not None and end_pos is not None
            positive_map[j, beg_pos:end_pos + 1].fill_(1)
    return positive_map / (positive_map.sum(-1)[:, None] + 1e-6)


def create_positive_map_label_to_token(positive_map: Tensor,
                                       plus: int = 0) -> dict:
    """Create a dictionary mapping the label to the token.
    Args:
        positive_map (Tensor): The positive map tensor.
        plus (int, optional): Value added to the label for indexing.
            Defaults to 0.

    Returns:
        dict: The dictionary mapping the label to the token.
    """
    positive_map_label_to_token = {}
    for i in range(len(positive_map)):
        positive_map_label_to_token[i + plus] = torch.nonzero(
            positive_map[i], as_tuple=True)[0].tolist()
    return positive_map_label_to_token


def clean_label_name(name: str) -> str:
    name = re.sub(r'\(.*\)', '', name)
    name = re.sub(r'_', ' ', name)
    name = re.sub(r'  ', ' ', name)
    return name


def chunks(lst: list, n: int) -> list:
    """Yield successive n-sized chunks from lst."""
    all_ = []
    for i in range(0, len(lst), n):
        data_index = lst[i:i + n]
        all_.append(data_index)
    counter = 0
    for i in all_:
        counter += len(i)
    assert (counter == len(lst))

    return all_


@MODELS.register_module()
class GroundingDINOTracking(DINO):
    """Implementation of `Grounding DINO: Marrying DINO with Grounded Pre-
    Training for Open-Set Object Detection.

    <https://arxiv.org/abs/2303.05499>`_

    Code is modified from the `official github repo
    <https://github.com/IDEA-Research/GroundingDINO>`_.
    """

    def __init__(self,
                 lmm=None,
                 lmm_max_token_length=512,
                 lmm_layers=1,
                 lmm_region_loss_weight=1.0,
                 lmm_image_loss_weight=1.0,
                 lmm_connector=None,
                 lmm_connector_prefix='mm_projector',  # 'vision_projector.0'
                 lmm_backend='qwen2',  # 'qwen2' (LLaVA-OneVision Qwen2-VL-0.5B) | 'qwen3'/'onevision1_5' (LLaVA-OneVision-1.5 Qwen3-VL-4B)
                 pretrain_ckpt=None,
                 freeze_backbone=False,
                 freeze_lm=False,
                 freeze_transformer=False,
                 language_model=None,
                 use_dn=True,
                 use_plora=False,
                 use_lora=False,
                 use_lmm_cross_attn=False,
                 num_lmm_new_layers=0,
                 lmm_new_layer_insert_type='all',
                 feature_map_size=27,
                 lora_r=64,
                 lora_alpha=128,
                 lora_dropout=0,
                 use_constrast_conv=False,
                 fsdp=False,
                 num_region_caption=0,
                 use_p5_input=True,
                 use_p4_input=True,
                 use_query_input=False,
                 use_image_level_cross_attn=False,
                 use_pretrained_projector=True,
                 mini_query=False,
                 vis=False,
                 use_autocast=False,
                 tracker=None,
                 motion=None,
                 *args,
                 **kwargs) -> None:

        self.language_model_cfg = language_model
        self._special_tokens = '. '
        self.use_autocast = use_autocast
        self.lmm = lmm
        self.lmm_backend = lmm_backend
        self.lmm_max_token_length = lmm_max_token_length
        self.lmm_layers = lmm_layers
        self.lmm_region_loss_weight = lmm_region_loss_weight
        self.lmm_image_loss_weight = lmm_image_loss_weight
        self.freeze_backbone = freeze_backbone
        self.freeze_lm = freeze_lm
        self.freeze_transformer = freeze_transformer
        self.num_region_caption = num_region_caption
        self.use_lmm_cross_attn = use_lmm_cross_attn
        self.use_plora = use_plora
        self.feature_map_size = feature_map_size
        self.use_constrast_conv = use_constrast_conv
        self.vis = vis
        self.use_p5_input = use_p5_input
        self.use_p4_input = use_p4_input
        self.use_query_input = use_query_input
        self.use_image_level_cross_attn = use_image_level_cross_attn
        self.mini_query = mini_query
        super().__init__(*args, **kwargs)
        self.bbox_head.use_dn = use_dn
        self.use_dn = use_dn
        if not use_dn:
            self.dn_query_generator.requires_grad_(False)
        if self.freeze_backbone:
            self.backbone.requires_grad_(False)
            self.neck.requires_grad_(False)
        if self.freeze_lm:
            self.language_model.requires_grad_(False)
        if pretrain_ckpt is not None:
            state_dict = torch.load(pretrain_ckpt, 'cpu')['state_dict']
            msg = self.load_state_dict(state_dict, False)
        if lmm is not None:
            # Select the cognitive backend. ``qwen2`` -> LLaVA-OneVision
            # Qwen2-VL-0.5B (the original variant); ``qwen3`` / ``onevision1_5``
            # -> LLaVA-OneVision-1.5 (Qwen3-VL-4B). Both expose the same
            # tracking_forward / tracking_generate / build_lora /
            # build_cross_attention API, so the rest of init is identical.
            if lmm_backend in ('qwen3', 'onevision1_5'):
                from llava.model.language_model.llava_onevision1_5 import \
                    LLaVAOneVision1_5ForCausalLM as _LMMClass
            else:
                from llava.model.language_model.llava_qwen import \
                    LlavaQwenForCausalLM as _LMMClass
            from llava.model.multimodal_projector.builder import vision_projector_with_pos_proj
            if fsdp:
                self.lmm = _LMMClass.from_pretrained(lmm)
            else:
                self.lmm = _LMMClass.from_pretrained(lmm).half()
            self.lmm = checkpoint_wrapper(self.lmm)
            self.lmm.requires_grad_(False)
            self.lmm.config.use_cache = False

            if self.use_constrast_conv:
                self.img_sep = nn.Embedding(1, self.lmm.config.hidden_size)

            if use_plora:
                self.lmm.model.build_plora(num_lmm_new_layers, lmm_new_layer_insert_type, lora_r, lora_alpha,
                                           lora_dropout)
            if use_lora:
                self.lmm.model.build_lora(lora_r, lora_alpha, lora_dropout)
                # self.lmm.enable_input_require_grads()
            if (use_lmm_cross_attn and num_region_caption > 0) or use_image_level_cross_attn:
                self.lmm.model.build_cross_attention(num_lmm_new_layers, lmm_new_layer_insert_type,
                                                     self.num_feature_levels)
                self.ref_point_head = MLP(self.embed_dims * 2, self.embed_dims, self.embed_dims, 2)

            self.lmm_tokenizer = transformers.AutoTokenizer.from_pretrained(
                lmm,
                cache_dir=None,
                model_max_length=self.lmm_max_token_length,
                padding_side="right")
            if hasattr(self.lmm.model, 'mm_projector'):
                del self.lmm.model.mm_projector
            if hasattr(self.lmm.model, 'vision_tower'):
                del self.lmm.model.vision_tower

            self.lmm.config.tokenizer_padding_side = self.lmm_tokenizer.padding_side
            self.lmm.config.tokenizer_model_max_length = self.lmm_max_token_length

            # Audit the 0.H.1 prompt strings against the legacy token-ID tensors
            # (see mmdet/datasets/prompts.py). Best-effort, never blocks init.
            self._tokenize_readable_prompts()

            mlp_gelu_match = re.match(r'^mlp(\d+)x_gelu$', 'mlp2x_gelu')
            if mlp_gelu_match:
                mlp_depth = int(mlp_gelu_match.group(1))
                modules = [nn.Linear(256, self.lmm.config.hidden_size)]
                for _ in range(1, mlp_depth):
                    modules.append(nn.GELU())
                    modules.append(nn.Linear(self.lmm.config.hidden_size, self.lmm.config.hidden_size))
                vision_projector = nn.Sequential(*modules)

            def get_w(weights, keyword):
                return {k.split(keyword + '.')[1]: v for k, v in weights.items() if keyword in k}

            vision_projector = vision_projector_with_pos_proj(self.lmm.config.hidden_size, [vision_projector])
            # The classic-LLaVA (qwen2) backend loads an external mm_projector2.bin;
            # the native-multimodal 1.5 (qwen3) backend ships no such file (its
            # projector is the RicePatchMerger inside self.visual), so we leave
            # these 256->hidden projection heads randomly initialized when
            # lmm_connector is None.
            if lmm_connector is not None:
                mm_projector_weights = torch.load(lmm_connector, map_location='cpu')
                if use_pretrained_projector:
                    vision_projector.load_state_dict(get_w(mm_projector_weights, lmm_connector_prefix))
            # torch.nn.init.zeros_(vision_projector.pos_proj.weight)
            # torch.nn.init.zeros_(vision_projector.pos_proj.bias)
            if self.use_p5_input or self.use_p4_input:
                self.connector = vision_projector
            if self.num_region_caption > 0 or self.use_query_input:
                self.region_connector = copy.deepcopy(vision_projector)

            grid_lin = torch.linspace(0, 1, self.feature_map_size + 1)
            yv, xv = torch.meshgrid(grid_lin, grid_lin, indexing='ij')
            grid = torch.stack((xv, yv), 2).view(self.feature_map_size + 1, self.feature_map_size + 1, 2)
            self.grid_box = torch.cat([grid[:-1, :-1], grid[1:, 1:]], dim=-1).flatten(0, 1)

            self.relation_fusion = TemporalInteractionFusion(input_dim=self.embed_dims)
            self.instance_fusion = InstanceFusionModule(input_dim=self.embed_dims,hidden_dim=256)
            # self.video_fusion = VideoFusionModule(embed_dim=self.embed_dims)
            self.video_fusion_mha = nn.MultiheadAttention(embed_dim=896, num_heads=8, batch_first=True)
            self.video_fusion_norm = nn.LayerNorm(896)

            if self.use_p4_input:
                self.image_seperate = nn.Embedding(1, self.lmm.config.hidden_size)
                grid_lin_20 = torch.linspace(0, 1, 20 + 1)
                yv, xv = torch.meshgrid(grid_lin_20, grid_lin_20, indexing='ij')
                grid = torch.stack((xv, yv), 2).view(20 + 1, 20 + 1, 2)
                self.p5_grid_box = torch.cat([grid[:-1, :-1], grid[1:, 1:]], dim=-1).flatten(0, 1)

            self.img_idx = 0
        if motion is not None:
            self.motion = build_motion(motion)

        if tracker is not None:
            self.tracker = build_tracker(tracker)

    def _init_layers(self) -> None:
        """Initialize layers except for backbone, neck and bbox_head."""
        self.positional_encoding = SinePositionalEncoding(
            **self.positional_encoding)
        self.encoder = GroundingDinoTransformerEncoder(**self.encoder)
        self.decoder = GroundingDinoTransformerDecoder(**self.decoder)
        self.embed_dims = self.encoder.embed_dims
        self.query_embedding = nn.Embedding(self.num_queries, self.embed_dims)
        num_feats = self.positional_encoding.num_feats
        assert num_feats * 2 == self.embed_dims, \
            f'embed_dims should be exactly 2 times of num_feats. ' \
            f'Found {self.embed_dims} and {num_feats}.'

        self.level_embed = nn.Parameter(
            torch.Tensor(self.num_feature_levels, self.embed_dims))
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)

        # text modules
        self.language_model = MODELS.build(self.language_model_cfg)
        self.text_feat_map = nn.Linear(
            self.language_model.language_backbone.body.language_dim,
            self.embed_dims,
            bias=True)

    def init_weights(self) -> None:
        """Initialize weights for Transformer and other components."""
        super().init_weights()
        nn.init.constant_(self.text_feat_map.bias.data, 0)
        nn.init.xavier_uniform_(self.text_feat_map.weight.data)

    def to_enhance_text_prompts(self, original_caption, enhanced_text_prompts):
        caption_string = ''
        tokens_positive = []
        for idx, word in enumerate(original_caption):
            if word in enhanced_text_prompts:
                enhanced_text_dict = enhanced_text_prompts[word]
                if 'prefix' in enhanced_text_dict:
                    caption_string += enhanced_text_dict['prefix']
                start_i = len(caption_string)
                if 'name' in enhanced_text_dict:
                    caption_string += enhanced_text_dict['name']
                else:
                    caption_string += word
                end_i = len(caption_string)
                tokens_positive.append([[start_i, end_i]])

                if 'suffix' in enhanced_text_dict:
                    caption_string += enhanced_text_dict['suffix']
            else:
                tokens_positive.append(
                    [[len(caption_string),
                      len(caption_string) + len(word)]])
                caption_string += word
            caption_string += self._special_tokens
        return caption_string, tokens_positive

    def to_plain_text_prompts(self, original_caption):
        caption_string = ''
        tokens_positive = []
        for idx, word in enumerate(original_caption):
            tokens_positive.append(
                [[len(caption_string),
                  len(caption_string) + len(word)]])
            caption_string += word
            caption_string += self._special_tokens
        return caption_string, tokens_positive

    def get_tokens_and_prompts(
            self,
            original_caption: Union[str, list, tuple],
            custom_entities: bool = False,
            enhanced_text_prompts: Optional[ConfigType] = None
    ) -> Tuple[dict, str, list]:
        """Get the tokens positive and prompts for the caption."""
        if isinstance(original_caption, (list, tuple)) or custom_entities:
            if custom_entities and isinstance(original_caption, str):
                original_caption = original_caption.strip(self._special_tokens)
                original_caption = original_caption.split(self._special_tokens)
                original_caption = list(
                    filter(lambda x: len(x) > 0, original_caption))

            original_caption = [clean_label_name(i) for i in original_caption]

            if custom_entities and enhanced_text_prompts is not None:
                caption_string, tokens_positive = self.to_enhance_text_prompts(
                    original_caption, enhanced_text_prompts)
            else:
                caption_string, tokens_positive = self.to_plain_text_prompts(
                    original_caption)

            # NOTE: Tokenizer in Grounding DINO is different from
            # that in GLIP. The tokenizer in GLIP will pad the
            # caption_string to max_length, while the tokenizer
            # in Grounding DINO will not.
            tokenized = self.language_model.tokenizer(
                [caption_string],
                padding='max_length'
                if self.language_model.pad_to_max else 'longest',
                return_tensors='pt')
            entities = original_caption
        else:
            if not original_caption.endswith('.'):
                original_caption = original_caption + self._special_tokens
            # NOTE: Tokenizer in Grounding DINO is different from
            # that in GLIP. The tokenizer in GLIP will pad the
            # caption_string to max_length, while the tokenizer
            # in Grounding DINO will not.
            tokenized = self.language_model.tokenizer(
                [original_caption],
                padding='max_length'
                if self.language_model.pad_to_max else 'longest',
                return_tensors='pt')
            tokens_positive, noun_phrases = run_ner(original_caption)
            entities = noun_phrases
            caption_string = original_caption

        return tokenized, caption_string, tokens_positive, entities

    def get_positive_map(self, tokenized, tokens_positive):
        positive_map = create_positive_map(
            tokenized,
            tokens_positive,
            max_num_entities=self.bbox_head.cls_branches[
                self.decoder.num_layers].max_text_len)
        positive_map_label_to_token = create_positive_map_label_to_token(
            positive_map, plus=1)
        return positive_map_label_to_token, positive_map

    def get_tokens_positive_and_prompts(
            self,
            original_caption: Union[str, list, tuple],
            custom_entities: bool = False,
            enhanced_text_prompt: Optional[ConfigType] = None,
            tokens_positive: Optional[list] = None,
    ) -> Tuple[dict, str, Tensor, list]:
        """Get the tokens positive and prompts for the caption.

        Args:
            original_caption (str): The original caption, e.g. 'bench . car .'
            custom_entities (bool, optional): Whether to use custom entities.
                If ``True``, the ``original_caption`` should be a list of
                strings, each of which is a word. Defaults to False.

        Returns:
            Tuple[dict, str, dict, str]: The dict is a mapping from each entity
            id, which is numbered from 1, to its positive token id.
            The str represents the prompts.
        """
        if tokens_positive is not None:
            if tokens_positive == -1:
                if not original_caption.endswith('.'):
                    original_caption = original_caption + self._special_tokens
                tokens_positive, entities = get_rec_phrase(original_caption)
                tokenized = self.language_model.tokenizer(
                    [original_caption],
                    padding='max_length'
                    if self.language_model.pad_to_max else 'longest',
                    return_tensors='pt')
                positive_map_label_to_token, positive_map = self.get_positive_map(
                    tokenized, tokens_positive)
                return positive_map_label_to_token, original_caption, \
                    positive_map, entities
            else:
                if not original_caption.endswith('.'):
                    original_caption = original_caption + self._special_tokens
                tokenized = self.language_model.tokenizer(
                    [original_caption],
                    padding='max_length'
                    if self.language_model.pad_to_max else 'longest',
                    return_tensors='pt')
                positive_map_label_to_token, positive_map = \
                    self.get_positive_map(tokenized, tokens_positive)

                entities = []
                for token_positive in tokens_positive:
                    instance_entities = []
                    for t in token_positive:
                        instance_entities.append(original_caption[t[0]:t[1]])
                    entities.append(' / '.join(instance_entities))
                return positive_map_label_to_token, original_caption, \
                    positive_map, entities

        chunked_size = self.test_cfg.get('chunked_size', -1)
        # print(chunked_size)
        if not self.training and chunked_size > 0:
            assert isinstance(original_caption,
                              (list, tuple)) or custom_entities is True
            all_output = self.get_tokens_positive_and_prompts_chunked(
                original_caption, enhanced_text_prompt)
            positive_map_label_to_token, \
                caption_string, \
                positive_map, \
                entities = all_output
        else:
            tokenized, caption_string, tokens_positive, entities = \
                self.get_tokens_and_prompts(
                    original_caption, custom_entities, enhanced_text_prompt)
            positive_map_label_to_token, positive_map = self.get_positive_map(
                tokenized, tokens_positive)
        return positive_map_label_to_token, caption_string, \
            positive_map, entities

    def get_tokens_positive_and_prompts_chunked(
            self,
            original_caption: Union[list, tuple],
            enhanced_text_prompts: Optional[ConfigType] = None):
        chunked_size = self.test_cfg.get('chunked_size', -1)
        original_caption = [clean_label_name(i) for i in original_caption]

        original_caption_chunked = chunks(original_caption, chunked_size)
        ids_chunked = chunks(
            list(range(1,
                       len(original_caption) + 1)), chunked_size)

        positive_map_label_to_token_chunked = []
        caption_string_chunked = []
        positive_map_chunked = []
        entities_chunked = []

        for i in range(len(ids_chunked)):
            if enhanced_text_prompts is not None:
                caption_string, tokens_positive = self.to_enhance_text_prompts(
                    original_caption_chunked[i], enhanced_text_prompts)
            else:
                caption_string, tokens_positive = self.to_plain_text_prompts(
                    original_caption_chunked[i])
            tokenized = self.language_model.tokenizer([caption_string],
                                                      return_tensors='pt')
            if tokenized.input_ids.shape[1] > self.language_model.max_tokens:
                warnings.warn('Inputting a text that is too long will result '
                              'in poor prediction performance. '
                              'Please reduce the --chunked-size.')
            positive_map_label_to_token, positive_map = self.get_positive_map(
                tokenized, tokens_positive)

            caption_string_chunked.append(caption_string)
            positive_map_label_to_token_chunked.append(
                positive_map_label_to_token)
            positive_map_chunked.append(positive_map)
            entities_chunked.append(original_caption_chunked[i])

        return positive_map_label_to_token_chunked, \
            caption_string_chunked, \
            positive_map_chunked, \
            entities_chunked

    def forward_transformer(
            self,
            img_feats: Tuple[Tensor],
            text_dict: Dict,
            batch_data_samples: OptSampleList = None,
    ) -> Dict:
        encoder_inputs_dict, decoder_inputs_dict = self.pre_transformer(
            img_feats, batch_data_samples)

        encoder_outputs_dict = self.forward_encoder(
            **encoder_inputs_dict, text_dict=text_dict)

        tmp_dec_in, head_inputs_dict = self.pre_decoder(
            **encoder_outputs_dict, batch_data_samples=batch_data_samples)
        decoder_inputs_dict.update(tmp_dec_in)

        decoder_outputs_dict = self.forward_decoder(**decoder_inputs_dict)
        head_inputs_dict.update(decoder_outputs_dict)
        return head_inputs_dict, decoder_inputs_dict

    def forward_encoder(self, feat: Tensor, feat_mask: Tensor,
                        feat_pos: Tensor, spatial_shapes: Tensor,
                        level_start_index: Tensor, valid_ratios: Tensor,
                        text_dict: Dict) -> Dict:
        text_token_mask = text_dict['text_token_mask']
        memory, memory_text = self.encoder(
            query=feat,
            query_pos=feat_pos,
            key_padding_mask=feat_mask,  # for self_attn
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            # for text encoder
            memory_text=text_dict['embedded'],
            text_attention_mask=~text_token_mask,
            position_ids=text_dict['position_ids'],
            text_self_attention_masks=text_dict['masks'])
        encoder_outputs_dict = dict(
            memory=memory,
            memory_mask=feat_mask,
            spatial_shapes=spatial_shapes,
            memory_text=memory_text,
            text_token_mask=text_token_mask)
        return encoder_outputs_dict

    def pre_decoder(
            self,
            memory: Tensor,
            memory_mask: Tensor,
            spatial_shapes: Tensor,
            memory_text: Tensor,
            text_token_mask: Tensor,
            batch_data_samples: OptSampleList = None,
    ) -> Tuple[Dict]:
        bs, _, c = memory.shape

        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes)

        enc_outputs_class = self.bbox_head.cls_branches[
            self.decoder.num_layers](output_memory, memory_text,
                                     text_token_mask)
        cls_out_features = self.bbox_head.cls_branches[
            self.decoder.num_layers].max_text_len
        enc_outputs_coord_unact = self.bbox_head.reg_branches[
                                      self.decoder.num_layers](output_memory) + output_proposals

        # NOTE The DINO selects top-k proposals according to scores of
        # multi-class classification, while DeformDETR, where the input
        # is `enc_outputs_class[..., 0]` selects according to scores of
        # binary classification.
        topk_indices = torch.topk(
            enc_outputs_class.max(-1)[0], k=self.num_queries, dim=1)[1]

        topk_score = torch.gather(
            enc_outputs_class, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        topk_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, 4))
        topk_coords = topk_coords_unact.sigmoid()
        topk_coords_unact = topk_coords_unact.detach()

        query = self.query_embedding.weight[:, None, :]
        query = query.repeat(1, bs, 1).transpose(0, 1)
        if self.training and self.use_dn:
            dn_label_query, dn_bbox_query, dn_mask, dn_meta = \
                self.dn_query_generator(batch_data_samples)
            query = torch.cat([dn_label_query, query], dim=1)
            reference_points = torch.cat([dn_bbox_query, topk_coords_unact],
                                         dim=1)
        else:
            reference_points = topk_coords_unact
            dn_mask, dn_meta = None, None
        reference_points = reference_points.sigmoid()

        decoder_inputs_dict = dict(
            query=query,
            memory=memory,
            reference_points=reference_points,
            dn_mask=dn_mask,
            memory_text=memory_text,
            text_attention_mask=~text_token_mask,
        )
        # NOTE DINO calculates encoder losses on scores and coordinates
        # of selected top-k encoder queries, while DeformDETR is of all
        # encoder queries.
        head_inputs_dict = dict(
            enc_outputs_class=topk_score,
            enc_outputs_coord=topk_coords,
            dn_meta=dn_meta) if self.training else dict()
        # append text_feats to head_inputs_dict
        head_inputs_dict['memory_text'] = memory_text
        head_inputs_dict['text_token_mask'] = text_token_mask
        return decoder_inputs_dict, head_inputs_dict

    def loss(self, batch_inputs: Tensor,
             ori_batch_data_samples: SampleList) -> Union[dict, list]:

        torch.cuda.empty_cache()  # 释放显存

        if not len(batch_inputs):
            # 创建一个假的、所有参数都参与的0值损失
            # 1. 获取模型的所有参数
            params = list(self.parameters())

            # 2. 将所有参数加起来（或者做其他任何能把它们都用上的操作）
            #    这确保了计算图包含了所有参数。
            #    我们只关心它们的和，不关心具体值。
            dummy_sum = sum(p.sum() for p in params)

            # 3. 将这个和乘以0，得到最终的0值标量损失
            zero_loss = dummy_sum * 0.0

            loss_dict = dict()
            loss_dict['loss_cls'] = zero_loss
            loss_dict['loss_bbox'] = zero_loss
            loss_dict['loss_iou'] = zero_loss
            return loss_dict

        if isinstance(ori_batch_data_samples[0], TrackDataSample):
            batch_data_samples = ori_batch_data_samples[0].video_data_samples
            # # print(batch_inputs.size())
            # text_prompts = [
            #     'man. woman. room. boy. girl. dog. table. men. hand. water. hair. white. court. ball. wall. baby. basketball. watch. pool. house. restaurant. right. forest. blood. hall. window. field. barbershop. food. background. male. rink. face. kitchen. city. arm. down. tree. female. left. street. barber. small. knee. inside. skate. tent. back. music. there. side. homeless. customer. swab. bathroom. head. draw. teeth. baseball. road. bicycle.'
            # ]

            text_prompts = ['Detect all objects that should be detected in the image']

            batch_data_samples[0].batch_input_shape = ori_batch_data_samples[0].batch_input_shape
            batch_data_samples[0].pad_shape = ori_batch_data_samples[0].pad_shape
        else:
            batch_data_samples = ori_batch_data_samples

            text_prompts = [
                data_samples.text for data_samples in batch_data_samples
            ]
        gt_labels = [
            data_samples.gt_instances.labels
            for data_samples in batch_data_samples
        ]

        if 'tokens_positive' in batch_data_samples[0]:  # grounding data
            tokens_positive = [
                data_samples.tokens_positive
                for data_samples in batch_data_samples
            ]
            positive_maps = []
            positive_map_dicts = []
            for token_positive, text_prompt, gt_label in zip(
                    tokens_positive, text_prompts, gt_labels):
                tokenized = self.language_model.tokenizer(
                    [text_prompt],
                    padding='max_length'
                    if self.language_model.pad_to_max else 'longest',
                    return_tensors='pt')
                new_tokens_positive = [
                    token_positive[label.item()] for label in gt_label
                ]
                positive_map_dict, positive_map = self.get_positive_map(
                    tokenized, new_tokens_positive)
                positive_maps.append(positive_map)
                positive_map_dicts.append(positive_map_dict)
            new_text_prompts = text_prompts
        else:  # detection data
            new_text_prompts = []
            positive_maps = []
            positive_map_dicts = []
            if len(set(text_prompts)) == 1:
                # All the text prompts are the same,
                # so there is no need to calculate them multiple times.
                tokenized, caption_string, tokens_positive, _ = \
                    self.get_tokens_and_prompts(
                        text_prompts[0], True)
                new_text_prompts = [caption_string] * len(batch_inputs)
                for gt_label in gt_labels:
                    new_tokens_positive = [
                        tokens_positive[label] for label in gt_label
                    ]
                    positive_map_dict, positive_map = self.get_positive_map(
                        tokenized, new_tokens_positive)
                    positive_maps.append(positive_map)
                    positive_map_dicts.append(positive_map_dict)
            else:
                for text_prompt, gt_label in zip(text_prompts, gt_labels):
                    tokenized, caption_string, tokens_positive, _ = \
                        self.get_tokens_and_prompts(
                            text_prompt, True)
                    new_tokens_positive = [
                        tokens_positive[label] for label in gt_label
                    ]
                    positive_map_dict, positive_map = self.get_positive_map(
                        tokenized, new_tokens_positive)
                    positive_maps.append(positive_map)
                    new_text_prompts.append(caption_string)
                    positive_map_dicts.append(positive_map_dict)

        if self.freeze_backbone:
            with torch.no_grad():
                visual_features = self.extract_feat(batch_inputs)
        else:
            visual_features = self.extract_feat(batch_inputs)
        if self.freeze_lm:
            with torch.no_grad():
                text_dict = self.language_model(new_text_prompts)
        else:
            text_dict = self.language_model(new_text_prompts)

        if self.text_feat_map is not None:
            text_dict['embedded'] = self.text_feat_map(text_dict['embedded'])

        for i, data_samples in enumerate(batch_data_samples):
            positive_map = positive_maps[i].to(
                batch_inputs.device).bool().float()
            text_token_mask = text_dict['text_token_mask'][i]
            data_samples.gt_instances.positive_maps = positive_map
            data_samples.gt_instances.text_token_mask = \
                text_token_mask.unsqueeze(0).repeat(
                    len(positive_map), 1)

        if self.freeze_transformer:
            with torch.no_grad():
                head_inputs_dict, decoder_inputs_dict = self.forward_transformer(visual_features, text_dict,
                                                                                 batch_data_samples)
                # try:
                losses, all_stage_assign_result, all_layers_matching_cls_scores, all_layers_matching_bbox_preds, tracking_data_container = self.bbox_head.loss(
                        **head_inputs_dict, batch_data_samples=batch_data_samples)
                # except:
                #     losses, all_stage_assign_result = {}, None
                #     print(batch_data_samples)
                #     return losses

        else:
            head_inputs_dict, decoder_inputs_dict = self.forward_transformer(visual_features, text_dict,
                                                                             batch_data_samples)
            losses, all_stage_assign_result, all_layers_matching_cls_scores, all_layers_matching_bbox_preds, tracking_data_container = self.bbox_head.loss(
                **head_inputs_dict, batch_data_samples=batch_data_samples)


        if self.lmm is not None:
            # region-level description
            if not batch_data_samples[0].get('caption', False):
                # print(batch_data_samples[0])
                losses['loss_lmm_video'] = decoder_inputs_dict['memory'].sum() * 0.0
                return losses

            if self.num_region_caption > 0:
                # 我们假设语言标注在 batch_data_samples 的第一个样本中
                captions = batch_data_samples[0].get('caption', {})
                relations = batch_data_samples[0].get('relation', {})

                # 遍歷所有解碼器層級的輸出 (通常只用最後一層)
                i = self.lmm_layers

                # # 1. 數據整理：從追蹤數據中收集並聚合特徵
                # all_region_features = []  # 储存每个实例/关系的最终特征
                # region_conversations = []  # 储存对应的文本对话
                # input_ids = None

                # 1.1 處理單個物體的 caption
                # --- 关键步骤：构建ID映射 ---

                # 1. 收集所有标注系统中的ID
                annotation_ids = set()
                for instance_id_str in captions.keys():
                    annotation_ids.add(int(instance_id_str))

                for id_pair_str in relations.keys():
                    id1_str, id2_str = id_pair_str.split('-')
                    annotation_ids.add(int(id1_str))
                    annotation_ids.add(int(id2_str))

                # 2. 收集所有追踪系统中的ID
                tracking_ids = set(tracking_data_container.keys())

                # 3. 排序并创建映射
                sorted_annotation_ids = sorted(list(annotation_ids))
                sorted_tracking_ids = sorted(list(tracking_ids))

                # 确保两个ID列表长度一致
                if len(sorted_annotation_ids) != len(sorted_tracking_ids):
                    print(
                        f"警告: 标注ID数量 ({len(sorted_annotation_ids)}) 与 追踪ID数量 ({len(sorted_tracking_ids)}) 不匹配！")
                    # 如果不匹配，映射可能会出错。您可能需要在此处添加更强的错误处理。

                # 创建 标注ID -> 追踪ID 的映射字典
                # 例如：{3: 1, 4: 2, ...}
                annotation_to_tracking_id_map = dict(zip(sorted_annotation_ids, sorted_tracking_ids))

                # print("构建的ID映射: ", annotation_to_tracking_id_map)

                # --------------------------

                all_region_features = []
                region_conversations = []
                input_ids = None

                # 1.1 处理 captions (使用映射)
                for instance_id_str, conversation_text in captions.items():
                    annotation_id = int(instance_id_str)
                    # 暂时先全部跳过

                    # 使用映射字典查找对应的 tracking_id
                    if annotation_id not in annotation_to_tracking_id_map:
                        print(f"警告: 标注ID {annotation_id} 在映射中未找到，跳过。")
                        continue

                    tracking_id = annotation_to_tracking_id_map[annotation_id]

                    # 使用 tracking_id 访问 container
                    if tracking_id in tracking_data_container:
                        track_data = tracking_data_container[tracking_id]

                        queries_for_id = torch.stack([d['query_feature'] for d in track_data])
                        fused_instance_token = self.instance_fusion(queries_for_id)
                        all_bboxes = torch.cat(
                            [bbox_cxcywh_to_xyxy(frame['pred_bbox'].unsqueeze(0)) for frame in track_data], dim=0)

                        frame_indices = torch.tensor([d['frame_index'] for d in track_data],
                                                     device=queries_for_id.device, dtype=torch.long)

                        all_region_features.append({
                            'feature': fused_instance_token,
                            'box': all_bboxes,
                            'indices': frame_indices
                        })
                        region_conversations.append(conversation_text)
                        if input_ids is None:
                            input_ids = object_describe_input_ids.unsqueeze(0)
                        else:
                            input_ids = torch.cat([input_ids, object_describe_input_ids.unsqueeze(0)], dim=0)

                # 1.2 處理物體間的 relation (使用映射)
                pair_conversations = defaultdict(list)
                for id_pair_str, conversation_text in relations.items():
                    id1_str, id2_str = id_pair_str.split('-')
                    annotation_id1 = int(id1_str)
                    annotation_id2 = int(id2_str)

                    # 检查两个ID是否都有映射
                    if annotation_id1 not in annotation_to_tracking_id_map or \
                            annotation_id2 not in annotation_to_tracking_id_map:
                        print(f"警告: 关系对 {id_pair_str} 至少有一个ID无法映射，跳过。")
                        continue

                    # 获取对应的 tracking_id
                    tracking_id1 = annotation_to_tracking_id_map[annotation_id1]
                    tracking_id2 = annotation_to_tracking_id_map[annotation_id2]

                    # 标准化 tracking_id (用于字典的键)
                    std_tracking_id1, std_tracking_id2 = (
                    tracking_id1, tracking_id2) if tracking_id1 < tracking_id2 else (tracking_id2, tracking_id1)

                    # 键(key) 使用 tracking_id
                    # 值(value) 存储 原始的 annotation_id (因为生成文本时需要它们)
                    pair_conversations[(std_tracking_id1, std_tracking_id2)].append(
                        (annotation_id1, annotation_id2, conversation_text))

                processed_pairs = set()
                # 这里的 std_id1, std_id2 已经是 *tracking_id*
                for (std_id1, std_id2), conv_list in pair_conversations.items():
                    if (std_id1, std_id2) in processed_pairs:
                        continue
                    processed_pairs.add((std_id1, std_id2))

                    # 用 tracking_id 检查
                    if std_id1 not in tracking_data_container or std_id2 not in tracking_data_container:
                        continue

                    # 用 tracking_id 获取数据
                    # queries1 = torch.stack([d['query_feature'] for d in tracking_data_container[std_id1]])
                    # queries2 = torch.stack([d['query_feature'] for d in tracking_data_container[std_id2]])
                    # agg_query1 = torch.mean(queries1, dim=0)
                    # agg_query2 = torch.mean(queries2, dim=0)
                    # relation_query = (agg_query1 + agg_query2) / 2
                    # relation_query = relation_query.unsqueeze(0)

                    # 1. 获取数据 (保持不变)
                    queries1 = torch.stack([d['query_feature'] for d in tracking_data_container[std_id1]])  # [N1, D]
                    queries2 = torch.stack([d['query_feature'] for d in tracking_data_container[std_id2]])  # [N2, D]

                    # 2. 使用注意力模块融合 (替换原本的 mean + mean + add/2)
                    # 这一步会自动处理 N1 != N2 的情况，且通过学习到的权重聚合特征
                    # 如果是在训练阶段，确保 queries1/2 带有梯度
                    # 输出 relation_query 维度通常为 [D]
                    relation_query = self.relation_fusion(queries1, queries2)

                    # 3. 调整维度以适配后续代码 (原本你是 unsqueeze(0))
                    relation_query = relation_query.unsqueeze(0)

                    track_data1 = tracking_data_container[std_id1]
                    track_data2 = tracking_data_container[std_id2]

                    box1 = bbox_cxcywh_to_xyxy(track_data1[-1]['pred_bbox'].unsqueeze(0))
                    box2 = bbox_cxcywh_to_xyxy(track_data2[-1]['pred_bbox'].unsqueeze(0))
                    union_box = union_of_bboxes(box1.squeeze(0), box2.squeeze(0)).unsqueeze(0)

                    frame_idx1 = track_data1[-1]['frame_index']
                    frame_idx2 = track_data2[-1]['frame_index']
                    frame_index = max(frame_idx1, frame_idx2)
                    frame_indices = torch.tensor([frame_index], device=relation_query.device, dtype=torch.long)

                    conv_parts = []
                    # 这里的 orig_id1, orig_id2 是我们之前存入的 *annotation_id*
                    # 这确保了生成的文本 (f"For {orig_id1}-{orig_id2}...")
                    # 使用的是标注文件中的原始ID (例如 3, 4)
                    for orig_id1, orig_id2, text in conv_list:
                        conv_parts.append(f"For {orig_id1}-{orig_id2} is {text[0]}")
                    combined_conv = " and ".join(conv_parts).replace("and for", "and For")

                    all_region_features.append({
                        'feature': relation_query,
                        'box': union_box,
                        'indices': frame_indices
                    })
                    region_conversations.append(combined_conv)

                    if input_ids is None:
                        input_ids = object_interactions_input_ids
                    else:
                        input_ids = torch.cat([input_ids, object_interactions_input_ids.unsqueeze(0)], dim=0)

                # if not all_region_queries:
                #     losses[f'd{i}.loss_lmm_region'] = torch.sum(head_inputs_dict['hidden_states'][-i]) * 0
                #     continue
                if all_region_features:
                    # 3. 準備送入 LMM 的數據
                    each_query_lens = [len(f['feature']) for f in all_region_features]
                    try:
                        raw_features = torch.cat([f['feature'] for f in all_region_features], dim=0).unsqueeze(1)
                    except:
                        # print(all_region_features)
                        # print(batch_data_samples[0])
                        # print(tracking_data_container)
                        losses['loss_lmm_video'] = decoder_inputs_dict['memory'].sum() * 0.0
                        return losses

                    selected_boxes = torch.cat([f['box'] for f in all_region_features], dim=0).unsqueeze(1)

                    # --- 新增：拼接所有帧索引 ---
                    # all_frame_indices 的形状将是 (num_total_queries,)
                    # 值是 [0, bs-1] 范围内的帧索引
                    all_frame_indices = torch.cat([f['indices'] for f in all_region_features], dim=0)


                    # <-- MODIFIED: cross_attention_input 的準備現在基於拼接後的 query
                    # 這部分邏輯與原版類似，但作用的對象不同
                    cross_attention_input = None
                    if self.use_lmm_cross_attn:
                        # --- 修改：使用高级索引代替 repeat_interleave ---
                        # all_frame_indices 形状 (num_total_queries,)
                        # decoder_inputs_dict['valid_ratios'] 形状 (bs, 2)
                        # new_valid_ratios 形状将是 (num_total_queries, 2)
                        try:
                            new_valid_ratios = decoder_inputs_dict['valid_ratios'][all_frame_indices]
                        except:
                            all_frame_indices = slice(0)
                            new_valid_ratios = decoder_inputs_dict['valid_ratios'][all_frame_indices]
    
                        # decoder_inputs_dict['memory'] 形状 (bs, num_tokens, dim)
                        # new_memory 形状将是 (num_total_queries, num_tokens, dim)
                        new_memory = decoder_inputs_dict['memory'][all_frame_indices]
    
                        if decoder_inputs_dict['memory_mask'] is not None:
                            # decoder_inputs_dict['memory_mask'] 形状 (bs, num_tokens)
                            # new_memory_mask 形状将是 (num_total_queries, num_tokens)
                            new_memory_mask = decoder_inputs_dict['memory_mask'][all_frame_indices]
                        else:
                            new_memory_mask = decoder_inputs_dict['memory_mask']  # 保持 None
                        # --- 修改结束 ---
    
                        # selected_boxes 形状 (num_total_queries, 1, 4)
                        reference_points = box_xyxy_to_cxcywh(selected_boxes)
    
                        # new_valid_ratios 形状 (num_total_queries, 2)
                        # torch.cat(...) 形状 (num_total_queries, 4)
                        # ...[:, None] 形状 (num_total_queries, 1, 4)
                        valid_ratios_scaled = torch.cat(
                            [new_valid_ratios, new_valid_ratios], -1)[:, None]
    
                        # reference_points[:, :, None] 形状 (num_total_queries, 1, 1, 4)
                        # 乘法广播: (..., 1, 1, 4) * (..., 1, 4) -> (..., 1, 1, 4)
                        reference_points_input = \
                            reference_points[:, :, None] * valid_ratios_scaled
    
                        # reference_points_input[:, :, 0, :] 形状 (num_total_queries, 1, 4)
                        query_sine_embed = coordinate_to_encoding(
                            reference_points_input[:, :, 0, :])
                        # query_pos 形状 (num_total_queries, 1, dim)
                        query_pos = self.ref_point_head(query_sine_embed)
    
                        cross_attention_input = {
                            'query_pos': query_pos,
                            'memory': new_memory,
                            'memory_mask': new_memory_mask,
                            'spatial_shapes': decoder_inputs_dict['spatial_shapes'],  # batch size irrelevant
                            'level_start_index': decoder_inputs_dict['level_start_index'],  # batch size irrelevant
                            'reference_points_input': reference_points_input,
                            'half': False,
                        }
    
    
                    # 2.1 視覺投影
                    projected_features = self.region_connector(raw_features)  # (num_regions, lmm_dim)
    
                    # 2.2 注入位置編碼
                    pos_embed = gen_sineembed_for_position(selected_boxes)
                    pos_embed_projected = self.region_connector.forward_pos(pos_embed).half()
                    final_features = projected_features + pos_embed_projected
    
                    # 最終的 image_queries 張量
                    image_queries = final_features  # (num_regions, 1, lmm_dim)
    
                    # 4. 準備 LMM 的文本輸入
                    # <-- MODIFIED: 直接使用我們上面收集的 region_conversations
    
                    # self.lmm_tokenizer.padding_side = "right"
    
                    # ... 後續的 padding 和 attention mask 生成邏輯與原版相同 ...
                    # 假设 IGNORE_INDEX 已经定义，例如：
                    # IGNORE_INDEX = -100
    
                    if self.lmm_tokenizer.pad_token_id is None:
                        # self.tokenizer.pad_token_id = self.tokenizer.eos_token_id  # FIXME: this could only be triggered for llama3 model.
                        self.lmm_tokenizer.pad_token_id = 0  # This gets the best result. Don't know why.
    
                    labels = self.lmm_tokenizer(
                        region_conversations,
                        return_tensors="pt",
                        padding="longest",
                        truncation=True,
                        max_length=self.lmm_tokenizer.model_max_length
                    )
    
                    labels = labels['input_ids']
    
                    try:
                        if len(input_ids.shape) != 2:
                            input_ids = input_ids.unsqueeze(0)
                        input_ids = torch.nn.utils.rnn.pad_sequence(
                            input_ids,
                            batch_first=True,
                            padding_value=self.lmm_tokenizer.pad_token_id)
                        if len(labels.shape) != 2:
                            labels = labels.unsqueeze(0)
                        labels = torch.nn.utils.rnn.pad_sequence(labels,
                                                                 batch_first=True,
                                                                 padding_value=IGNORE_INDEX)
    
                    except:
                        print(input_ids)
                        print(labels)
                        print(222)
                        exit()
    
                    # --- (开始修改) ---
                    # 替换你原来的 input_ids = input_ids[:, :50] 和 labels = labels[:, :50]
    
                    # --- (开始修改) ---
    
                    # 1. 定义目标长度和 Batch Size
                    target_len = 50
                    batch_size = input_ids.shape[0]  # 假设二者的 batch_size 始终一致
    
                    # --- 2. 独立处理 input_ids ---
                    current_len_inputs = input_ids.shape[1]
    
                    # 创建目标 tensor
                    padded_input_ids = torch.full(
                        (batch_size, target_len),
                        self.lmm_tokenizer.pad_token_id,
                        dtype=input_ids.dtype,
                        device=input_ids.device
                    )
    
                    # 计算 input_ids 的复制长度 (截断或填充)
                    copy_len_inputs = min(current_len_inputs, target_len)
    
                    # 复制数据
                    padded_input_ids[:, :copy_len_inputs] = input_ids[:, :copy_len_inputs]
    
                    # --- 3. 独立处理 labels ---
                    current_len_labels = labels.shape[1]
    
                    # 创建目标 tensor
                    padded_labels = torch.full(
                        (batch_size, target_len),
                        IGNORE_INDEX,
                        dtype=labels.dtype,
                        device=labels.device
                    )
    
                    # 计算 labels 的复制长度 (截断或填充)
                    copy_len_labels = min(current_len_labels, target_len)
    
                    # 复制数据
                    padded_labels[:, :copy_len_labels] = labels[:, :copy_len_labels]
    
                    # --- 4. 覆盖原始变量 ---
                    input_ids = padded_input_ids
                    labels = padded_labels
    
                    attention_mask = input_ids.ne(self.lmm_tokenizer.pad_token_id)
                    lmm_input_dict = dict(
                        input_ids=input_ids,
                        labels=labels,
                        attention_mask=attention_mask,
                    )
    
                    lmm_input_dict['input_ids'] = lmm_input_dict['input_ids'].to(image_queries.device)
                    lmm_input_dict['labels'] = lmm_input_dict['labels'].to(image_queries.device)
                    lmm_input_dict['attention_mask'] = lmm_input_dict['attention_mask'].to(image_queries.device)
                    lmm_input_dict['image_queries'] = image_queries
                    lmm_input_dict['query_masks'] = torch.ones((len(input_ids), 1), device=image_queries.device,
                                                               dtype=torch.bool)
    
                    lmm_input_dict['cross_attention_input'] = cross_attention_input
                    lmm_input_dict['each_query_lens'] = each_query_lens
    
                    # lmm_input_dict['image_queries'] = image_queries
                    # <-- MODIFIED: query_masks 需要反映每個 instance 的 query 數量
                    # 這裡需要一個更複雜的 masking 機制，或者在 LMM 內部處理
                    # 簡單起見，我們先假設 LMM 可以通過 attention mask 處理變長輸入
                    lmm_input_dict['query_masks'] = torch.ones((len(input_ids), image_queries.shape[0]),
                                                               device=image_queries.device, dtype=torch.bool)
                    # ...
    
                    # self.lmm.eval()
                    with autocast(enabled=True):
                        loss_lmm = self.lmm.tracking_forward(**lmm_input_dict)
                    losses[f'd{i}.loss_lmm_region'] = loss_lmm.loss * self.lmm_region_loss_weight
                else:
                    losses[f'd{i}.loss_lmm_region'] = decoder_inputs_dict['memory'].sum() * 0.0

            if self.use_p5_input:
                # ---------------------------------------------------------------------------------
                # 步驟 1: 準備文字輸入 (影片級別的總結)
                # ---------------------------------------------------------------------------------
                lmm_input_dict = dict()
                # 從第一個 data_sample 中獲取整個影片的總結性描述
                summary = batch_data_samples[0].get('summary', None)

                # 檢查是否有提供總結性描述
                if summary:
                    # 將單個 summary 的 input_id 和 label 構造成 batch=1 的形式
                    input_ids = video_describe_input_ids.unsqueeze(0)

                    labels = self.lmm_tokenizer(
                        summary,
                        return_tensors="pt",
                        padding="longest",
                        truncation=True,
                        max_length=self.lmm_tokenizer.model_max_length
                    )
                    labels = labels['input_ids']

                    # 使用 tokenizer 的 pad_token_id 進行填充
                    if self.lmm_tokenizer.pad_token_id is None:
                        # self.lmm_tokenizer.pad_token_id = self.lmm_tokenizer.eos_token_id
                        self.lmm_tokenizer.pad_token_id = 0  # 根據原始碼註釋保留

                    input_ids = torch.nn.utils.rnn.pad_sequence(
                        input_ids,
                        batch_first=True,
                        padding_value=self.lmm_tokenizer.pad_token_id)
                    labels = torch.nn.utils.rnn.pad_sequence(labels,
                                                             batch_first=True,
                                                             padding_value=IGNORE_INDEX)

                    # 根據模型設定的最大長度進行截斷
                    input_ids = input_ids[:, :self.lmm_max_token_length]
                    labels = labels[:, :self.lmm_max_token_length]
                    # 1. 定义目标长度和 Batch Size
                    target_len = 50
                    batch_size = input_ids.shape[0]  # 假设二者的 batch_size 始终一致

                    # --- 2. 独立处理 input_ids ---
                    current_len_inputs = input_ids.shape[1]

                    # 创建目标 tensor
                    padded_input_ids = torch.full(
                        (batch_size, target_len),
                        self.lmm_tokenizer.pad_token_id,
                        dtype=input_ids.dtype,
                        device=input_ids.device
                    )

                    # 计算 input_ids 的复制长度 (截断或填充)
                    copy_len_inputs = min(current_len_inputs, target_len)

                    # 复制数据
                    padded_input_ids[:, :copy_len_inputs] = input_ids[:, :copy_len_inputs]

                    # --- 3. 独立处理 labels ---
                    current_len_labels = labels.shape[1]

                    # 创建目标 tensor
                    padded_labels = torch.full(
                        (batch_size, target_len),
                        IGNORE_INDEX,
                        dtype=labels.dtype,
                        device=labels.device
                    )

                    # 计算 labels 的复制长度 (截断或填充)
                    copy_len_labels = min(current_len_labels, target_len)

                    # 复制数据
                    padded_labels[:, :copy_len_labels] = labels[:, :copy_len_labels]

                    # --- 4. 覆盖原始变量 ---
                    input_ids = padded_input_ids
                    labels = padded_labels


                    attention_mask = input_ids.ne(self.lmm_tokenizer.pad_token_id)

                    # 填充 LMM 輸入字典
                    lmm_input_dict['input_ids'] = input_ids.to(decoder_inputs_dict['memory'].device)
                    lmm_input_dict['labels'] = labels.to(decoder_inputs_dict['memory'].device)
                    lmm_input_dict['attention_mask'] = attention_mask.to(decoder_inputs_dict['memory'].device)
                else:
                    # 如果沒有 summary 或格式不對，則無法計算此損失，直接返回
                    losses['loss_lmm_video'] = torch.tensor(0.0, device=decoder_inputs_dict['memory'].device)
                    # 或者 continue/return，取決於後續流程
                    # 為了避免後續程式碼出錯，這裡我們直接跳過 LMM forward
                    pass

                # ---------------------------------------------------------------------------------
                # 步驟 2: 準備視覺輸入 (拼接所有幀的特徵圖)
                # ---------------------------------------------------------------------------------
                # 初始化融合特征 (F_{i-1})，对应论文中的历史记忆
                fused_feature = None

                # 迭代 batch 中的每一幀來提取特徵
                for i in range(len(decoder_inputs_dict['memory'])):
                    frame_feature = None
                    # --- 開始: 提取單幀特徵 (保持原有邏輯不變) ---
                    if not self.use_p4_input:
                        # 只使用 P5 特徵
                        p5_feature_map = decoder_inputs_dict['memory'][i][decoder_inputs_dict['level_start_index'][-1]:]
                        H, W = int(decoder_inputs_dict['spatial_shapes'][-1][0].data), int(
                            decoder_inputs_dict['spatial_shapes'][-1][1].data)

                        p5_feature_map = p5_feature_map.reshape(H, W, decoder_inputs_dict['memory'].shape[-1]).permute(
                            2, 0, 1)
                        # 根據 valid_ratios 裁切有效區域
                        p5_feature_map = p5_feature_map[:,
                                         :int(torch.round(H * decoder_inputs_dict['valid_ratios'][i, -2, 1])),
                                         :int(torch.round(W * decoder_inputs_dict['valid_ratios'][i, -2, 0]))]
                        # 雙線性插值到固定的特徵圖大小
                        p5_feature_map = \
                            F.interpolate(p5_feature_map[None], size=(self.feature_map_size, self.feature_map_size),
                                          mode='bilinear')[0]

                        p5_feature_map = self.connector([p5_feature_map.permute(1, 2, 0)]).flatten(0, 1)
                        # 加上 2D 位置編碼
                        p5_feature_map = p5_feature_map + self.connector.forward_pos(
                            gen_sineembed_for_position_2d(self.grid_box.to(p5_feature_map.device)))

                        frame_feature = p5_feature_map
                    else:
                        # 同時使用 P4 和 P5 特徵
                        # 處理 P5
                        p5_feature_map = decoder_inputs_dict['memory'][i][decoder_inputs_dict['level_start_index'][-1]:]
                        H, W = int(decoder_inputs_dict['spatial_shapes'][-1][0].data), int(
                            decoder_inputs_dict['spatial_shapes'][-1][1].data)
                        p5_feature_map = p5_feature_map.reshape(H, W, decoder_inputs_dict['memory'].shape[-1]).permute(
                            2, 0, 1)
                        p5_feature_map = p5_feature_map[:,
                                         :int(torch.round(H * decoder_inputs_dict['valid_ratios'][i, -2, 1])),
                                         :int(torch.round(W * decoder_inputs_dict['valid_ratios'][i, -2, 0]))]
                        p5_feature_map = F.interpolate(p5_feature_map[None], size=(20, 20), mode='bilinear')[0]
                        p5_feature_map = self.connector([p5_feature_map.permute(1, 2, 0)]).flatten(0, 1)
                        p5_feature_map = p5_feature_map + self.connector.forward_pos(
                            gen_sineembed_for_position_2d(self.p5_grid_box.to(p5_feature_map.device)))

                        # 處理 P4
                        p4_feature_map = decoder_inputs_dict['memory'][i][decoder_inputs_dict['level_start_index'][-2]:
                                                                          decoder_inputs_dict['level_start_index'][-1]]
                        H, W = int(decoder_inputs_dict['spatial_shapes'][-2][0].data), int(
                            decoder_inputs_dict['spatial_shapes'][-2][1].data)
                        p4_feature_map = p4_feature_map.reshape(H, W, decoder_inputs_dict['memory'].shape[-1]).permute(
                            2, 0, 1)
                        p4_feature_map = p4_feature_map[:,
                                         :int(torch.round(H * decoder_inputs_dict['valid_ratios'][i, -2, 1])),
                                         :int(torch.round(W * decoder_inputs_dict['valid_ratios'][i, -2, 0]))]
                        p4_feature_map = \
                            F.interpolate(p4_feature_map[None], size=(self.feature_map_size, self.feature_map_size),
                                          mode='bilinear')[0]
                        p4_feature_map = self.connector([p4_feature_map.permute(1, 2, 0)]).flatten(0, 1)
                        p4_feature_map = p4_feature_map + self.connector.forward_pos(
                            gen_sineembed_for_position_2d(self.grid_box.to(p4_feature_map.device)))

                        # 將 P4 和 P5 特徵與分隔符拼接
                        frame_feature = torch.cat([p5_feature_map, self.image_seperate.weight, p4_feature_map])
                    # --- 結束: 提取單幀特徵 ---

                    # ==============================================================================
                    # 核心修改：视频融合 - 时序上下文的递归聚合 (Recursive Aggregation)
                    # ==============================================================================

                    # 1. 获取全局帧特征 f_i
                    # frame_feature 是 spatial tokens，我们需要将其池化为全局特征向量
                    # Shape: [N_tokens, Dim] -> [1, 1, Dim] (Batch=1, Seq=1, Dim) 适配 MultiheadAttention
                    f_i = frame_feature.unsqueeze(0).half()

                    # 2. 递归更新
                    if fused_feature is None:
                        # 第一帧：初始化记忆库 F_0 = f_0
                        fused_feature = f_i
                    else:
                        # 后续帧：F_i = Norm(F_{i-1} + MHA(Q=F_{i-1}, K=f_i, V=f_i))

                        # Query: 历史融合特征 F_{i-1} (试图在当前帧寻找与历史相关的信息)
                        # Key/Value: 当前帧特征 f_i
                        attn_out, _ = self.video_fusion_mha(query=fused_feature, key=f_i, value=f_i)

                        # 残差连接 + 层归一化
                        fused_feature = self.video_fusion_norm(fused_feature + attn_out)

                    # 注意：不再需要 video_features_list.append，因为我们是实时更新 fused_feature

                # ==============================================================================
                # 构造最终查询向量
                # ==============================================================================

                # fused_feature 现在的形状是 [1, 1, Dim]，包含了整个视频序列的融合信息
                # image_queries 期望是一个 list，包含最终的特征张量
                # 我们将其 squeeze 掉 batch 维度 (变为 [1, Dim]) 或者保持原样，取决于后续 LMM 的输入要求
                # 此处假设需要变为 [1, Dim] (sequence length, embedding dim)
                image_queries = [fused_feature.squeeze(0)]

                query_masks = [torch.ones((len(image_queries[0])), device=image_queries[0].device, dtype=torch.bool)]

                # each_query_lens = [len(image_queries[0])]
                each_query_lens = [1]  # 融合后只剩这一个全局特征向量
                lmm_input_dict['each_query_lens'] = each_query_lens

                # ---------------------------------------------------------------------------------
                # 步驟 3: 準備 Cross-Attention 輸入 (可選)
                # ---------------------------------------------------------------------------------
                cross_attention_input = None
                if self.use_image_level_cross_attn:
                    pass

                # ---------------------------------------------------------------------------------
                # 步驟 4: 執行 LMM 前向傳播並計算損失
                # ---------------------------------------------------------------------------------
                if 'input_ids' in lmm_input_dict:
                    lmm_input_dict['image_queries'] = image_queries[0]
                    lmm_input_dict['query_masks'] = query_masks
                    lmm_input_dict['cross_attention_input'] = cross_attention_input

                    # 確保 LMM 在評估模式
                    # self.lmm.eval()
                    with autocast(enabled=True):
                        loss_lmm = self.lmm.tracking_forward(**lmm_input_dict)

                    # 將影片級別的語言損失加入總損失字典
                # losses['loss_lmm_video'] = loss_lmm.loss * self.lmm_image_loss_weight
                losses['loss_lmm_image'] = loss_lmm.loss * self.lmm_image_loss_weight
        return losses

    def _prepare_tracking_lmm_prompt_ids(self, prompt_1d: Tensor,
                                         device: torch.device) -> Tensor:
        """Align prompt token layout with training (truncate + pad to length 50)."""
        if self.lmm_tokenizer.pad_token_id is None:
            self.lmm_tokenizer.pad_token_id = 0
        input_ids = prompt_1d.unsqueeze(0).to(device=device, dtype=torch.long)
        input_ids = input_ids[:, :self.lmm_max_token_length]
        target_len = 50
        padded = torch.full(
            (1, target_len),
            self.lmm_tokenizer.pad_token_id,
            dtype=torch.long,
            device=device)
        copy_len = min(input_ids.shape[1], target_len)
        padded[:, :copy_len] = input_ids[:, :copy_len]
        return padded

    def _tensorize_generation_output(self, output) -> Tensor:
        if hasattr(output, 'sequences'):
            return output.sequences
        return output

    def _tokenize_readable_prompts(self):
        """Tokenize the human-readable 0.H.1 prompt strings via ``self.lmm_tokenizer``.

        The detector has historically used opaque Qwen2 token-ID tensors
        (``object_describe_input_ids`` etc.) to drive tracking inference; those
        tensors encode exactly the minimalist instructions documented in
        ``mmdet/datasets/prompts.py``. Tokenizing the strings here lets us
        audit that the two representations agree and provides a forward path to
        building prompts dynamically (e.g. with ``<past_description>`` filled
        from the recursive linguistic memory buffer). This does NOT change the
        default forward path, which still consumes the legacy tensors for
        backward compatibility with trained checkpoints.
        """
        from mmdet.datasets.prompts import (VIDEO_LEVEL_QUERY,
                                            INSTANCE_LEVEL_QUERY_TEMPLATE,
                                            INTERACTION_DEDUCTION_PROMPT)
        self._readable_prompt_ids = {}
        try:
            for name, text in (
                ('video_describe', VIDEO_LEVEL_QUERY),
                ('object_describe',
                 INSTANCE_LEVEL_QUERY_TEMPLATE.format(idx=1)),
                ('object_interactions', INTERACTION_DEDUCTION_PROMPT),
            ):
                enc = self.lmm_tokenizer(text, add_special_tokens=False,
                                         return_tensors='pt')
                self._readable_prompt_ids[name] = enc['input_ids'][0]
        except Exception:
            # Tokenization is best-effort auditing; never block model init.
            self._readable_prompt_ids = {}

    def _run_lmm_predict_outputs(self, sample, video_fused_feature,
                                 tracking_data_container) -> None:
        """Decode LMM outputs after video tracking (video summary + optional per-track captions)."""
        sample.lmm_video_caption = None
        sample.lmm_track_captions = {}

        if self.lmm is None:
            return

        device = next(self.lmm.parameters()).device
        max_new_tokens = getattr(self, 'lmm_max_new_tokens', 256)
        gen_kw = {
            'max_new_tokens': max_new_tokens,
            'do_sample': False,
            'use_cache': True,
        }

        was_training = self.lmm.training
        self.lmm.eval()

        try:
            with torch.inference_mode():
                with autocast(enabled=self.use_autocast):
                    if self.use_p5_input and video_fused_feature is not None:
                        prompt = self._prepare_tracking_lmm_prompt_ids(
                            video_describe_input_ids.to(device=device, dtype=torch.long),
                            device)
                        iq = video_fused_feature.squeeze(0).half()
                        qmask = [
                            torch.ones(
                                (iq.shape[0],),
                                device=device,
                                dtype=torch.bool)
                        ]
                        gen_out = self.lmm.tracking_generate(
                            input_ids=prompt,
                            image_queries=iq,
                            query_masks=qmask,
                            cross_attention_input=None,
                            each_query_lens=[1],
                            **gen_kw,
                        )
                        ids = self._tensorize_generation_output(gen_out)
                        sample.lmm_video_caption = self.lmm_tokenizer.decode(
                            ids[0], skip_special_tokens=True).strip()

                    if (self.num_region_caption > 0 and hasattr(self, 'region_connector')
                            and tracking_data_container):
                        captions = {}
                        for tid in sorted(tracking_data_container.keys()):
                            td = tracking_data_container[tid]
                            if not td:
                                continue
                            fused = self.instance_fusion(
                                torch.stack([d['query_feature'] for d in td]))
                            raw = fused.unsqueeze(0).unsqueeze(0).half()
                            pred = td[-1]['pred_bbox']
                            box = bbox_cxcywh_to_xyxy(pred.unsqueeze(0)).unsqueeze(1).to(
                                raw.device)
                            proj = self.region_connector(raw)
                            pos_e = gen_sineembed_for_position(box)
                            pos_p = self.region_connector.forward_pos(pos_e).half()
                            img_q = proj + pos_p
                            prompt = self._prepare_tracking_lmm_prompt_ids(
                                object_describe_input_ids.to(
                                    device=device, dtype=torch.long),
                                device)
                            qmask = [
                                torch.ones(
                                    (img_q.shape[0],),
                                    device=device,
                                    dtype=torch.bool)
                            ]
                            gen_out = self.lmm.tracking_generate(
                                input_ids=prompt,
                                image_queries=img_q,
                                query_masks=qmask,
                                cross_attention_input=None,
                                each_query_lens=[1],
                                **gen_kw,
                            )
                            ids = self._tensorize_generation_output(gen_out)
                            captions[int(tid)] = self.lmm_tokenizer.decode(
                                ids[0], skip_special_tokens=True).strip()
                        sample.lmm_track_captions = captions
        finally:
            if was_training:
                self.lmm.train()

    def predict(self, batch_inputs, batch_data_samples, rescale: bool = True):
        """
        修改后的预测函数，兼容单帧图像批处理和视频序列（TrackDataSample）。
        补全了根据 Loss 函数提取多模态融合特征以及适配 Sort/OCSort 的追踪器逻辑。
        """
        # ==================================================================== #
        # 1. 判断输入类型：是视频序列还是图像批次
        # ==================================================================== #
        is_video_input = len(batch_data_samples) == 1 and isinstance(
            batch_data_samples[0], TrackDataSample)

        if is_video_input:
            track_sample = batch_data_samples[0]
            frame_data_samples = track_sample.video_data_samples

            self.tracker.reset()

            if batch_inputs.dim() == 5 and batch_inputs.size(0) == 1:
                batch_inputs = batch_inputs.squeeze(0)

            text_prompt_for_video = track_sample.get('text', 'Detect all objects that should be detected in the image')
            if isinstance(text_prompt_for_video, list):
                text_prompt_for_video = '. '.join(text_prompt_for_video)

            text_prompts = [text_prompt_for_video] * len(batch_inputs)

            enhanced_prompt = track_sample.get('caption_prompt', None)
            tokens_positive = track_sample.get('tokens_positive', None)

            enhanced_text_prompts = [enhanced_prompt] * len(batch_inputs)
            tokens_positives = [tokens_positive] * len(batch_inputs)
            is_rec_tasks = [tokens_positive == -1] * len(batch_inputs)

            frame_data_samples[0].batch_input_shape = batch_data_samples[0].batch_input_shape
            frame_data_samples[0].pad_shape = batch_data_samples[0].pad_shape

            processing_samples = frame_data_samples
        else:
            text_prompts = []
            enhanced_text_prompts = []
            tokens_positives = []
            is_rec_tasks = []
            for data_sample in batch_data_samples:
                text_prompts.append(data_sample.text)
                enhanced_text_prompts.append(data_sample.get('caption_prompt', None))
                tokens_positive = data_sample.get('tokens_positive', None)
                is_rec_tasks.append(tokens_positive == -1)
                tokens_positives.append(tokens_positive)

            processing_samples = batch_data_samples

        # ==================================================================== #
        # 2. 统一的特征提取和模型推理流程
        # ==================================================================== #

        if 'custom_entities' in processing_samples[0]:
            custom_entities = processing_samples[0].custom_entities
        else:
            custom_entities = False

        if len(set(text_prompts)) == 1:
            _positive_maps_and_prompts = [
                                             self.get_tokens_positive_and_prompts(
                                                 text_prompts, custom_entities, enhanced_text_prompts[0],
                                                 tokens_positives[0])
                                         ] * len(processing_samples)
        else:
            _positive_maps_and_prompts = [
                self.get_tokens_positive_and_prompts(
                    text_prompt, True, enhanced_text_prompt, tokens_positive)
                for text_prompt, enhanced_text_prompt, tokens_positive in zip(
                    text_prompts, enhanced_text_prompts, tokens_positives)
            ]
        token_positive_maps, text_prompts, _, entities = zip(*_positive_maps_and_prompts)

        visual_feats = self.extract_feat(batch_inputs)

        # [ 新增 ] 动态初始化 LMM 的时序融合记忆库和追踪容器
        tracking_data_container = defaultdict(list)
        video_fused_feature = None

        if isinstance(text_prompts[0], list) and not is_video_input:
            assert len(batch_inputs) == 1
            count = 0
            results_list = []
            entities = [[item for lst in entities[0] for item in lst]]

            for b in range(len(text_prompts[0])):
                text_prompts_once = [text_prompts[0][b]]
                token_positive_maps_once = token_positive_maps[0][b]
                text_dict = self.language_model(text_prompts_once)
                if self.text_feat_map is not None:
                    text_dict['embedded'] = self.text_feat_map(text_dict['embedded'])

                processing_samples[0].token_positive_map = token_positive_maps_once
                head_inputs_dict, _ = self.forward_transformer(
                    copy.deepcopy(visual_feats), text_dict, processing_samples)

                pred_instances = self.bbox_head.predict(
                    **head_inputs_dict,
                    rescale=rescale,
                    batch_data_samples=processing_samples)[0]

                if len(pred_instances) > 0:
                    pred_instances.labels += count
                count += len(token_positive_maps_once)
                results_list.append(pred_instances)

        elif is_video_input:
            count = 0
            results_list = []
            entities = [[item for lst in entities for item in lst]]
            entities = entities[0]

            text_prompts_once = text_prompts[0]
            token_positive_maps_once = token_positive_maps[0]

            text_dict = self.language_model(text_prompts_once)
            if self.text_feat_map is not None:
                text_dict['embedded'] = self.text_feat_map(text_dict['embedded'])

            for idx in range(len(batch_inputs)):
                processing_samples[idx].token_positive_map = token_positive_maps[idx][0]
                processing_samples[idx].batch_input_shape = processing_samples[0].batch_input_shape
                processing_samples[idx].pad_shape = processing_samples[0].pad_shape

                current_visual_feats = []
                for i in range(len(visual_feats)):
                    current_visual_feats.append(visual_feats[i][idx:idx + 1])

                head_inputs_dict, decoder_inputs_dict = self.forward_transformer(
                    copy.deepcopy(current_visual_feats), text_dict, [processing_samples[idx]])

                pred_instances = self.bbox_head.predict(
                    **head_inputs_dict,
                    rescale=rescale,
                    batch_data_samples=[processing_samples[idx]])[0]

                if len(pred_instances) > 0:
                    pred_instances.labels += count
                count += len(token_positive_maps_once)
                results_list.append(pred_instances)

                if len(pred_instances) == 0:
                    empty_pt = InstanceData()
                    empty_pt.instances_id = torch.zeros(0, dtype=torch.long)
                    empty_pt.bboxes = torch.zeros(0, 4)
                    empty_pt.scores = torch.zeros(0)
                    processing_samples[idx].pred_track_instances = empty_pt
                    continue

                det_bboxes = pred_instances.bboxes.cpu()
                det_labels = pred_instances.labels.cpu()
                scores = pred_instances.scores.cpu()

                # ========================== [ 核心修正 1 ] ==========================
                # 根据您提供的 SortTracker, valid_inds = bboxes[:, -1] > self.obj_score_thr
                # 需要 BBox 维度为 5 维 (x1, y1, x2, y2, score)。同时 OCSort 也要求传入 score 参数
                if det_bboxes.shape[1] == 4:
                    det_bboxes_with_scores = torch.cat([det_bboxes, scores.unsqueeze(1)], dim=1)
                else:
                    det_bboxes_with_scores = det_bboxes

                track_bboxes, track_labels, track_ids = self.tracker.track(
                    img=batch_inputs,
                    img_metas=processing_samples[idx],
                    model=self,
                    bboxes=det_bboxes_with_scores,  # 传入拼接了 Score 的 [N, 5] 张量
                    labels=det_labels,
                    frame_id=idx,
                    rescale=rescale,
                    score=scores.numpy()  # 兼容 OCSORT
                )

                # 将其还原为 4 维以兼容 outs2results
                track_bboxes_coord = track_bboxes[:, :4]
                # ====================================================================

                pred_track = InstanceData()
                if isinstance(track_ids, torch.Tensor):
                    tid = track_ids.flatten().long()
                else:
                    tid = torch.from_numpy(np.asarray(track_ids)).flatten().long()
                valid = tid > -1
                pred_track.instances_id = tid[valid].cpu()
                pred_track.bboxes = track_bboxes_coord[valid].cpu()
                if track_bboxes.shape[1] > 4:
                    pred_track.scores = track_bboxes[valid, 4].cpu().float()
                else:
                    pred_track.scores = torch.ones(
                        pred_track.bboxes.shape[0], dtype=torch.float32)
                processing_samples[idx].pred_track_instances = pred_track

                # ========================== [ 核心修正 2 ] ==========================
                # 镜像 loss 函数的行为，在预测阶段聚合 tracking 实例特征与视频全局特征以支持 LMM 预测
                if self.lmm is not None:
                    # [2.1] 提取当前帧视频特征以供 LMM 时序融合
                    if self.use_p5_input:
                        if not self.use_p4_input:
                            p5_feature_map = decoder_inputs_dict['memory'][0][
                                decoder_inputs_dict['level_start_index'][-1]:]
                            H, W = int(decoder_inputs_dict['spatial_shapes'][-1][0].data), int(
                                decoder_inputs_dict['spatial_shapes'][-1][1].data)
                            p5_feature_map = p5_feature_map.reshape(H, W,
                                                                    decoder_inputs_dict['memory'].shape[-1]).permute(2,
                                                                                                                     0,
                                                                                                                     1)
                            p5_feature_map = p5_feature_map[
                                :, :int(torch.round(H * decoder_inputs_dict['valid_ratios'][0, -2, 1])),
                                :int(torch.round(W * decoder_inputs_dict['valid_ratios'][0, -2, 0]))]
                            p5_feature_map = \
                            F.interpolate(p5_feature_map[None], size=(self.feature_map_size, self.feature_map_size),
                                          mode='bilinear')[0]
                            p5_feature_map = self.connector([p5_feature_map.permute(1, 2, 0)]).flatten(0, 1)
                            p5_feature_map = p5_feature_map + self.connector.forward_pos(
                                gen_sineembed_for_position_2d(self.grid_box.to(p5_feature_map.device)))
                            frame_feature = p5_feature_map
                        else:
                            # 处理 P5 + P4 双输入
                            p5_feature_map = decoder_inputs_dict['memory'][0][
                                decoder_inputs_dict['level_start_index'][-1]:]
                            H, W = int(decoder_inputs_dict['spatial_shapes'][-1][0].data), int(
                                decoder_inputs_dict['spatial_shapes'][-1][1].data)
                            p5_feature_map = p5_feature_map.reshape(H, W,
                                                                    decoder_inputs_dict['memory'].shape[-1]).permute(2,
                                                                                                                     0,
                                                                                                                     1)
                            p5_feature_map = p5_feature_map[
                                :, :int(torch.round(H * decoder_inputs_dict['valid_ratios'][0, -2, 1])),
                                :int(torch.round(W * decoder_inputs_dict['valid_ratios'][0, -2, 0]))]
                            p5_feature_map = F.interpolate(p5_feature_map[None], size=(20, 20), mode='bilinear')[0]
                            p5_feature_map = self.connector([p5_feature_map.permute(1, 2, 0)]).flatten(0, 1)
                            p5_feature_map = p5_feature_map + self.connector.forward_pos(
                                gen_sineembed_for_position_2d(self.p5_grid_box.to(p5_feature_map.device)))

                            p4_feature_map = decoder_inputs_dict['memory'][0][
                                decoder_inputs_dict['level_start_index'][-2]:decoder_inputs_dict['level_start_index'][
                                    -1]]
                            H, W = int(decoder_inputs_dict['spatial_shapes'][-2][0].data), int(
                                decoder_inputs_dict['spatial_shapes'][-2][1].data)
                            p4_feature_map = p4_feature_map.reshape(H, W,
                                                                    decoder_inputs_dict['memory'].shape[-1]).permute(2,
                                                                                                                     0,
                                                                                                                     1)
                            p4_feature_map = p4_feature_map[
                                :, :int(torch.round(H * decoder_inputs_dict['valid_ratios'][0, -2, 1])),
                                :int(torch.round(W * decoder_inputs_dict['valid_ratios'][0, -2, 0]))]
                            p4_feature_map = \
                            F.interpolate(p4_feature_map[None], size=(self.feature_map_size, self.feature_map_size),
                                          mode='bilinear')[0]
                            p4_feature_map = self.connector([p4_feature_map.permute(1, 2, 0)]).flatten(0, 1)
                            p4_feature_map = p4_feature_map + self.connector.forward_pos(
                                gen_sineembed_for_position_2d(self.grid_box.to(p4_feature_map.device)))
                            frame_feature = torch.cat([p5_feature_map, self.image_seperate.weight, p4_feature_map])

                        f_i = frame_feature.unsqueeze(0).half()
                        if video_fused_feature is None:
                            video_fused_feature = f_i
                        else:
                            attn_out, _ = self.video_fusion_mha(query=video_fused_feature, key=f_i, value=f_i)
                            video_fused_feature = self.video_fusion_norm(video_fused_feature + attn_out)

                    # [2.2] 收集实例查询特征 mapping 到 track id
                    # 通过 L2 距离匹配 Track Bbox 与原目标 Query (因为 tracking 有过滤，所以需要映射)
                    if track_bboxes_coord.shape[0] > 0 and det_bboxes.shape[0] > 0:
                        device = head_inputs_dict['hidden_states'][-1][0].device
                        track_bboxes_device = track_bboxes_coord.to(device)
                        det_bboxes_device = det_bboxes.to(device)

                        # 查找每个 track box 对应的原始检测框索引
                        dists = torch.cdist(track_bboxes_device, det_bboxes_device)
                        min_dists, min_indices = dists.min(dim=1)

                        for t_idx, t_id in enumerate(track_ids):
                            t_id_val = t_id.item()
                            if t_id_val == -1 or min_dists[t_idx].item() > 1e-3:
                                continue  # 如果差异过大可能是 OCR 找回的遮挡框，无当前帧特征直接跳过

                            match_query_idx = min_indices[t_idx].item()
                            query_feat = head_inputs_dict['hidden_states'][-1][0][match_query_idx]

                            tracking_data_container[t_id_val].append({
                                'query_feature': query_feat,
                                'pred_bbox': box_xyxy_to_cxcywh(track_bboxes_coord[t_idx].unsqueeze(0))[0].to(device),
                                'frame_index': idx
                            })
                # ====================================================================

                if hasattr(torch, 'cuda') and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # 将特征提取容器附着到批样本上，并运行 LMM 解码得到可读文本
            if self.lmm is not None:
                processing_samples[0].tracking_data_container = tracking_data_container
                processing_samples[0].video_fused_feature = video_fused_feature
                self._run_lmm_predict_outputs(processing_samples[0],
                                              video_fused_feature,
                                              tracking_data_container)

        else:
            text_dict = self.language_model(list(text_prompts))
            if self.text_feat_map is not None:
                text_dict['embedded'] = self.text_feat_map(text_dict['embedded'])

            for i, data_sample in enumerate(processing_samples):
                data_sample.token_positive_map = token_positive_maps[i]

            head_inputs_dict, _ = self.forward_transformer(
                visual_feats, text_dict, processing_samples)

            results_list = self.bbox_head.predict(
                **head_inputs_dict,
                rescale=rescale,
                batch_data_samples=processing_samples)

        # ==================================================================== #
        # 3. 后处理：将预测结果附加到数据样本中
        # ==================================================================== #
        for i, (data_sample, pred_instances, entity, is_rec_task) in enumerate(zip(
                processing_samples, results_list, entities, is_rec_tasks)):

            if len(pred_instances) > 0:
                label_names = []
                for label in pred_instances.labels:
                    if is_rec_task:
                        label_names.append(text_prompts[i])
                        continue
                    if label >= len(entity):
                        warnings.warn(
                            'The unexpected output indicates an issue with '
                            'named entity recognition. You can try '
                            'setting custom_entities=True and running '
                            'again to see if it helps.')
                        label_names.append('unobject')
                    else:
                        label_names.append(entity[label])
                pred_instances.label_names = label_names

                if is_rec_task:
                    H, W = data_sample.ori_shape
                    bias = 0
                    if 'left' in data_sample.text:
                        centers = (pred_instances.bboxes[:, 2] + pred_instances.bboxes[:, 0]) / 2 / W
                        bias = bias + (1 - centers) * 0.7 + 1
                    if 'right' in data_sample.text:
                        centers = (pred_instances.bboxes[:, 2] + pred_instances.bboxes[:, 0]) / 2 / W
                        bias = bias + centers * 0.7 + 1
                    if 'top' in data_sample.text or 'upper' in data_sample.text:
                        centers = (pred_instances.bboxes[:, 3] + pred_instances.bboxes[:, 1]) / 2 / H
                        bias = bias + (1 - centers) * 0.7 + 1
                    if 'under' in data_sample.text or 'bottom' in data_sample.text:
                        centers = (pred_instances.bboxes[:, 3] + pred_instances.bboxes[:, 1]) / 2 / H
                        bias = bias + centers * 0.7 + 1

                    scores = pred_instances.scores + bias
                    scores, inds = torch.sort(scores, descending=True)
                    pred_instances.scores = scores
                    pred_instances.bboxes = pred_instances.bboxes[inds]

                data_sample.pred_instances = pred_instances
                if not is_video_input:
                    data_sample.object_query = head_inputs_dict['hidden_states'][-1][i]
                else:
                    data_sample.object_query = head_inputs_dict['hidden_states'][-1][0]

        # ========================== [ 核心修正 3 ] ==========================
        # 视频模式下每帧的 pred_track_instances 已在循环中写入各自 DetDataSample
        if is_video_input:
            return processing_samples
        else:
            return processing_samples

    def predict_encoder_only(self, batch_inputs, batch_data_samples, resize: bool = True):
        text_prompts = []
        enhanced_text_prompts = []
        tokens_positives = []
        for data_samples in batch_data_samples:
            text_prompts.append(data_samples.text)
            if 'caption_prompt' in data_samples:
                enhanced_text_prompts.append(data_samples.caption_prompt)
            else:
                enhanced_text_prompts.append(None)
            tokens_positives.append(data_samples.get('tokens_positive', None))

        if 'custom_entities' in batch_data_samples[0]:
            # Assuming that the `custom_entities` flag
            # inside a batch is always the same. For single image inference
            custom_entities = batch_data_samples[0].custom_entities
        else:
            custom_entities = False
        if len(text_prompts) == 1:
            # All the text prompts are the same,
            # so there is no need to calculate them multiple times.
            _positive_maps_and_prompts = [
                                             self.get_tokens_positive_and_prompts(
                                                 text_prompts[0], custom_entities, enhanced_text_prompts[0],
                                                 tokens_positives[0])
                                         ] * len(batch_inputs)
        else:
            _positive_maps_and_prompts = [
                self.get_tokens_positive_and_prompts(text_prompt,
                                                     custom_entities,
                                                     enhanced_text_prompt,
                                                     tokens_positive)
                for text_prompt, enhanced_text_prompt, tokens_positive in zip(
                    text_prompts, enhanced_text_prompts, tokens_positives)
            ]
        token_positive_maps, text_prompts, _, entities = zip(
            *_positive_maps_and_prompts)

        # image feature extraction
        visual_feats = self.extract_feat(batch_inputs)

        if isinstance(text_prompts[0], list):
            # chunked text prompts, only bs=1 is supported
            assert len(batch_inputs) == 1
            count = 0
            results_list = []

            entities = [[item for lst in entities[0] for item in lst]]

            for b in range(len(text_prompts[0])):
                text_prompts_once = [text_prompts[0][b]]
                token_positive_maps_once = token_positive_maps[0][b]
                text_dict = self.language_model(text_prompts_once)
                # text feature map layer
                if self.text_feat_map is not None:
                    text_dict['embedded'] = self.text_feat_map(
                        text_dict['embedded'])

                batch_data_samples[
                    0].token_positive_map = token_positive_maps_once

                head_inputs_dict, decoder_inputs_dict = self.forward_transformer(
                    copy.deepcopy(visual_feats), text_dict, batch_data_samples)
        else:
            # extract text feats
            text_dict = self.language_model(list(text_prompts))
            # text feature map layer
            if self.text_feat_map is not None:
                text_dict['embedded'] = self.text_feat_map(
                    text_dict['embedded'])

            is_rec_tasks = []
            for i, data_samples in enumerate(batch_data_samples):
                if token_positive_maps[i] is not None:
                    is_rec_tasks.append(False)
                else:
                    is_rec_tasks.append(True)
                data_samples.token_positive_map = token_positive_maps[i]

            head_inputs_dict, decoder_inputs_dict = self.forward_transformer(
                visual_feats, text_dict, batch_data_samples)

        new_selected_queries = []
        for k, data_sample in enumerate(batch_data_samples):
            p5_feature_map = decoder_inputs_dict['memory'][k][
                             decoder_inputs_dict['level_start_index'][2]: decoder_inputs_dict['level_start_index'][3]]
            H, W = int(decoder_inputs_dict['spatial_shapes'][2][0].data), int(
                decoder_inputs_dict['spatial_shapes'][2][1].data)
            p5_feature_map = p5_feature_map.reshape(H, W, decoder_inputs_dict['memory'].shape[-1]).permute(2, 0, 1)
            p5_feature_map = p5_feature_map[:, :int(torch.round(H * decoder_inputs_dict['valid_ratios'][k, 2, 1])),
                             :int(torch.round(W * decoder_inputs_dict['valid_ratios'][k, 2, 0]))]
            if resize:
                p5_feature_map = F.interpolate(p5_feature_map[None], size=(27, 27), mode='bilinear')[0].flatten(
                    1).permute(1, 0)
                new_selected_queries.append(p5_feature_map)
            else:
                new_selected_queries.append(p5_feature_map)

        return new_selected_queries


class TemporalInteractionFusion(nn.Module):
    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()
        # --- 1. 时序注意力 (Temporal Attention) ---
        # 用于计算每一帧的权重分数
        self.attn_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)  # 输出一个标量分数
        )

        # --- 2. 交互融合 (Interaction Fusion) ---
        # 将两个聚合后的特征融合
        self.fusion_net = nn.Sequential(
            nn.Linear(input_dim * 2, input_dim),  # 输入是 cat(obj1, obj2)
            nn.ReLU(),
            nn.Linear(input_dim, input_dim)  # 保持维度一致，便于后续处理
        )

    def get_attention_feature(self, features):
        """
        输入: [N, D] 或 [N, W, S] (即 [N, ...])
        输出: [D] 或 [W, S] (聚合后的特征)
        """
        # 如果是 [N, W, S]，先做全局平均池化变成 [N, C] 来计算分数
        if features.dim() > 2:
            # 假设维度是 [N, C, H, W] 或 [N, W, S]，把后面拉平求均值
            feat_vector = features.flatten(1).mean(dim=1, keepdim=True)  # 这里简化处理，视具体情况调整
            # 或者如果你确定输入已经是 [N, D] 的向量，直接用 features
        else:
            feat_vector = features

        # 1. 计算注意力分数 [N, 1]
        attn_scores = self.attn_net(features)

        # 2. 归一化权重 (Softmax over N)
        attn_weights = F.softmax(attn_scores, dim=0)

        # 3. 加权求和 (Broadcasting 自动处理后面的维度)
        # [N, 1] * [N, D] -> sum(dim=0) -> [D]
        weighted_feat = torch.sum(features * attn_weights, dim=0)

        return weighted_feat

    def forward(self, q1, q2):
        # q1: [N1, D], q2: [N2, D] (N1 可以不等于 N2)

        feat1 = self.get_attention_feature(q1)  # -> [D]
        feat2 = self.get_attention_feature(q2)  # -> [D]

        # 拼接融合
        cat_feat = torch.cat([feat1, feat2], dim=0)  # -> [2*D]
        relation_query = self.fusion_net(cat_feat)  # -> [D]

        return relation_query


class VideoFusionModule(nn.Module):
    def __init__(self, embed_dim, num_heads=8, dropout=0.1):
        super().__init__()
        # 多头注意力机制: batch_first=True 方便处理 (Batch, Seq, Dim)
        self.mha = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        # 层归一化
        self.norm = nn.LayerNorm(embed_dim)

        # 线性投影层 (对应公式中的 W_vQ, W_vK, W_vV)
        # 注意：nn.MultiheadAttention 内部已有线性投影，但为了严格匹配论文公式
        # 或者增加灵活性，我们可以保留原本 MHA 的投影，这里直接使用 MHA 即可。

    def forward(self, current_frame_feat, previous_fused_feat):
        """
        Args:
            current_frame_feat (f_i): 当前帧的全局特征 [Batch, 1, Dim]
            previous_fused_feat (F_{i-1}): 上一时刻的融合特征 [Batch, L, Dim]
        Returns:
            F_i: 更新后的融合特征
        """
        # 如果是第一帧，没有历史信息，直接将当前帧作为初始记忆
        if previous_fused_feat is None:
            return current_frame_feat

        # 公式实现:
        # Q = F_{i-1} (Previous History) -> Model searches memory
        # K = f_i (Current Observation) -> Context to match
        # V = f_i (Current Observation) -> Content to absorb

        query = previous_fused_feat
        key = current_frame_feat
        value = current_frame_feat

        # MHA Calculation
        # attn_output shape: [Batch, 1, Dim] (因为 Query 长度为 1)
        attn_output, _ = self.mha(query, key, value)

        # Residual + Norm
        # F_i = Norm(F_{i-1} + MHA(...))
        updated_feat = self.norm(previous_fused_feat + attn_output)

        return updated_feat


class InstanceFusionModule(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        # W1: 用于处理 [v_t; v_k] 的拼接特征
        # 输入维度是 input_dim * 2，因为拼接了两个特征
        self.W1 = nn.Linear(input_dim * 2, hidden_dim)

        # w2: 投影到标量 score (e_k)
        self.w2 = nn.Linear(hidden_dim, 1)

        # Final Linear: 融合后的特征投影
        self.final_linear = nn.Linear(input_dim, input_dim)

    def forward(self, feature_sequence):
        """
        feature_sequence: [L, D]  (L=序列长度/窗口大小, D=特征维度)
        """
        # 1. 定义当前状态 v_t (取序列最后一帧) 和 历史序列 V_k
        v_t = feature_sequence[-1]  # [D]
        v_k = feature_sequence  # [L, D]

        L, D = v_k.shape

        # 2. 计算注意力分数 e_k
        # 公式: e_k = w2^T * tanh(W1 * [v_t; v_k] + b1)

        # 将 v_t 扩展以便与 v_k 拼接: [D] -> [1, D] -> [L, D]
        v_t_expanded = v_t.unsqueeze(0).expand(L, -1)

        # 拼接 [v_t; v_k] -> [L, 2D]
        concat_features = torch.cat([v_t_expanded, v_k], dim=1)

        # 计算 energy
        energy = self.w2(torch.tanh(self.W1(concat_features)))  # [L, 1]

        # 3. 计算权重 alpha_k (Softmax)
        alpha_k = F.softmax(energy, dim=0)  # [L, 1]

        # 4. 加权聚合
        # sum(alpha_k * v_k) -> [D]
        aggregated_feature = torch.sum(alpha_k * v_k, dim=0)

        # 5. 最终投影
        h_t = self.final_linear(aggregated_feature)

        return h_t