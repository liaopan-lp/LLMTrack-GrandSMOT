# Tracking config using the **LLaVA-OneVision-1.5 (Qwen3-VL-4B)** cognitive
# backend (paper §5.1: the larger of the two backends; the 0.5B Qwen2-VL variant
# lives in grounding_dino_swin_t_tracking.py). This inherits the tracking
# config and only overrides the LMM-related fields + the LoRA rank.
#
# Download the model first:  python download_ov15.py
# (China users: HF_ENDPOINT=https://hf-mirror.com python download_ov15.py)
#
# IMPORTANT — connector wiring differs from the 0.5B (qwen2) backend:
# The 1.5 model is a *native* multimodal (Qwen2-VL-style) architecture whose
# vision projector is the RicePatchMerger built INSIDE ``self.visual`` and
# loaded from the safetensors shards. It does NOT ship an external
# ``mm_projector2.bin`` like the classic-LLaVA 0.5B variant. Therefore this
# config sets ``lmm_connector=None``: the detector's connector / region_connector
# (256-dim detector features -> 2560-dim LLM space) are *new* projection heads
# trained from scratch, NOT loaded from an external bin. The detector guards
# ``torch.load(lmm_connector)`` on ``lmm_connector is not None`` so the qwen3
# backend initializes these heads randomly instead of crashing.
_base_ = ['./grounding_dino_swin_t_tracking.py']

# --- LLaVA-OneVision-1.5 (Qwen3-VL-4B) cognitive backend ---------------------
ov15_path = './huggingface/LLaVA-OneVision-1.5-4B-Instruct'

# The 1.5 model has a 262144-token context; relax the per-clip cap accordingly
# (the tracking prompt is short, so 2048 is plenty and keeps memory bounded).
ov15_max_token_length = 2048

model = dict(
    type='GroundingDINOTracking',
    lmm=ov15_path,
    # Select the 1.5 / Qwen3-VL backend. The detector imports
    # LLaVAOneVision1_5ForCausalLM instead of LlavaQwenForCausalLM.
    lmm_backend='qwen3',
    lmm_max_token_length=ov15_max_token_length,
    # The 1.5 repo ships no external projector bin (its projector is the
    # RicePatchMerger inside self.visual). Leave the connector unloaded;
    # the detector builds + randomly-inits the 256->hidden projection heads.
    lmm_connector=None,
    lmm_connector_prefix='mm_projector',
    # Paper §5.1 uses r=64 for the 4B backend (the 0.5B config uses 128).
    lora_r=64,
    lora_alpha=128,
)
