#!/usr/bin/env python
# Copyright (c) OpenMMLab. All rights reserved.
"""Download the LLaVA-OneVision-1.5 (Qwen3-VL-4B) cognitive backend.

The LLMTrack paper uses two cognitive backends:
* LLaVA-OneVision (Qwen2-VL-0.5B)  -- already present as ``my_llava-onevision-qwen2-0.5b-ov-2``.
* LLaVA-OneVision-1.5 (Qwen3-VL-4B) -- downloaded by this script into
  ``./huggingface/LLaVA-OneVision-1.5-4B-Instruct``.

The 1.5 repo ships its own ``modeling_llavaonevision1_5.py`` and
``configuration_llavaonevision1_5.py`` via ``auto_map``; this script also
downloads those, but we vendor copies under
``llava/model/language_model/`` as an offline / older-transformers fallback
(see PROMPTS.md / README for the backend switch).

Usage:
    python download_ov15.py
    # China users (huggingface.co is DNS-poisoned / IP-dropped):
    HF_ENDPOINT=https://hf-mirror.com python download_ov15.py

After downloading, point the tracking config at it:
    configs/grounding_dino_swin_t_tracking_qwen3.py  (lmm_backend='qwen3')
"""

import os
import sys


def download_ov15(local_dir: str = './huggingface/LLaVA-OneVision-1.5-4B-Instruct',
                  repo_id: str = 'lmms-lab/LLaVA-OneVision-1.5-4B-Instruct'):
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print('[ERROR] huggingface_hub is not installed. Run: pip install huggingface_hub',
              file=sys.stderr)
        sys.exit(1)

    # Respect HF_ENDPOINT (set to https://hf-mirror.com for China users).
    endpoint = os.environ.get('HF_ENDPOINT')
    print(f'[INFO] repo_id   = {repo_id}')
    print(f'[INFO] local_dir = {local_dir}')
    print(f'[INFO] HF_ENDPOINT = {endpoint or "(default huggingface.co)"}')

    path = snapshot_download(repo_id=repo_id, local_dir=local_dir)
    print(f'[OK] downloaded to {path}')
    print('[NEXT] set lmm=./huggingface/LLaVA-OneVision-1.5-4B-Instruct '
          'and lmm_backend=\'qwen3\' in your config.')


if __name__ == '__main__':
    download_ov15()
