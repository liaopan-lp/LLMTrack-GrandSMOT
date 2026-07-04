
## Generative Semantic Multi-Object Tracking: A Large-Scale Benchmark and Macro-Cognitive Framework

This repository provides the official PyTorch implementation of **LLMTrack** ([arXiv:2601.06550](https://arxiv.org/abs/2601.06550)).

The training stack follows the same spirit as [LLMDet](https://arxiv.org/abs/2501.18954): a **Grounding DINO**–style detector jointly optimized with a **multi-modal large language model** (e.g., LLaVA-OneVision), extended here to **Semantic Multi-Object Tracking (SMOT)** on the **Grand-SMOT** benchmark.

If you find this work useful, please consider starring the repo.

### Updates

- **[2026.05.10]** Initial public release of code and data instructions (Grand-SMOT annotations + image sources).

### 1 Introduction

Multi-object tracking is moving from pure geometric association toward **semantic** tracking: answering *who* is *doing what* in context, not only *where* boxes are. **Grand-SMOT** is a large-scale benchmark built by unifying **BenSMOT** (SMOT) and **TAO**, with dense **dual-stream** narratives that separate **video-level environment** descriptions from **instance-level** behavior over time.

**LLMTrack** is a framework that plugs an MLLM into this SMOT setting: it adopts a **macro-understanding-first** design and a **spatio-temporal fusion** module to align discrete trajectories with continuous semantic features and mitigate temporal hallucination during online processing. For full motivation, architecture, and experiments, see the [paper](https://arxiv.org/abs/2601.06550).

### 2 Model Zoo

Detailed numbers and checkpoints will be aligned with the camera-ready paper and hosting (e.g., Hugging Face / ModelScope). Please refer to [arXiv:2601.06550](https://arxiv.org/abs/2601.06550) for current results.

The framework supports two cognitive backends, selectable per-config via the `lmm_backend` field on the detector:

| Backend | Model | Config |
|---------|-------|--------|
| `qwen2` (default) | LLaVA-OneVision (Qwen2-VL-0.5B) | `configs/grounding_dino_swin_t_tracking.py` |
| `qwen3` / `onevision1_5` | LLaVA-OneVision-1.5 (Qwen3-VL-4B) | `configs/grounding_dino_swin_t_tracking_qwen3.py` |

Both backends expose the same `tracking_forward` / `tracking_generate` / `build_lora` / `build_cross_attention` API, so the detector, LoRA/PLoRA injection, and MSDeformAttn cross-attention wiring are identical across them. To use the 1.5 (4B) backend, download it first:

```bash
python download_ov15.py                 # or, for China users:
HF_ENDPOINT=https://hf-mirror.com python download_ov15.py
```

### 2.1 Prompts

All prompts (tracking/inference, dataset generation, and GPT-4o evaluation) are documented in **[PROMPTS.md](PROMPTS.md)**, with verbatim strings in-code (`mmdet/datasets/prompts.py` for 0.H.1 tracking prompts; `eval_tracking/gpt4o_eval.py` for the 0.H.3/0.H.4 GPT-4o judge). Dataset-generation prompts already live under `dataset_generation/`.

### 3 Experiment Environment

Other versions may work; this is a known-good stack.

- `pytorch==2.2.1+cu121`
- `transformers==4.37.2`
- `numpy<1.24` (e.g. `1.22.x` or `1.23.x`)
- `mmcv==2.2.0`, `mmengine==0.10.5`
- `timm`, `deepspeed`, `pycocotools`, `lvis`, `jsonlines`, `fairscale`, `nltk`, `peft`, `wandb`, …

### 4 Data Preparation (Grand-SMOT)

**中文简要说明：** 本仓库**不提供**训练用的原始图像/视频。请自行从 **SMOT（BenSMOT）官方渠道** 与 **TAO 官网** 下载画面数据；我们提供的 **`packed_json.zip`（夸克）** 与 **Google Drive 压缩包** 仅为标注与打包好的 JSON 等文件，解压后与本地图像路径对齐即可。

Grand-SMOT **does not redistribute raw pixels**. You must obtain **images / videos** from the **official** SMOT (BenSMOT) and TAO releases, and obtain our **semantic annotations** from the links below.

#### 4.1 Images and videos (required — download yourself)

| Source | What to download | Official entry |
|--------|------------------|----------------|
| **BenSMOT (SMOT)** | RGB sequences used by the SMOT / BenSMOT benchmark | Project page / repo: [HengLan/SMOT](https://github.com/HengLan/SMOT) (see dataset links in the README of that repository; the ECCV 2024 paper is [*Beyond MOT: Semantic Multi-Object Tracking*](https://arxiv.org/abs/2403.05021)) |
| **TAO** | Training / validation imagery for TAO | [https://taodataset.org/](https://taodataset.org/) |

Unpack and arrange them so paths in your config match your local layout (same convention as in the SMOT / tracking configs under `configs/`).

#### 4.2 Annotations and packed JSON (we provide)

You can use either or both mirrors:

1. **Quark netdisk (packed JSON)**  
   - Share name: `packed_json.zip`  
   - Link: [https://pan.quark.cn/s/241829c75c3f](https://pan.quark.cn/s/241829c75c3f)  
   - Extraction code: `Aj9A`  
   - *Note: open the link in the Quark app / client as prompted by the share page.*

2. **Google Drive**  
   - Folder: [https://drive.google.com/drive/u/1/folders/1c8pUGcp0a4w7Y2I4-s6q7Z-rH6Tc3Xrl](https://drive.google.com/drive/u/1/folders/1c8pUGcp0a4w7Y2I4-s6q7Z-rH6Tc3Xrl)  
   - Contains archives such as **`Grand-SMOT.zip`** and **`SMOT20260507.zip`** (full file list on Drive).

Merge the unpacked annotations with your image roots, then set `data_root`, `ann_file`, and `data_prefix` in the config (see `configs/grounding_dino_swin_t_tracking_detection.py` for an example layout using `SMOTDataset`).

#### 4.3 Example directory layout (illustrative)

Adjust paths to your machine; this matches the style of the tracking config:

```text
|-- huggingface
|   |-- bert-base-uncased
|   |-- siglip-so400m-patch14-384
|   |-- my_llava-onevision-qwen2-0.5b-ov-2
|   |-- LLaVA-OneVision-1.5-4B-Instruct      # optional 4B backend (download_ov15.py)
|   |-- mm_grounding_dino
|   |   |-- grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth
|-- data
|   |-- BenSMOT                    # or your Grand-SMOT root after merging SMOT + TAO
|   |   |-- train
|   |   |-- val
|   |   |-- test                   # if applicable
|   |   |-- annotations
|   |   |   |-- train.json
|   |   |   |-- val.json / test.json
|-- LLMTrack (this code)
```

**Pretrained detectors (same as LLMDet lineage):** download **MM-Grounding-DINO** Swin-T/B/L checkpoints from OpenMMLab as in the original LLMDet README, and optional LLaVA-OneVision weights from Hugging Face / ModelScope if you release them alongside the project.

### 5 Usage

#### 5.1 Training (tracking / SMOT config example)

```bash
bash dist_train.sh configs/grounding_dino_swin_t_tracking_detection.py 8 --amp
```

Edit `data_root`, `ann_file`, `load_from`, and MLLM paths inside the config before launching.

#### 5.2 Evaluation

```bash
bash dist_test.sh configs/grounding_dino_swin_t_tracking_detection.py YOUR_CHECKPOINT.pth 8
```

#### 5.3 NLTK (if you reuse phrase-grounding style demos from the LLMDet branch)

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger_eng'); nltk.download('stopwords')"
```

### 6 License

This project is released under the **Apache 2.0** license (see `LICENSE`).

### 7 BibTeX

If you use **LLMTrack** or **Grand-SMOT**, please cite our paper (update with venue / pages when available):

```bibtex
@article{liao2026llmtrack,
  title={LLMTrack: Semantic Multi-Object Tracking with Multi-modal Large Language Model},
  author={Liao, Pan and Yang, Feng and Wu, Di and Yu, Jinwen and Zhu, Yuhua and Zhao, Wenhui and Zhang, Dingwen},
  journal={arXiv preprint arXiv:2601.06550},
  year={2026}
}
```

If you use **BenSMOT / SMOT** or **TAO**, please also cite the original dataset and benchmark papers from their official pages.

### 8 Acknowledgements

- [LLMDet](https://github.com/iSEE-Laboratory/LLMDet) — detector + MLLM co-training design.
- [MM-Grounding-DINO](https://github.com/open-mmlab/mmdetection/tree/main/configs/mm_grounding_dino)
- [LLaVA / LLaVA-OneVision](https://github.com/LLaVA-VL/LLaVA-NeXT)
- [SMOT / BenSMOT](https://github.com/HengLan/SMOT) and [TAO](https://taodataset.org/)

Thank the authors of the above projects for open-sourcing code and data pointers.
