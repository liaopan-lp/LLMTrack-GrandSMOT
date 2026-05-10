"""
SMOT Dataset Semantic Annotation Tool
使用 Qwen3-VL 模型对 BenSMOT 数据集进行语义扩展标注
"""

import os
import re
import json
import base64
import logging
import requests
import yaml
from pathlib import Path
from typing import List, Dict, Optional, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def get_video_folders(config: dict) -> List[Path]:
    """Get all video folders from the dataset directory structure.

    Supports structure: BenSMOT/{split}/{category}/{video}/
    """
    root = Path(config['data']['root_dir'])
    dataset_dir = config['data'].get('dataset_dir', '')
    splits = config['data'].get('splits', ['train', 'test'])
    skip_folders = config['data'].get('skip_folders', [])

    video_folders = []

    if dataset_dir:
        # New structure: BenSMOT/{split}/{category}/{video}/
        dataset_path = root / dataset_dir
        for split in splits:
            split_path = dataset_path / split
            if not split_path.exists():
                logger.warning(f"Split directory not found: {split_path}")
                continue

            # Iterate through categories
            for category in sorted(split_path.iterdir()):
                if not category.is_dir() or category.name in skip_folders:
                    continue

                # Iterate through videos in category
                for video in sorted(category.iterdir()):
                    if not video.is_dir() or video.name in skip_folders:
                        continue

                    # Check if it's a valid video folder (has imgs/ subdirectory)
                    if (video / "imgs").exists():
                        video_folders.append(video)
    else:
        # Legacy structure: root_dir/{video}/
        for item in root.iterdir():
            if item.is_dir() and item.name not in skip_folders:
                if (item / "imgs").exists():
                    video_folders.append(item)

    return video_folders


def get_progress_file(config: dict) -> Path:
    """Get the path to the progress file."""
    root = Path(config['data']['root_dir'])
    return root / "annotation_progress.json"


def load_progress(config: dict) -> Dict[str, bool]:
    """Load progress from file."""
    progress_file = get_progress_file(config)
    if progress_file.exists():
        with open(progress_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def save_progress(config: dict, progress: Dict[str, bool]):
    """Save progress to file."""
    progress_file = get_progress_file(config)
    with open(progress_file, 'w', encoding='utf-8') as f:
        json.dump(progress, f, indent=2)


def is_already_processed(folder: Path) -> bool:
    """Check if a video folder has already been processed."""
    expanded_caption = folder / "expanded_video_caption.txt"
    return expanded_caption.exists()


def read_video_caption(folder: Path) -> Optional[str]:
    """Read video caption from video_caption.txt."""
    caption_file = folder / "video_caption.txt"
    if not caption_file.exists():
        return None

    with open(caption_file, 'r', encoding='utf-8') as f:
        content = f.read().strip()

    # File contains direct description text (possibly with leading spaces)
    lines = content.split('\n')
    captions = []
    for line in lines:
        line = line.strip()
        if line:  # Skip empty lines
            captions.append(line)

    return ' '.join(captions) if captions else None


def read_instance_captions(folder: Path) -> Dict[str, str]:
    """Read instance captions from instance_captions.txt."""
    caption_file = folder / "instance_captions.txt"
    if not caption_file.exists():
        return {}

    with open(caption_file, 'r', encoding='utf-8') as f:
        content = f.read().strip()

    # Parse format: "instance_id: description"
    instances = {}
    lines = content.split('\n')
    for line in lines:
        line = line.strip()
        if ':' in line and line:  # Format: "instance_id: description"
            instance_id, description = line.split(':', 1)
            instance_id = instance_id.strip()
            description = description.strip()
            if instance_id and description:
                instances[instance_id] = description

    return instances


def sample_frames(folder: Path, num_samples: int = 5) -> List[Path]:
    """Uniformly sample frames from the imgs/ directory."""
    imgs_dir = folder / "imgs"
    if not imgs_dir.exists():
        return []

    # Get all image files
    image_files = sorted([f for f in imgs_dir.iterdir() if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])

    if len(image_files) <= num_samples:
        return image_files

    # Uniformly sample
    step = len(image_files) / num_samples
    indices = [int(i * step) for i in range(num_samples)]
    return [image_files[i] for i in indices]


def encode_image(image_path: Path) -> str:
    """Encode image to base64 string."""
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


def call_ollama_vision(
    model: str,
    base_url: str,
    images: List[Path],
    prompt: str,
    timeout: int = 180
) -> Optional[str]:
    """Call Ollama vision model API."""
    # Encode images
    image_data = [encode_image(img) for img in images]

    try:
        response = requests.post(
            f"{base_url}/api/chat",
            json={
                "model": model,
                "messages": [{
                    "role": "user",
                    "content": prompt,
                    "images": image_data
                }],
                "stream": False
            },
            timeout=timeout
        )
        response.raise_for_status()
        result = response.json()
        return result.get("message", {}).get("content", "")
    except requests.exceptions.Timeout:
        logger.error(f"Request timeout after {timeout}s")
        return None
    except requests.exceptions.RequestException as e:
        logger.error(f"Request failed: {e}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return None


def expand_video_caption(
    config: dict,
    images: List[Path],
    original_caption: str
) -> Optional[str]:
    """Expand video caption using the vision model."""
    prompt_template = config['prompts']['video_caption']
    prompt = prompt_template.format(original_caption=original_caption)

    return call_ollama_vision(
        model=config['model']['name'],
        base_url=config['model']['base_url'],
        images=images,
        prompt=prompt,
        timeout=config['model']['timeout']
    )


def expand_instance_caption(
    config: dict,
    images: List[Path],
    instance_id: str,
    original_caption: str
) -> Optional[str]:
    """Expand instance caption using the vision model."""
    prompt_template = config['prompts']['instance_caption']
    prompt = prompt_template.format(
        instance_id=instance_id,
        original_caption=original_caption
    )

    return call_ollama_vision(
        model=config['model']['name'],
        base_url=config['model']['base_url'],
        images=images,
        prompt=prompt,
        timeout=config['model']['timeout']
    )


def save_expanded_video_caption(folder: Path, caption: str):
    """Save expanded video caption to file."""
    output_file = folder / "expanded_video_caption.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"{caption}\n")
    logger.info(f"Saved: {output_file}")


def save_expanded_instance_captions(folder: Path, instances: Dict[str, str]):
    """Save expanded instance captions to file."""
    output_file = folder / "expanded_instance_captions.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        for idx, (instance_id, caption) in enumerate(instances.items(), 1):
            f.write(f"{instance_id}: {caption}\n")
    logger.info(f"Saved: {output_file}")


def process_video_folder(folder: Path, config: dict) -> Tuple[bool, str]:
    """Process a single video folder."""
    logger.info(f"Processing: {folder.name}")

    # Sample frames
    sample_count = config['annotation']['sample_frames']
    images = sample_frames(folder, sample_count)
    if not images:
        return False, "No images found"

    logger.info(f"  Sampled {len(images)} frames")

    # Read original captions
    video_caption = read_video_caption(folder)
    instance_captions = read_instance_captions(folder)

    success = True

    # Expand video caption
    if video_caption:
        logger.info(f"  Expanding video caption...")
        expanded = expand_video_caption(config, images, video_caption)
        if expanded:
            save_expanded_video_caption(folder, expanded)
        else:
            logger.warning(f"  Failed to expand video caption")
            success = False
    else:
        logger.warning(f"  No video caption found")

    # Expand instance captions
    if instance_captions:
        logger.info(f"  Expanding {len(instance_captions)} instance captions...")
        expanded_instances = {}
        for instance_id, original in instance_captions.items():
            logger.info(f"    Processing instance: {instance_id}")
            expanded = expand_instance_caption(config, images, instance_id, original)
            if expanded:
                expanded_instances[instance_id] = expanded
            else:
                logger.warning(f"    Failed to expand instance: {instance_id}")
                expanded_instances[instance_id] = original  # Keep original on failure
                success = False

        save_expanded_instance_captions(folder, expanded_instances)
    else:
        logger.warning(f"  No instance captions found")

    return success, "OK" if success else "Partial failure"


def main():
    """Main entry point."""
    # Load configuration
    script_dir = Path(__file__).parent
    config_path = script_dir / "config.yaml"

    if not config_path.exists():
        logger.error(f"Configuration file not found: {config_path}")
        return

    config = load_config(str(config_path))
    logger.info("Configuration loaded")

    # Get video folders
    video_folders = get_video_folders(config)

    if not video_folders:
        logger.error(f"No video folders found in dataset")
        return

    logger.info(f"Found {len(video_folders)} video folders")

    # Load progress
    progress = load_progress(config)
    skipped_count = 0

    # Process each folder
    results = []
    total = len(video_folders)
    for i, folder in enumerate(video_folders, 1):
        # Get relative path for progress tracking
        folder_key = str(folder.relative_to(Path(config['data']['root_dir'])))

        # Skip if already processed
        if folder_key in progress or is_already_processed(folder):
            skipped_count += 1
            continue

        # Get category from path for better logging
        parts = folder.parts
        category = parts[-2] if len(parts) >= 2 else "unknown"
        split = parts[-3] if len(parts) >= 3 else "unknown"

        logger.info(f"\n[{i}/{total}] [{split}/{category}] {folder.name}")
        success, message = process_video_folder(folder, config)
        results.append((folder.name, success, message))

        # Save progress after each video
        if success:
            progress[folder_key] = True
            save_progress(config, progress)

    # Summary
    logger.info("\n" + "="*50)
    logger.info("SUMMARY")
    logger.info("="*50)
    success_count = sum(1 for _, s, _ in results if s)
    logger.info(f"Total videos: {total}")
    logger.info(f"Skipped (already done): {skipped_count}")
    logger.info(f"Processed this run: {len(results)}")
    logger.info(f"Success: {success_count}")
    logger.info(f"Failed: {len(results) - success_count}")

    for name, success, message in results:
        status = "OK" if success else "FAILED"
        logger.info(f"  [{status}] {name}: {message}")


if __name__ == "__main__":
    main()
