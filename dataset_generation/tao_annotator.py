"""
TAO Dataset Semantic Annotation Tool
Uses Qwen3-VL model to generate semantic descriptions for TAO dataset videos.

Key features:
- Loads bbox annotations from gt.json for visual grounding
- Draws bounding boxes on frames before sending to VLM
- Generates discriminative descriptions for multi-object tracking

Key differences from BenSMOT annotator:
- Frames are directly in video directory (no imgs/ subdirectory)
- No original captions - generates descriptions from track categories
- Annotations loaded from gt.json (COCO format)
- Supports visual grounding via bounding box overlay
"""

import json
import base64
import logging
import requests
import yaml
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Color name mapping for prompts (BGR to name)
COLOR_NAMES = {
    (0, 0, 255): "RED",
    (0, 255, 0): "GREEN",
    (255, 0, 0): "BLUE",
    (0, 255, 255): "YELLOW",
    (255, 0, 255): "MAGENTA",
    (255, 255, 0): "CYAN",
    (128, 0, 255): "ORANGE",
    (255, 128, 0): "LIGHT BLUE",
    (0, 128, 255): "GOLD",
    (128, 255, 0): "SPRING GREEN"
}


def load_config(config_path: str = "tao_config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def validate_prompt_compatibility(config: dict) -> None:
    """Validate that prompts are compatible with current code version.

    Raises:
        ValueError: If prompts contain incompatible placeholders
    """
    instance_prompt = config.get('prompts', {}).get('tao_instance_caption', '')

    # Check for old-style placeholders that are no longer supported
    incompatible_placeholders = ['{track_id}', '{box_color}']
    found_incompatible = []

    for placeholder in incompatible_placeholders:
        if placeholder in instance_prompt:
            found_incompatible.append(placeholder)

    if found_incompatible:
        raise ValueError(
            f"Prompt version mismatch detected!\n"
            f"The instance prompt contains old placeholders: {found_incompatible}\n"
            f"Current code only supports: {{category_name}}, {{category_def}}\n"
            f"Please update tao_config.yaml to use the new prompt format."
        )

    logger.info("Prompt compatibility check passed")


def load_tao_annotations(json_path: str) -> dict:
    """Load TAO gt.json and build indexes for efficient lookup.

    Returns dict with:
    - categories: {category_id: category_info}
    - videos: {video_name: video_info}
    - videos_by_id: {video_id: video_info}
    - tracks_by_video: {video_id: [track_info, ...]}
    - images_by_id: {image_id: image_info}
    - images_by_video: {video_id: [image_info, ...]}
    - annotations_by_image: {image_id: [annotation, ...]}
    - annotations_by_track: {track_id: [annotation, ...]}
    """
    logger.info(f"Loading annotations from: {json_path}")

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Build category lookup
    categories = {c['id']: c for c in data.get('categories', [])}

    # Build video lookups
    videos = {}
    videos_by_id = {}
    for v in data.get('videos', []):
        videos[v['name']] = v
        videos_by_id[v['id']] = v

    # Build tracks by video lookup
    tracks_by_video = {}
    for track in data.get('tracks', []):
        video_id = track['video_id']
        if video_id not in tracks_by_video:
            tracks_by_video[video_id] = []
        tracks_by_video[video_id].append(track)

    # Build image lookups
    images_by_id = {}
    images_by_video = {}
    for img in data.get('images', []):
        images_by_id[img['id']] = img
        video_id = img['video_id']
        if video_id not in images_by_video:
            images_by_video[video_id] = []
        images_by_video[video_id].append(img)

    # Build annotation lookups (for bbox retrieval)
    annotations_by_image = {}
    annotations_by_track = {}
    for anno in data.get('annotations', []):
        # By image
        img_id = anno['image_id']
        if img_id not in annotations_by_image:
            annotations_by_image[img_id] = []
        annotations_by_image[img_id].append(anno)

        # By track
        track_id = anno['track_id']
        if track_id not in annotations_by_track:
            annotations_by_track[track_id] = []
        annotations_by_track[track_id].append(anno)

    logger.info(f"  Loaded {len(videos)} videos, {len(categories)} categories, "
                f"{sum(len(t) for t in tracks_by_video.values())} tracks, "
                f"{len(images_by_id)} images, {len(data.get('annotations', []))} annotations")

    return {
        'categories': categories,
        'videos': videos,
        'videos_by_id': videos_by_id,
        'tracks_by_video': tracks_by_video,
        'images_by_id': images_by_id,
        'images_by_video': images_by_video,
        'annotations_by_image': annotations_by_image,
        'annotations_by_track': annotations_by_track
    }


# 优先使用的通用词汇（按优先级排序）
PREFERRED_SYNONYMS = ['person', 'human', 'vehicle', 'animal', 'object']


def select_best_category_name(cat: dict) -> str:
    """从category中选择最合适的名称。

    优先选择synonyms中的通用词汇，避免使用不恰当的主名称（如'baby'代表所有人）。

    Args:
        cat: Category dictionary with 'name' and 'synonyms' fields

    Returns:
        Best category name to use
    """
    name = cat.get('name', 'unknown')
    synonyms = cat.get('synonyms', [])

    if not synonyms:
        return name

    # 检查synonyms中是否有更合适的通用词
    for preferred in PREFERRED_SYNONYMS:
        if preferred in synonyms:
            return preferred

    # 如果主名称在synonyms中且不是第一个，可能有更好的选择
    # 返回原名称
    return name


def get_video_tracks_info(video_name: str, annotations: dict) -> List[dict]:
    """Get track information for a specific video.

    Args:
        video_name: Video name as it appears in JSON (e.g., "train/ArgoVerse/xxx")
        annotations: Loaded annotations dict

    Returns:
        List of track info dicts with track_id, category_name, category_def, synonyms
    """
    video = annotations['videos'].get(video_name)
    if not video:
        return []

    tracks = annotations['tracks_by_video'].get(video['id'], [])
    categories = annotations['categories']

    result = []
    for track in tracks:
        cat = categories.get(track['category_id'], {})
        result.append({
            'track_id': track['id'],
            'category_id': track['category_id'],
            'category_name': select_best_category_name(cat),
            'category_def': cat.get('def', ''),
            'synonyms': cat.get('synonyms', [])
        })

    return result


def get_frame_annotations(frame_path: Path, video_name: str, annotations: dict) -> Dict[int, dict]:
    """Get all track bboxes for a specific frame.

    Args:
        frame_path: Path to the frame file
        video_name: Video name for lookup
        annotations: Loaded annotations dict

    Returns:
        Dict mapping track_id to annotation info including bbox
    """
    # Find the image entry by matching file_name
    frame_name = frame_path.name
    video = annotations['videos'].get(video_name)
    if not video:
        return {}

    video_id = video['id']
    video_images = annotations['images_by_video'].get(video_id, [])

    # Find the image that matches this frame
    target_image = None
    for img in video_images:
        if img['file_name'].endswith(frame_name):
            target_image = img
            break

    if not target_image:
        return {}

    # Get all annotations for this image
    image_annotations = annotations['annotations_by_image'].get(target_image['id'], [])

    result = {}
    for anno in image_annotations:
        result[anno['track_id']] = {
            'bbox': anno['bbox'],  # [x, y, w, h]
            'category_id': anno['category_id'],
            'track_id': anno['track_id']
        }

    return result


def get_track_color(track_id: int, track_ids: List[int], config: dict) -> Tuple[int, int, int]:
    """Get a consistent color for a track based on its position in the track list."""
    colors = config.get('grounding', {}).get('colors', [
        [0, 0, 255], [0, 255, 0], [255, 0, 0], [0, 255, 255],
        [255, 0, 255], [255, 255, 0], [128, 0, 255], [255, 128, 0]
    ])

    # Find index of this track in the sorted track list
    sorted_ids = sorted(track_ids)
    idx = sorted_ids.index(track_id) if track_id in sorted_ids else 0
    color = colors[idx % len(colors)]
    return tuple(color)


def get_color_name(color: Tuple[int, int, int]) -> str:
    """Get human-readable color name for a BGR color."""
    return COLOR_NAMES.get(tuple(color), "COLORED")


def get_source_context(video_name: str, config: dict) -> str:
    """Get source-specific context for a video based on its data source.

    Args:
        video_name: Video name (e.g., "train/ArgoVerse/xxx")
        config: Configuration dict containing source_contexts

    Returns:
        Source-specific context string to prepend to prompts
    """
    # Extract data source from video_name (e.g., "train/ArgoVerse/xxx" -> "ArgoVerse")
    parts = video_name.split('/')
    data_source = parts[1] if len(parts) > 1 else "unknown"

    # Get source-specific context from config
    source_contexts = config.get('source_contexts', {})
    context = source_contexts.get(data_source, source_contexts.get('default', ''))

    return context


def draw_bbox_on_frame(
    image: np.ndarray,
    track_id: int,
    bbox: List[int],
    category_name: str,
    color: Tuple[int, int, int],
    config: dict,
    highlight: bool = False,
    draw_label: bool = True
) -> np.ndarray:
    """Draw a bounding box with optional label on an image.

    Args:
        image: OpenCV image (BGR)
        track_id: Track ID for label
        bbox: [x, y, w, h] bounding box
        category_name: Category name for label
        color: BGR color tuple
        config: Configuration dict
        highlight: If True, draw thicker box for target object
        draw_label: If True, draw text label; if False, only draw box

    Returns:
        Image with drawn bbox
    """
    grounding_config = config.get('grounding', {})
    thickness = grounding_config.get('bbox_thickness', 3)
    font_scale = grounding_config.get('font_scale', 0.6)

    if highlight:
        thickness = thickness + 2  # Thicker for highlighted target

    x, y, w, h = [int(v) for v in bbox]

    # Draw rectangle
    cv2.rectangle(image, (x, y), (x + w, y + h), color, thickness)

    # Only draw label if requested (to prevent semantic pollution)
    if draw_label:
        # Draw label background
        label = f"T{track_id}: {category_name}"
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)

        # Position label above box, or below if near top edge
        label_y = y - 5 if y > text_h + 10 else y + h + text_h + 5
        label_x = x

        # Draw label background
        cv2.rectangle(image,
                      (label_x, label_y - text_h - 5),
                      (label_x + text_w + 5, label_y + 5),
                      color, -1)

        # Draw label text (white)
        cv2.putText(image, label, (label_x + 2, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)

    return image


def prepare_frame_with_bboxes(
    frame_path: Path,
    video_name: str,
    annotations: dict,
    config: dict,
    video_track_ids: List[int],
    highlight_track_id: Optional[int] = None,
    draw_labels: bool = True,
    draw_labels_target_only: bool = False,
    draw_target_only: bool = False
) -> Tuple[np.ndarray, Dict[int, Tuple[int, int, int]]]:
    """Load a frame and draw track bboxes on it.

    Args:
        frame_path: Path to the frame file
        video_name: Video name for annotation lookup
        annotations: Loaded annotations dict
        config: Configuration dict
        video_track_ids: Complete list of track IDs for this video (for consistent coloring)
        highlight_track_id: If specified, highlight this track's box
        draw_labels: If True, draw text labels on boxes (default True)
        draw_labels_target_only: If True, only draw label on highlighted target (overrides draw_labels)
        draw_target_only: If True, ONLY draw the target's box (no other objects' boxes)

    Returns:
        Tuple of (annotated image, dict mapping track_id to color used)
    """
    # Load image
    image = cv2.imread(str(frame_path))
    if image is None:
        logger.warning(f"Failed to load image: {frame_path}")
        return None, {}

    # Get frame annotations
    frame_annos = get_frame_annotations(frame_path, video_name, annotations)
    if not frame_annos:
        return image, {}

    categories = annotations['categories']
    track_colors = {}

    # Draw bboxes
    for track_id, anno in frame_annos.items():
        # If draw_target_only, skip non-target tracks
        if draw_target_only and track_id != highlight_track_id:
            continue

        # Use video-level track IDs for consistent coloring across all frames
        color = get_track_color(track_id, video_track_ids, config)
        track_colors[track_id] = color

        cat = categories.get(anno['category_id'], {})
        category_name = cat.get('name', 'unknown')

        highlight = (track_id == highlight_track_id)

        # Determine whether to draw label for this box
        if draw_labels_target_only:
            # Only draw label on the highlighted target
            should_draw_label = highlight
        else:
            # Use the general draw_labels setting
            should_draw_label = draw_labels

        image = draw_bbox_on_frame(
            image, track_id, anno['bbox'], category_name, color, config,
            highlight=highlight, draw_label=should_draw_label
        )

    return image, track_colors


def encode_cv2_image(image: np.ndarray) -> str:
    """Encode OpenCV image to base64 string."""
    _, buffer = cv2.imencode('.jpg', image)
    return base64.b64encode(buffer).decode('utf-8')


def generate_target_crop(
    image: np.ndarray,
    bbox: List[int],
    padding_ratio: float = 0.3,
    min_size: int = 64  # Raised to 64 to ensure crop has enough detail
) -> Optional[np.ndarray]:
    """Generate a cropped image centered on target bbox with dynamic padding.

    This helps reduce binding drift by providing a focused view of the target.
    For small targets, padding is increased to reach min_size rather than giving up.

    Args:
        image: Full image (OpenCV BGR format)
        bbox: [x, y, w, h] bounding box
        padding_ratio: Base padding as ratio of bbox size (0.3 = 30% padding)
        min_size: Target minimum width/height for crop

    Returns:
        Cropped image centered on target, or None if too small even with expanded padding
    """
    x, y, w, h = [int(v) for v in bbox]
    img_h, img_w = image.shape[:2]

    # Dynamic padding: if bbox is too small, increase padding to reach min_size
    target_size = max(min_size, max(w, h))

    # Calculate padding needed to reach target size
    pad_w = max(int(w * padding_ratio), (target_size - w) // 2)
    pad_h = max(int(h * padding_ratio), (target_size - h) // 2)

    # Calculate crop bounds (with image boundary checks)
    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(img_w, x + w + pad_w)
    y2 = min(img_h, y + h + pad_h)

    crop_w = x2 - x1
    crop_h = y2 - y1

    # Only give up if crop is still too small (hard minimum of 32 pixels)
    if crop_w < 32 or crop_h < 32:
        return None

    return image[y1:y2, x1:x2].copy()


def format_tracks_for_prompt(
    tracks: List[dict],
    track_colors: Dict[int, Tuple[int, int, int]] = None,
    include_track_ids: bool = True
) -> str:
    """Format track information for prompt.

    Args:
        tracks: List of track info dicts
        track_colors: Optional mapping of track_id to BGR color
        include_track_ids: If False, aggregate by category without showing Track IDs (for video-level prompts)
    """
    if not tracks:
        return "No tracked objects found."

    if not include_track_ids:
        # Video-level format: Aggregate by category, don't show Track IDs
        from collections import Counter
        category_counts = Counter(track['category_name'] for track in tracks)

        # Build unique category list with counts
        seen_categories = set()
        lines = []
        for track in tracks:
            name = track['category_name']
            if name in seen_categories:
                continue
            seen_categories.add(name)

            definition = track['category_def']
            count = category_counts[name]

            if count > 1:
                if definition:
                    lines.append(f"- {name} ({definition}): {count} instances")
                else:
                    lines.append(f"- {name}: {count} instances")
            else:
                if definition:
                    lines.append(f"- {name} ({definition})")
                else:
                    lines.append(f"- {name}")

        return '\n'.join(lines)
    else:
        # Instance-level format: Show Track IDs (currently unused, but kept for compatibility)
        lines = []
        for track in tracks:
            name = track['category_name']
            definition = track['category_def']
            track_id = track['track_id']

            color_str = ""
            if track_colors and track_id in track_colors:
                color_name = get_color_name(track_colors[track_id])
                color_str = f" [{color_name} box]"

            if definition:
                lines.append(f"- Track {track_id}{color_str}: {name} ({definition})")
            else:
                lines.append(f"- Track {track_id}{color_str}: {name}")

        return '\n'.join(lines)


def get_tao_video_folders(config: dict) -> List[Tuple[Path, str]]:
    """Scan TAO video directories.

    Returns:
        List of (video_path, video_name) tuples.
        video_name format matches JSON: "train/ArgoVerse/08a8b7f0-xxx"
    """
    root = Path(config['data']['root_dir'])
    splits = config['data']['splits']
    process_sources = config['batch'].get('process_sources', None)

    video_folders = []

    for split in splits:
        # Get frame directory for this split
        frames_rel = config['data']['frames'].get(split, '')
        if not frames_rel:
            continue

        frames_dir = root / frames_rel
        if not frames_dir.exists():
            logger.warning(f"Frames directory not found: {frames_dir}")
            continue

        # Iterate through data sources
        for source in sorted(frames_dir.iterdir()):
            if not source.is_dir():
                continue

            # Filter by process_sources if specified
            if process_sources and source.name not in process_sources:
                continue

            # Iterate through videos in this source
            for video in sorted(source.iterdir()):
                if not video.is_dir():
                    continue

                # Check if it has frame files
                frame_files = list(video.glob("*.jpg"))
                if not frame_files:
                    continue

                # Construct video_name to match JSON format
                video_name = f"{split}/{source.name}/{video.name}"
                video_folders.append((video, video_name))

    return video_folders


def get_progress_file(config: dict) -> Path:
    """Get the path to the progress file."""
    root = Path(config['data']['root_dir'])
    progress_filename = config['processing'].get('progress_file', 'tao_annotation_progress.json')
    return root / progress_filename


def load_progress(config: dict) -> Dict[str, bool]:
    """Load progress from file."""
    progress_file = get_progress_file(config)
    if progress_file.exists():
        try:
            with open(progress_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                if not content:
                    logger.warning(f"Progress file is empty: {progress_file}")
                    return {}
                return json.loads(content)
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse progress file: {e}. Starting fresh.")
            return {}
        except Exception as e:
            logger.warning(f"Error loading progress file: {e}. Starting fresh.")
            return {}
    return {}


def save_progress(config: dict, progress: Dict[str, bool]):
    """Save progress to file."""
    progress_file = get_progress_file(config)
    with open(progress_file, 'w', encoding='utf-8') as f:
        json.dump(progress, f, indent=2)


def get_output_path(video_path: Path, config: dict) -> Path:
    """Calculate the output directory path for a video.

    If output_dir is configured, maps the video path to the output directory
    while preserving the relative structure. Otherwise returns the original video_path.
    """
    output_dir = config['data'].get('output_dir')

    if not output_dir:
        return video_path

    root_dir = Path(config['data']['root_dir'])
    try:
        relative_path = video_path.relative_to(root_dir)
    except ValueError:
        logger.warning(f"Video path {video_path} is not under root_dir, using original path")
        return video_path

    output_path = Path(output_dir) / relative_path
    output_path.mkdir(parents=True, exist_ok=True)

    return output_path


def is_already_processed(video_path: Path, config: dict) -> bool:
    """Check if a video folder has already been processed.

    Returns True only if BOTH output files exist and are non-empty:
    - expanded_video_caption.txt
    - expanded_instance_captions.txt
    """
    output_path = get_output_path(video_path, config)

    video_caption = output_path / "expanded_video_caption.txt"
    instance_captions = output_path / "expanded_instance_captions.txt"

    # Check both files exist and have content
    video_exists = video_caption.exists() and video_caption.stat().st_size > 0
    instance_exists = instance_captions.exists() and instance_captions.stat().st_size > 0

    return video_exists and instance_exists


def sample_frames_tao(video_path: Path, num_samples: int = 5) -> List[Path]:
    """Sample frames from TAO video directory.

    TAO frames are directly in video directory (no imgs/ subdirectory).
    """
    # Get all jpg files
    image_files = sorted(video_path.glob("*.jpg"))

    if len(image_files) <= num_samples:
        return image_files

    # Uniformly sample
    step = len(image_files) / num_samples
    indices = [int(i * step) for i in range(num_samples)]
    return [image_files[i] for i in indices]


def sample_frames_for_track(
    video_path: Path,
    video_name: str,
    track_id: int,
    annotations: dict,
    num_samples: int = 5
) -> List[Path]:
    """Sample frames where a specific track appears.

    Args:
        video_path: Path to video frame directory
        video_name: Video name for annotation lookup
        track_id: Track ID to sample frames for
        annotations: Loaded annotations dict
        num_samples: Number of frames to sample

    Returns:
        List of frame paths where this track appears
    """
    # Get video_id to filter frames from this video only
    video = annotations['videos'].get(video_name)
    if not video:
        logger.warning(f"Video not found: {video_name}")
        return []

    video_id = video['id']

    # Get all annotations for this track
    track_annos = annotations['annotations_by_track'].get(track_id, [])
    if not track_annos:
        logger.warning(f"No annotations found for track {track_id}")
        return []

    # Get image IDs where this track appears, filtered by video_id
    images_by_id = annotations['images_by_id']
    image_ids = []
    for anno in track_annos:
        img_id = anno['image_id']
        img_info = images_by_id.get(img_id)
        # Only include images from this specific video
        if img_info and img_info.get('video_id') == video_id:
            image_ids.append(img_id)

    image_ids = sorted(set(image_ids))

    if not image_ids:
        logger.warning(f"Track {track_id} has no frames in video {video_name}")
        return []

    # Get image file names
    frame_names = []
    for img_id in image_ids:
        img_info = images_by_id.get(img_id)
        if img_info:
            # Extract just the filename from the full path
            frame_name = Path(img_info['file_name']).name
            frame_names.append(frame_name)

    if not frame_names:
        logger.warning(f"No frames found for track {track_id}")
        return []

    # Build full paths
    frame_paths = [video_path / name for name in frame_names if (video_path / name).exists()]

    if not frame_paths:
        logger.warning(f"No valid frame paths for track {track_id}")
        return []

    # Sample uniformly from frames where track appears
    if len(frame_paths) <= num_samples:
        return frame_paths

    step = len(frame_paths) / num_samples
    indices = [int(i * step) for i in range(num_samples)]
    return [frame_paths[i] for i in indices]


def sample_frames_for_track_smart(
    video_path: Path,
    video_name: str,
    track_id: int,
    annotations: dict,
    num_samples: int = 5
) -> List[Path]:
    """Sample frames where track is large and clear, with temporal diversity.

    Strategy:
    1. Get all frames where track appears
    2. Sort by bbox area (descending) and take top 2*num_samples
    3. Re-sort by frame order (temporal) to restore time sequence
    4. Uniformly sample from this temporally-sorted list

    This ensures both good visibility AND temporal diversity.

    Args:
        video_path: Path to video frame directory
        video_name: Video name for annotation lookup
        track_id: Track ID to sample frames for
        annotations: Loaded annotations dict
        num_samples: Number of frames to sample

    Returns:
        List of frame paths where this track appears with good visibility
    """
    # Get video_id to filter frames from this video only
    video = annotations['videos'].get(video_name)
    if not video:
        logger.warning(f"Video not found: {video_name}")
        return []

    video_id = video['id']

    # Get all annotations for this track
    track_annos = annotations['annotations_by_track'].get(track_id, [])
    if not track_annos:
        logger.warning(f"No annotations found for track {track_id}")
        return []

    # Calculate bbox area for each frame, filtered by video_id
    images_by_id = annotations['images_by_id']
    frame_scores = []

    for anno in track_annos:
        img_id = anno['image_id']
        img_info = images_by_id.get(img_id)
        # Only include images from this specific video
        if img_info and img_info.get('video_id') == video_id:
            bbox = anno['bbox']
            area = bbox[2] * bbox[3]  # width * height
            frame_scores.append((img_id, area, img_info))

    if not frame_scores:
        logger.warning(f"Track {track_id} has no frames in video {video_name}")
        return []

    # Step 1: Sort by area (descending) and take top 2*num_samples (quality filter)
    frame_scores.sort(key=lambda x: x[1], reverse=True)
    top_frames = frame_scores[:min(len(frame_scores), num_samples * 2)]

    # Step 2: Re-sort by image_id (temporal order) to restore time sequence
    top_frames.sort(key=lambda x: x[0])

    # Step 3: Uniformly sample from temporally-sorted list (temporal diversity)
    if len(top_frames) <= num_samples:
        selected = top_frames
    else:
        step = len(top_frames) / num_samples
        indices = [int(i * step) for i in range(num_samples)]
        selected = [top_frames[i] for i in indices]

    # Convert to frame paths
    frame_paths = []
    for img_id, _, img_info in selected:
        frame_name = Path(img_info['file_name']).name
        frame_path = video_path / frame_name
        if frame_path.exists():
            frame_paths.append(frame_path)

    if not frame_paths:
        logger.warning(f"No valid frame paths for track {track_id} (smart sampling)")
        # Fallback to regular sampling
        return sample_frames_for_track(video_path, video_name, track_id, annotations, num_samples)

    return frame_paths


def call_ollama_vision(
    model: str,
    base_url: str,
    images: List[str],  # Now expects base64 encoded strings
    prompt: str,
    timeout: int = 360,
    max_retries: int = 3
) -> Optional[str]:
    """Call Ollama vision model API with retry logic.

    Args:
        model: Model name
        base_url: Ollama base URL
        images: List of base64-encoded image strings
        prompt: Text prompt
        timeout: Request timeout in seconds
        max_retries: Maximum number of retry attempts
    """
    # Check for empty images list
    if not images:
        logger.warning("No images provided to call_ollama_vision, skipping")
        return None

    for attempt in range(max_retries):
        try:
            response = requests.post(
                f"{base_url}/api/chat",
                json={
                    "model": model,
                    "messages": [{
                        "role": "user",
                        "content": prompt,
                        "images": images
                    }],
                    "stream": False
                },
                timeout=timeout
            )
            response.raise_for_status()
            result = response.json()
            return result.get("message", {}).get("content", "")
        except requests.exceptions.Timeout:
            logger.warning(f"Request timeout after {timeout}s (attempt {attempt + 1}/{max_retries})")
            if attempt == max_retries - 1:
                logger.error(f"All {max_retries} attempts failed due to timeout")
                return None
        except requests.exceptions.RequestException as e:
            logger.warning(f"Request failed: {e} (attempt {attempt + 1}/{max_retries})")
            # Log more details for 500 errors
            if hasattr(e, 'response') and e.response is not None:
                try:
                    error_detail = e.response.text[:500]
                    logger.warning(f"  Server response: {error_detail}")
                except:
                    pass
            if attempt == max_retries - 1:
                logger.error(f"All {max_retries} attempts failed")
                return None
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return None

    return None


def call_ollama_text(
    model: str,
    base_url: str,
    prompt: str,
    timeout: int = 200,
    max_retries: int = 3
) -> Optional[str]:
    """Call Ollama for text-only generation (no images).

    Uses /api/generate endpoint which doesn't require images field.

    Args:
        model: Model name
        base_url: Ollama base URL
        prompt: Text prompt
        timeout: Request timeout in seconds
        max_retries: Maximum number of retry attempts
    """
    for attempt in range(max_retries):
        try:
            response = requests.post(
                f"{base_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=timeout
            )
            response.raise_for_status()
            result = response.json()
            return result.get("response", "")
        except requests.exceptions.Timeout:
            logger.warning(f"Text request timeout after {timeout}s (attempt {attempt + 1}/{max_retries})")
            if attempt == max_retries - 1:
                return None
        except requests.exceptions.RequestException as e:
            logger.warning(f"Text request failed: {e} (attempt {attempt + 1}/{max_retries})")
            if attempt == max_retries - 1:
                return None
        except Exception as e:
            logger.error(f"Unexpected error in text call: {e}")
            return None

    return None


def split_video_into_batches(
    video_frames: List[Path],
    num_batches: int,
    overlap: int = 0
) -> List[Tuple[int, int]]:
    """Split video frames into temporal batches with optional overlap.

    Args:
        video_frames: List of all frame paths (sorted by time)
        num_batches: Number of batches to create
        overlap: Number of frames to overlap between consecutive batches

    Returns:
        List of (start_idx, end_idx) tuples defining each batch
    """
    total_frames = len(video_frames)

    if total_frames == 0:
        return []

    if num_batches <= 0:
        return [(0, total_frames)]

    # Adaptive batch count for short videos
    # Ensure each batch has meaningful content (at least 3 frames after overlap)
    min_frames_per_batch = 3
    max_feasible_batches = total_frames // (min_frames_per_batch + overlap)
    if max_feasible_batches < num_batches:
        original_batches = num_batches
        num_batches = max(1, max_feasible_batches)
        logger.info(f"  Adjusted batch count from {original_batches} to {num_batches} for short video ({total_frames} frames)")

    # Calculate batch size with overlap consideration
    # Each batch covers: batch_size frames
    # Overlap means: next batch starts (batch_size - overlap) frames after current
    effective_step = max(1, (total_frames - overlap) // num_batches)

    batches = []
    for i in range(num_batches):
        start = i * effective_step
        end = start + effective_step + overlap

        # Ensure we don't exceed bounds
        if start >= total_frames:
            break

        end = min(end, total_frames)
        batches.append((start, end))

        # Stop if we've covered all frames
        if end >= total_frames:
            break

    # If we haven't created enough batches, adjust the last batch to cover remaining frames
    if batches and batches[-1][1] < total_frames:
        batches[-1] = (batches[-1][0], total_frames)

    return batches


def split_track_into_batches(
    track_frames: List[Path],
    num_batches: int,
    overlap: int = 0
) -> List[List[Path]]:
    """Split track frames into temporal batches with optional overlap.

    Similar to split_video_into_batches but returns actual frame lists.
    Handles discontinuous track appearances.

    Args:
        track_frames: List of frame paths where track appears (sorted by time)
        num_batches: Number of batches to create
        overlap: Number of frames to overlap between consecutive batches

    Returns:
        List of frame path lists, one per batch
    """
    if not track_frames:
        return []

    if num_batches <= 0:
        return [track_frames]

    # Get batch indices
    batch_indices = split_video_into_batches(track_frames, num_batches, overlap)

    # Convert indices to actual frame lists
    batches = []
    for start, end in batch_indices:
        batch_frames = track_frames[start:end]
        if batch_frames:
            batches.append(batch_frames)

    return batches


def sample_frames_from_batch(
    batch_frames: List[Path],
    num_samples: int,
    video_name: str = None,
    track_id: int = None,
    annotations: dict = None,
    smart: bool = True
) -> List[Path]:
    """Sample frames from a batch.

    Args:
        batch_frames: List of frames in this batch
        num_samples: Number of frames to sample
        video_name: Video name (for smart sampling)
        track_id: Track ID (for smart sampling)
        annotations: Annotations dict (for smart sampling)
        smart: If True and track info provided, use smart sampling (prioritize large/clear targets)

    Returns:
        Sampled frame paths
    """
    if not batch_frames:
        return []

    if len(batch_frames) <= num_samples:
        return batch_frames

    # Smart sampling: prioritize frames where target is large and clear
    if smart and video_name and track_id is not None and annotations:
        images_by_id = annotations['images_by_id']
        track_annos = annotations['annotations_by_track'].get(track_id, [])

        # Build frame_name -> area index (O(M) once instead of O(N×M))
        # Use full relative path to avoid basename conflicts across videos
        frame_area_map = {}
        for anno in track_annos:
            img_id = anno['image_id']
            img_info = images_by_id.get(img_id)
            if img_info:
                # Filter by video_id to avoid cross-video contamination
                if img_info.get('video_id') != video_name:
                    continue
                # Use relative path (e.g., "train/ArgoVerse/video_001/000001.jpg")
                # to avoid basename conflicts
                frame_path_str = img_info['file_name']
                bbox = anno['bbox']
                area = bbox[2] * bbox[3]
                frame_area_map[frame_path_str] = area

        # Score frames using index (O(N) lookup)
        frame_scores = []
        for frame_path in batch_frames:
            # Match using relative path from frames root
            # frame_path is absolute, need to extract relative part
            frame_path_str = str(frame_path)
            # Try to match by checking if the stored path ends with our frame name
            # or by extracting the relative path
            matched_area = 0
            for stored_path, area in frame_area_map.items():
                if frame_path_str.endswith(stored_path.replace('/', '\\')):
                    matched_area = area
                    break

            if matched_area > 0:
                frame_scores.append((frame_path, matched_area))

        if frame_scores:
            # Step 1: Sort by area (descending) and take top 2*num_samples (quality filter)
            frame_scores.sort(key=lambda x: x[1], reverse=True)
            top_frames = frame_scores[:min(len(frame_scores), num_samples * 2)]

            # Step 2: Re-sort by original order (temporal) to restore sequence
            # Create index map for original order
            frame_order = {fp: i for i, fp in enumerate(batch_frames)}
            top_frames.sort(key=lambda x: frame_order.get(x[0], 0))

            # Step 3: Uniformly sample from temporally-sorted list (temporal diversity)
            if len(top_frames) <= num_samples:
                return [fp for fp, _ in top_frames]
            else:
                step = len(top_frames) / num_samples
                indices = [int(i * step) for i in range(num_samples)]
                return [top_frames[i][0] for i in indices]

    # Uniform sampling (fallback or for video-level)
    step = len(batch_frames) / num_samples
    indices = [int(i * step) for i in range(num_samples)]
    return [batch_frames[i] for i in indices]


def generate_batch_description(
    frames: List[Path],
    video_name: str,
    annotations: dict,
    config: dict,
    video_track_ids: List[int],
    level: str,  # "video" or "instance"
    track_info: dict = None,  # Required for instance level
    batch_idx: int = 0
) -> Optional[str]:
    """Generate description for a single batch of frames.

    Args:
        frames: List of frame paths for this batch
        video_name: Video name for annotation lookup
        annotations: Loaded annotations dict
        config: Configuration dict
        video_track_ids: All track IDs in video (for consistent coloring)
        level: "video" or "instance"
        track_info: Track information dict (required for instance level)
        batch_idx: Batch index (for logging)

    Returns:
        Generated description or None if failed
    """
    if not frames:
        logger.warning(f"    Batch {batch_idx}: No frames provided")
        return None

    grounding_config = config.get('grounding', {})
    draw_bbox = grounding_config.get('draw_bbox', True)

    # Prepare images based on level
    images = []

    if level == "video":
        # Video-level: draw all tracks, no labels
        video_draw_labels = grounding_config.get('video_level_draw_labels', False)

        for frame_path in frames:
            if draw_bbox:
                annotated_img, _ = prepare_frame_with_bboxes(
                    frame_path, video_name, annotations, config, video_track_ids,
                    highlight_track_id=None,
                    draw_labels=video_draw_labels,
                    draw_labels_target_only=False
                )
                if annotated_img is not None:
                    images.append(encode_cv2_image(annotated_img))
            else:
                with open(frame_path, 'rb') as f:
                    images.append(base64.b64encode(f.read()).decode('utf-8'))

        if not images:
            return None

        # Get tracks info for prompt
        tracks = get_video_tracks_info(video_name, annotations)
        tracks_text = format_tracks_for_prompt(tracks, track_colors=None, include_track_ids=False)

        # Get source-specific context and prepend to prompt
        source_context = get_source_context(video_name, config)
        base_prompt = config['prompts']['tao_video_caption'].format(
            tracks_info=tracks_text
        )
        prompt = f"{source_context}\n\n{base_prompt}" if source_context else base_prompt

    elif level == "instance":
        # Instance-level: draw only target, no labels
        if not track_info:
            logger.warning(f"    Batch {batch_idx}: No track info provided for instance level")
            return None

        track_id = track_info['track_id']
        instance_draw_labels = grounding_config.get('instance_level_draw_labels', False)
        instance_target_only_bbox = grounding_config.get('instance_target_only_bbox', True)
        enable_target_crop = grounding_config.get('enable_target_crop', True)
        crop_padding_ratio = grounding_config.get('crop_padding_ratio', 0.3)
        smart_crop_threshold = grounding_config.get('smart_crop_threshold', 0.02)

        # Collect frame+crop pairs
        frame_crop_pairs = []

        for frame_path in frames:
            if draw_bbox:
                annotated_img, _ = prepare_frame_with_bboxes(
                    frame_path, video_name, annotations, config, video_track_ids,
                    highlight_track_id=track_id,
                    draw_labels=instance_draw_labels,
                    draw_labels_target_only=False,
                    draw_target_only=instance_target_only_bbox
                )

                if annotated_img is None:
                    continue

                frame_encoded = encode_cv2_image(annotated_img)
                crop_encoded = None

                # Smart crop: only when target is small
                if enable_target_crop:
                    frame_annos = get_frame_annotations(frame_path, video_name, annotations)
                    if track_id in frame_annos:
                        bbox = frame_annos[track_id]['bbox']
                        img_h, img_w = annotated_img.shape[:2]
                        bbox_area = bbox[2] * bbox[3]
                        img_area = img_h * img_w
                        area_ratio = bbox_area / img_area if img_area > 0 else 0

                        if area_ratio < smart_crop_threshold:
                            original_img = cv2.imread(str(frame_path))
                            if original_img is not None:
                                crop = generate_target_crop(
                                    original_img, bbox, padding_ratio=crop_padding_ratio
                                )
                                if crop is not None and crop.size > 0:
                                    crop_encoded = encode_cv2_image(crop)

                frame_crop_pairs.append((frame_encoded, crop_encoded))

        if not frame_crop_pairs:
            return None

        # Interleave frames and crops
        for frame_img, crop_img in frame_crop_pairs:
            images.append(frame_img)
            if crop_img is not None:
                images.append(crop_img)

        if not images:
            return None

        # Instance prompt with source context
        source_context = get_source_context(video_name, config)
        base_prompt = config['prompts']['tao_instance_caption'].format(
            category_name=track_info['category_name'],
            category_def=track_info['category_def']
        )
        prompt = f"{source_context}\n\n{base_prompt}" if source_context else base_prompt

    else:
        logger.error(f"Invalid level: {level}")
        return None

    # Call vision model
    description = call_ollama_vision(
        model=config['model']['name'],
        base_url=config['model']['base_url'],
        images=images,
        prompt=prompt,
        timeout=config['model']['timeout'],
        max_retries=config['model'].get('max_retries', 3)
    )

    if not description:
        return None

    # Apply batch-level QC for instance descriptions
    # (video-level batches are less critical since they get synthesized anyway)
    if level == "instance":
        description = validate_and_rewrite_caption(description, "instance_batch", config)

    return description


def synthesize_descriptions(
    batch_descriptions: List[str],
    level: str,  # "video" or "instance"
    config: dict
) -> Optional[str]:
    """Synthesize multiple batch descriptions into a final description.

    Args:
        batch_descriptions: List of descriptions from each batch
        level: "video" or "instance"
        config: Configuration dict

    Returns:
        Synthesized description or None if failed
    """
    if not batch_descriptions:
        logger.warning("No batch descriptions to synthesize")
        return None

    # If only one batch, return it directly (with validation)
    if len(batch_descriptions) == 1:
        return validate_and_rewrite_caption(batch_descriptions[0], level, config)

    # Format batch descriptions for prompt (use separator instead of batch numbers)
    formatted_batches = "\n\n---\n\n".join(batch_descriptions)

    # Get synthesis prompt
    if level == "video":
        prompt_template = config['prompts'].get('video_synthesis', '')
    elif level == "instance":
        prompt_template = config['prompts'].get('instance_synthesis', '')
    else:
        logger.error(f"Invalid level for synthesis: {level}")
        return None

    if not prompt_template:
        logger.warning(f"No synthesis prompt found for level: {level}, using first batch")
        return validate_and_rewrite_caption(batch_descriptions[0], level, config)

    # Format prompt
    synthesis_prompt = prompt_template.format(
        num_batches=len(batch_descriptions),
        batch_descriptions=formatted_batches.strip()
    )

    # Get synthesis configuration (with fallback to global config)
    synthesis_config = config.get('batch_processing', {}).get('synthesis', {})
    synthesis_model = synthesis_config.get('model', config['model']['name'])
    synthesis_timeout = synthesis_config.get('timeout', config['model'].get('timeout', 180))

    # Add max_length constraint if specified
    if synthesis_config.get('max_length'):
        synthesis_prompt += f"\n\nKeep the description under {synthesis_config['max_length']} words."

    # Call text-only model for synthesis
    logger.info(f"    Synthesizing {len(batch_descriptions)} batch descriptions...")
    synthesized = call_ollama_text(
        model=synthesis_model,
        base_url=config['model']['base_url'],
        prompt=synthesis_prompt,
        timeout=synthesis_timeout,
        max_retries=2
    )

    if not synthesized:
        logger.warning("Synthesis failed, using first batch description")
        return validate_and_rewrite_caption(batch_descriptions[0], level, config)

    # Validate and rewrite if needed
    synthesized = validate_and_rewrite_caption(synthesized, level, config)

    return synthesized


def save_batch_descriptions(
    video_path: Path,
    batch_descriptions: List[str],
    level: str,  # "video" or "instance"
    track_id: int = None,
    config: dict = None
) -> None:
    """Save batch descriptions to intermediate files for debugging.

    Args:
        video_path: Path to video directory
        batch_descriptions: List of batch descriptions
        level: "video" or "instance"
        track_id: Track ID (for instance level)
        config: Configuration dict
    """
    if not config or not config.get('batch_processing', {}).get('save_batch_descriptions', False):
        return

    # Use output_path instead of video_path
    output_path = get_output_path(video_path, config)

    batch_dir_name = config.get('batch_processing', {}).get('batch_desc_dir', 'batch_descriptions')
    batch_dir = output_path / batch_dir_name
    batch_dir.mkdir(parents=True, exist_ok=True)

    # Determine filename prefix
    if level == "video":
        prefix = "video"
    elif level == "instance" and track_id is not None:
        prefix = f"track_{track_id}"
    else:
        prefix = "unknown"

    # Save each batch description
    for i, desc in enumerate(batch_descriptions, 1):
        filename = f"{prefix}_batch_{i}.txt"
        filepath = batch_dir / filename
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(desc)


def validate_and_rewrite_caption(
    caption: str,
    caption_type: str,  # "video", "instance", or "instance_batch"
    config: dict
) -> str:
    """Validate caption format and rewrite if needed.

    Checks:
    - Sentence count (2-4 for video/instance_batch, 2-3 for instance)
    - No bullet points / numbering
    - No absolute uniqueness claims (instance/instance_batch only)
    - No frame number references
    - No label/box references

    Args:
        caption: The caption to validate
        caption_type: "video", "instance", or "instance_batch"
        config: Configuration dict

    Returns:
        Validated/rewritten caption
    """
    qc_config = config.get('quality_control', {})

    # Skip if validation disabled
    if not qc_config.get('enable_validation', True):
        return caption

    def check_issues(text: str) -> List[str]:
        """Check for all validation issues in text."""
        found_issues = []

        # Adjust sentence count based on caption type
        if caption_type == "instance":
            min_sentences = 2
            max_sentences = 3  # Stricter for instance (matches synthesis prompt)
        elif caption_type == "instance_batch":
            # Batch descriptions: allow 2-4 sentences to preserve details
            min_sentences = 2
            max_sentences = 4
        else:  # "video"
            min_sentences = qc_config.get('min_sentences', 2)
            max_sentences = qc_config.get('max_sentences', 4)

        sentences = [s.strip() for s in text.replace('!', '.').replace('?', '.').split('.') if s.strip()]
        if len(sentences) < min_sentences or len(sentences) > max_sentences:
            found_issues.append(f"sentence_count:{len(sentences)}")

        # Check for numbering/bullets
        if qc_config.get('forbid_numbering', True):
            numbering_patterns = ['1.', '2.', '3.', '4.', '5.', '- ', '• ', '* ']
            if any(pattern in text for pattern in numbering_patterns):
                found_issues.append("has_numbering")

        # Check for absolute claims (instance and instance_batch only)
        if caption_type in ["instance", "instance_batch"] and qc_config.get('forbid_absolute_claims', True):
            absolute_words = ['only person', 'only object', 'only one', 'no other',
                             'unique in the scene', 'sole ', 'the only']
            if any(word in text.lower() for word in absolute_words):
                found_issues.append("absolute_claim")

        # Check for frame references
        if qc_config.get('forbid_frame_references', True):
            frame_refs = ['first frame', 'second frame', 'third frame', 'fourth frame',
                          'fifth frame', 'final frame', 'last frame', 'in frame ',
                          'frame 1', 'frame 2', 'frame 3', 'frame 4', 'frame 5']
            if any(ref in text.lower() for ref in frame_refs):
                found_issues.append("frame_reference")

        # Check for label/box references
        if qc_config.get('forbid_label_references', True):
            label_refs = ['labeled', 'labelled', 'tagged', 'marked as', 'highlighted',
                          'bounding box', 'the box', 'thick box', 'thicker box',
                          'indicated', 'annotated']
            if any(ref in text.lower() for ref in label_refs):
                found_issues.append("label_reference")

        return found_issues

    # Initial check
    issues = check_issues(caption)

    # If no issues, return original
    if not issues:
        return caption

    # Skip rewrite if disabled
    if not qc_config.get('enable_rewrite', True):
        logger.warning(f"Caption validation failed: {', '.join(issues)} (rewrite disabled)")
        return caption

    # Get max rewrite attempts from config
    max_rewrite_attempts = qc_config.get('max_rewrite_attempts', 2)

    # Build rewrite prompt template based on caption type
    prompts = config.get('prompts', {})
    if caption_type == "instance":
        # Use instance-specific template (2-3 sentences)
        rewrite_prompt_template = prompts.get('caption_rewrite_instance', '')
        if not rewrite_prompt_template:
            # Fallback to stricter default
            rewrite_prompt_template = """The following caption has formatting issues: {issues}

Original caption:
{caption}

Rewrite following these rules: write exactly 2-3 complete sentences in one paragraph; no bullet points, no numbering, no lists; do not use absolute uniqueness claims like "only", "no other", "unique in the scene"; use hedging like "appears to be", "as far as visible", "likely"; do not reference frame numbers (use "early/mid/late" if needed); do not mention any visual markers or annotations; keep the factual content but improve the format.

Output ONLY the rewritten caption, no preamble."""
    elif caption_type == "instance_batch":
        # Use video-level template for batch descriptions (2-4 sentences, preserve details)
        rewrite_prompt_template = prompts.get('caption_rewrite_video', '')
        if not rewrite_prompt_template:
            # Fallback to default (allows more detail)
            rewrite_prompt_template = """The following caption has formatting issues: {issues}

Original caption:
{caption}

Rewrite following these rules: write exactly 2-4 complete sentences in one paragraph; no bullet points, no numbering, no lists; do not use absolute uniqueness claims like "only", "no other", "unique in the scene"; use hedging like "appears to be", "as far as visible", "likely"; do not reference frame numbers (use "early/mid/late" if needed); do not mention any visual markers or annotations; keep the factual content but improve the format.

Output ONLY the rewritten caption, no preamble."""
    else:  # "video"
        # Use video-level template (2-4 sentences)
        rewrite_prompt_template = prompts.get('caption_rewrite_video', '')
        if not rewrite_prompt_template:
            # Fallback to default
            rewrite_prompt_template = """The following caption has formatting issues: {issues}

Original caption:
{caption}

Rewrite following these rules: write exactly 2-4 complete sentences in one paragraph; no bullet points, no numbering, no lists; do not use absolute uniqueness claims like "only", "no other", "unique in the scene"; use hedging like "appears to be", "as far as visible", "likely"; do not reference frame numbers (use "early/mid/late" if needed); do not mention any visual markers or annotations; keep the factual content but improve the format.

Output ONLY the rewritten caption, no preamble."""

    current_caption = caption
    current_issues = issues

    for attempt in range(max_rewrite_attempts):
        logger.warning(f"Caption validation failed: {', '.join(current_issues)} (rewrite attempt {attempt + 1}/{max_rewrite_attempts})")
        logger.info(f"Original: {current_caption[:100]}...")

        rewrite_prompt = rewrite_prompt_template.format(
            issues=', '.join(current_issues),
            caption=current_caption
        )

        # Use text-only endpoint for rewrite
        rewritten = call_ollama_text(
            model=config['model']['name'],
            base_url=config['model']['base_url'],
            prompt=rewrite_prompt,
            timeout=config['model'].get('timeout', 180),  # Use same timeout as vision calls
            max_retries=2
        )

        if not rewritten:
            logger.warning(f"Rewrite attempt {attempt + 1} failed, returning current caption")
            return current_caption

        # Check if rewritten version is better
        new_issues = check_issues(rewritten)

        if not new_issues:
            logger.info(f"Rewrite successful: {rewritten[:100]}...")
            return rewritten

        # If still has issues but fewer, use the rewritten version for next attempt
        if len(new_issues) < len(current_issues):
            logger.info(f"Partial improvement: {len(current_issues)} -> {len(new_issues)} issues")
            current_caption = rewritten
            current_issues = new_issues
        else:
            # No improvement, try again with same caption
            logger.info(f"No improvement in attempt {attempt + 1}")

    # All attempts exhausted, return best version we have
    logger.warning(f"Max rewrite attempts reached, returning best version (still has issues: {', '.join(current_issues)})")
    return current_caption


def save_expanded_video_caption(folder: Path, caption: str):
    """Save expanded video caption to file."""
    output_file = folder / "expanded_video_caption.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"{caption}\n")
    logger.info(f"  Saved: expanded_video_caption.txt")


def save_expanded_instance_captions(folder: Path, instances: Dict[str, str]):
    """Save expanded instance captions to file."""
    output_file = folder / "expanded_instance_captions.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        for instance_id, caption in instances.items():
            f.write(f"{instance_id}: {caption}\n")
    logger.info(f"  Saved: expanded_instance_captions.txt ({len(instances)} instances)")


def process_tao_video(
    video_path: Path,
    video_name: str,
    annotations: dict,
    config: dict
) -> Tuple[bool, str]:
    """Process a single TAO video with quality improvements.

    Improvements:
    - Separate sample counts for video/instance to control image budget
    - Video-level: No text labels on frames (prevent semantic pollution)
    - Instance-level: No labels at all (thicker box only), smart sampling, smart crop
    - Smart crop: Only when target is small (bbox_area/image_area < threshold)
    - Interleaved crop ordering (frame1→crop1→frame2→crop2...)
    - Image budget limit per instance
    - Both: Validation and rewrite for quality control

    Args:
        video_path: Path to video frame directory
        video_name: Video name for JSON lookup (e.g., "train/ArgoVerse/xxx")
        annotations: Loaded TAO annotations
        config: Configuration dict

    Returns:
        (success, message) tuple
    """
    logger.info(f"Processing: {video_name}")

    # Calculate output path
    output_path = get_output_path(video_path, config)

    grounding_config = config.get('grounding', {})
    draw_bbox = grounding_config.get('draw_bbox', True)
    video_draw_labels = grounding_config.get('video_level_draw_labels', False)
    instance_draw_labels = grounding_config.get('instance_level_draw_labels', False)
    instance_target_only_bbox = grounding_config.get('instance_target_only_bbox', True)  # Only draw target's box
    enable_target_crop = grounding_config.get('enable_target_crop', True)
    crop_padding_ratio = grounding_config.get('crop_padding_ratio', 0.3)
    smart_crop_threshold = grounding_config.get('smart_crop_threshold', 0.02)

    qc_config = config.get('quality_control', {})
    smart_sampling = qc_config.get('smart_frame_sampling', True)

    annotation_config = config.get('annotation', {})
    video_num_samples = annotation_config.get('video_sample_frames', 10)
    instance_num_samples = annotation_config.get('instance_sample_frames', 5)
    max_instance_images = annotation_config.get('max_instance_images', 10)

    # Check if batch processing is enabled
    batch_config = config.get('batch_processing', {})
    batch_enabled = batch_config.get('enabled', False)

    # Get track information from annotations (needed for both modes)
    tracks = get_video_tracks_info(video_name, annotations)
    if not tracks:
        logger.warning(f"  No tracks found in annotations for: {video_name}")
        return False, "No tracks found in annotations"

    logger.info(f"  Found {len(tracks)} tracks")

    # Build video-level track ID list for consistent coloring across all frames
    video_track_ids = [track['track_id'] for track in tracks]

    # ========== VIDEO-LEVEL PROCESSING ==========
    if batch_enabled:
        logger.info(f"  Using batch processing strategy")

        # Get all frames for batching
        all_frame_paths = sorted(video_path.glob("*.jpg"))
        if not all_frame_paths:
            return False, "No frames found"

        # Video-level batch processing
        video_batch_config = batch_config.get('video_level', {})
        num_video_batches = video_batch_config.get('total_batches', 8)
        frames_per_video_batch = video_batch_config.get('frames_per_batch', 10)
        video_batch_overlap = video_batch_config.get('batch_overlap', 2)

        logger.info(f"  Video-level: {num_video_batches} batches × {frames_per_video_batch} frames")

        # Split video into batches
        video_batch_indices = split_video_into_batches(
            all_frame_paths, num_video_batches, video_batch_overlap
        )

        video_batch_descriptions = []
        video_batch_failures = 0
        for batch_idx, (start, end) in enumerate(video_batch_indices):
            logger.info(f"    Processing video batch {batch_idx + 1}/{len(video_batch_indices)}")

            # Get frames for this batch
            batch_frames = all_frame_paths[start:end]

            # Sample frames from this batch
            sampled_batch_frames = sample_frames_from_batch(
                batch_frames, frames_per_video_batch, smart=False
            )

            # Generate description for this batch
            batch_desc = generate_batch_description(
                sampled_batch_frames, video_name, annotations, config,
                video_track_ids, level="video", batch_idx=batch_idx
            )

            if batch_desc:
                video_batch_descriptions.append(batch_desc)
            else:
                logger.warning(f"    Video batch {batch_idx + 1} failed, skipping")
                video_batch_failures += 1

        # Check failure threshold: require at least 5/8 batches to succeed
        total_video_batches = len(video_batch_indices)
        min_required_batches = max(1, int(total_video_batches * 0.625))  # 62.5% success rate

        if len(video_batch_descriptions) < min_required_batches:
            logger.warning(f"  Video batch processing failed threshold: {len(video_batch_descriptions)}/{total_video_batches} succeeded (need {min_required_batches})")
            logger.info(f"  Falling back to single-pass processing for video caption")

            # Fallback to single-pass
            frame_paths = sample_frames_tao(video_path, video_num_samples)
            if not frame_paths:
                return False, "No frames found for fallback"

            video_images = []
            for frame_path in frame_paths:
                if draw_bbox:
                    annotated_img, _ = prepare_frame_with_bboxes(
                        frame_path, video_name, annotations, config, video_track_ids,
                        highlight_track_id=None,
                        draw_labels=video_draw_labels,
                        draw_labels_target_only=False
                    )
                    if annotated_img is not None:
                        video_images.append(encode_cv2_image(annotated_img))
                else:
                    with open(frame_path, 'rb') as f:
                        video_images.append(base64.b64encode(f.read()).decode('utf-8'))

            if not video_images:
                return False, "Failed to load frames for fallback"

            tracks_text = format_tracks_for_prompt(tracks, track_colors=None, include_track_ids=False)
            source_context = get_source_context(video_name, config)
            base_video_prompt = config['prompts']['tao_video_caption'].format(
                tracks_info=tracks_text
            )
            video_prompt = f"{source_context}\n\n{base_video_prompt}" if source_context else base_video_prompt

            expanded_video = call_ollama_vision(
                model=config['model']['name'],
                base_url=config['model']['base_url'],
                images=video_images,
                prompt=video_prompt,
                timeout=config['model']['timeout'],
                max_retries=config['model'].get('max_retries', 3)
            )

            if expanded_video:
                expanded_video = validate_and_rewrite_caption(expanded_video, "video", config)
                save_expanded_video_caption(output_path, expanded_video)
            else:
                return False, "Failed to generate video caption (fallback)"
        else:
            # Batch processing succeeded, continue with synthesis
            logger.info(f"  Video batch processing succeeded: {len(video_batch_descriptions)}/{total_video_batches} batches")

            # Save batch descriptions
            save_batch_descriptions(
                video_path, video_batch_descriptions, "video", config=config
            )

            # Synthesize final video description
            expanded_video = synthesize_descriptions(
                video_batch_descriptions, "video", config
            )

            if expanded_video:
                save_expanded_video_caption(output_path, expanded_video)
            else:
                return False, "Failed to synthesize video caption"

    else:
        # Original single-pass processing
        logger.info(f"  Using original single-pass processing")

        # 1. Sample frames for video-level
        frame_paths = sample_frames_tao(video_path, video_num_samples)
        if not frame_paths:
            return False, "No frames found"

        logger.info(f"  Sampled {len(frame_paths)} frames for video caption")

        # 3. Prepare frames with bboxes for video-level caption
        video_images = []
        all_track_colors = {}

        for frame_path in frame_paths:
            if draw_bbox:
                annotated_img, track_colors = prepare_frame_with_bboxes(
                    frame_path, video_name, annotations, config, video_track_ids,
                    highlight_track_id=None,
                    draw_labels=video_draw_labels,
                    draw_labels_target_only=False
                )
                if annotated_img is not None:
                    video_images.append(encode_cv2_image(annotated_img))
                    all_track_colors.update(track_colors)
                else:
                    with open(frame_path, 'rb') as f:
                        video_images.append(base64.b64encode(f.read()).decode('utf-8'))
            else:
                with open(frame_path, 'rb') as f:
                    video_images.append(base64.b64encode(f.read()).decode('utf-8'))

        if not video_images:
            return False, "Failed to load frames"

        # 4. Generate expanded video caption
        tracks_text = format_tracks_for_prompt(tracks, track_colors=None, include_track_ids=False)
        source_context = get_source_context(video_name, config)
        base_video_prompt = config['prompts']['tao_video_caption'].format(
            tracks_info=tracks_text
        )
        video_prompt = f"{source_context}\n\n{base_video_prompt}" if source_context else base_video_prompt

        logger.info(f"  Generating video caption...")
        max_retries = config['model'].get('max_retries', 3)
        expanded_video = call_ollama_vision(
            model=config['model']['name'],
            base_url=config['model']['base_url'],
            images=video_images,
            prompt=video_prompt,
            timeout=config['model']['timeout'],
            max_retries=max_retries
        )

        if expanded_video:
            expanded_video = validate_and_rewrite_caption(expanded_video, "video", config)
            save_expanded_video_caption(output_path, expanded_video)
        else:
            return False, "Failed to generate video caption"

    # ========== INSTANCE-LEVEL PROCESSING ==========
    logger.info(f"  Generating {len(tracks)} instance captions...")
    expanded_instances = {}
    failed_instances = 0

    for i, track in enumerate(tracks):
        track_id = track['track_id']

        if batch_enabled:
            # Batch processing for instance
            instance_batch_config = batch_config.get('instance_level', {})
            num_instance_batches = instance_batch_config.get('total_batches', 6)
            frames_per_instance_batch = instance_batch_config.get('frames_per_batch', 5)
            instance_batch_overlap = instance_batch_config.get('batch_overlap', 1)

            # Get all frames where this track appears
            if smart_sampling:
                # Get all track frames first (without sampling)
                all_track_frames = sample_frames_for_track(
                    video_path, video_name, track_id, annotations, num_samples=999999
                )
            else:
                all_track_frames = sample_frames_for_track(
                    video_path, video_name, track_id, annotations, num_samples=999999
                )

            if not all_track_frames:
                logger.warning(f"    Track {track_id} has no visible frames, using fallback")
                expanded_instances[f"track_{track_id}"] = track['category_name']
                failed_instances += 1
                continue

            # Split track timeline into batches
            track_batches = split_track_into_batches(
                all_track_frames, num_instance_batches, instance_batch_overlap
            )

            instance_batch_descriptions = []
            instance_batch_failures = 0
            for batch_idx, batch_frames in enumerate(track_batches):
                # Sample frames from this batch (with smart sampling if enabled)
                sampled_batch_frames = sample_frames_from_batch(
                    batch_frames, frames_per_instance_batch,
                    video_name=video_name, track_id=track_id,
                    annotations=annotations, smart=smart_sampling
                )

                # Generate description for this batch
                batch_desc = generate_batch_description(
                    sampled_batch_frames, video_name, annotations, config,
                    video_track_ids, level="instance", track_info=track,
                    batch_idx=batch_idx
                )

                if batch_desc:
                    instance_batch_descriptions.append(batch_desc)
                else:
                    logger.warning(f"    Track {track_id} batch {batch_idx + 1} failed")
                    instance_batch_failures += 1

            # Check failure threshold: require at least 3/6 batches to succeed (50%)
            total_instance_batches = len(track_batches)
            min_required_batches = max(1, int(total_instance_batches * 0.5))

            if len(instance_batch_descriptions) < min_required_batches:
                logger.warning(f"    Track {track_id}: batch processing failed threshold: {len(instance_batch_descriptions)}/{total_instance_batches} succeeded (need {min_required_batches})")
                logger.info(f"    Falling back to single-pass processing for track {track_id}")

                # Fallback to single-pass
                if smart_sampling:
                    track_frame_paths = sample_frames_for_track_smart(
                        video_path, video_name, track_id, annotations, instance_num_samples
                    )
                else:
                    track_frame_paths = sample_frames_for_track(
                        video_path, video_name, track_id, annotations, instance_num_samples
                    )

                if not track_frame_paths:
                    logger.warning(f"    Track {track_id} has no visible frames (fallback), using category name")
                    expanded_instances[f"track_{track_id}"] = track['category_name']
                    failed_instances += 1
                    continue

                # Use single-pass processing logic (simplified version)
                frame_crop_pairs = []
                for frame_path in track_frame_paths:
                    if draw_bbox:
                        annotated_img, _ = prepare_frame_with_bboxes(
                            frame_path, video_name, annotations, config, video_track_ids,
                            highlight_track_id=track_id,
                            draw_labels=instance_draw_labels,
                            draw_labels_target_only=False,
                            draw_target_only=instance_target_only_bbox
                        )
                        if annotated_img is None:
                            continue

                        frame_encoded = encode_cv2_image(annotated_img)
                        crop_encoded = None

                        if enable_target_crop:
                            frame_annos = get_frame_annotations(frame_path, video_name, annotations)
                            if track_id in frame_annos:
                                bbox = frame_annos[track_id]['bbox']
                                img_h, img_w = annotated_img.shape[:2]
                                bbox_area = bbox[2] * bbox[3]
                                img_area = img_h * img_w
                                area_ratio = bbox_area / img_area if img_area > 0 else 0

                                if area_ratio < smart_crop_threshold:
                                    original_img = cv2.imread(str(frame_path))
                                    if original_img is not None:
                                        crop = generate_target_crop(
                                            original_img, bbox, padding_ratio=crop_padding_ratio
                                        )
                                        if crop is not None and crop.size > 0:
                                            crop_encoded = encode_cv2_image(crop)

                        frame_crop_pairs.append((frame_encoded, crop_encoded))

                if not frame_crop_pairs:
                    logger.warning(f"    Track {track_id} has no valid frames (fallback), using category name")
                    expanded_instances[f"track_{track_id}"] = track['category_name']
                    failed_instances += 1
                    continue

                # Interleave frames and crops
                instance_images = []
                for frame_img, crop_img in frame_crop_pairs:
                    instance_images.append(frame_img)
                    if crop_img is not None:
                        instance_images.append(crop_img)

                # Check image budget
                if len(instance_images) > max_instance_images:
                    logger.warning(f"    Track {track_id}: {len(instance_images)} images exceeds budget {max_instance_images}, truncating")
                    instance_images = instance_images[:max_instance_images]

                # Generate caption with source context
                source_context = get_source_context(video_name, config)
                base_instance_prompt = config['prompts']['tao_instance_caption'].format(
                    category_name=track['category_name'],
                    category_def=track['category_def']
                )
                instance_prompt = f"{source_context}\n\n{base_instance_prompt}" if source_context else base_instance_prompt

                expanded = call_ollama_vision(
                    model=config['model']['name'],
                    base_url=config['model']['base_url'],
                    images=instance_images,
                    prompt=instance_prompt,
                    timeout=config['model']['timeout'],
                    max_retries=config['model'].get('max_retries', 3)
                )

                instance_key = f"track_{track_id}"
                if expanded:
                    expanded = validate_and_rewrite_caption(expanded, "instance", config)
                    expanded_instances[instance_key] = expanded
                else:
                    expanded_instances[instance_key] = track['category_name']
                    failed_instances += 1
                    logger.warning(f"    Failed to generate caption for track {track_id} (fallback)")

                continue  # Skip to next track

            # Batch processing succeeded for this instance
            logger.info(f"    Track {track_id}: batch processing succeeded: {len(instance_batch_descriptions)}/{total_instance_batches} batches")

            # Save batch descriptions
            save_batch_descriptions(
                video_path, instance_batch_descriptions, "instance",
                track_id=track_id, config=config
            )

            # Synthesize final instance description
            expanded = synthesize_descriptions(
                instance_batch_descriptions, "instance", config
            )

            instance_key = f"track_{track_id}"
            if expanded:
                expanded_instances[instance_key] = expanded
            else:
                expanded_instances[instance_key] = track['category_name']
                failed_instances += 1
                logger.warning(f"    Failed to synthesize track {track_id}")

        else:
            # Original single-pass processing
            # Sample frames for this track (separate count from video-level)
            if smart_sampling:
                track_frame_paths = sample_frames_for_track_smart(
                    video_path, video_name, track_id, annotations, instance_num_samples
                )
            else:
                track_frame_paths = sample_frames_for_track(
                    video_path, video_name, track_id, annotations, instance_num_samples
                )

            if not track_frame_paths:
                logger.warning(f"    Track {track_id} has no visible frames, using fallback")
                expanded_instances[f"track_{track_id}"] = track['category_name']
                failed_instances += 1
                continue

            # Prepare frames with this track highlighted
            # NOTE: Only draw target's box (no other objects' boxes) to avoid confusion
            if draw_bbox:
                # Collect frame+crop pairs for interleaving
                frame_crop_pairs = []  # [(frame_img, crop_img or None), ...]

                for frame_path in track_frame_paths:
                    annotated_img, track_colors = prepare_frame_with_bboxes(
                        frame_path, video_name, annotations, config, video_track_ids,
                        highlight_track_id=track_id,
                        draw_labels=instance_draw_labels,  # False - no labels
                        draw_labels_target_only=False,  # No labels at all
                        draw_target_only=instance_target_only_bbox  # Only draw target's box
                    )

                    if annotated_img is None:
                        continue

                    frame_encoded = encode_cv2_image(annotated_img)
                    crop_encoded = None

                    # Smart crop: only generate when target is small
                    if enable_target_crop:
                        frame_annos = get_frame_annotations(frame_path, video_name, annotations)
                        if track_id in frame_annos:
                            bbox = frame_annos[track_id]['bbox']
                            img_h, img_w = annotated_img.shape[:2]
                            bbox_area = bbox[2] * bbox[3]
                            img_area = img_h * img_w
                            area_ratio = bbox_area / img_area if img_area > 0 else 0

                            # Only crop when target is small (below threshold)
                            if area_ratio < smart_crop_threshold:
                                original_img = cv2.imread(str(frame_path))
                                if original_img is not None:
                                    crop = generate_target_crop(
                                        original_img, bbox, padding_ratio=crop_padding_ratio
                                    )
                                    if crop is not None and crop.size > 0:
                                        crop_encoded = encode_cv2_image(crop)

                    frame_crop_pairs.append((frame_encoded, crop_encoded))

                if not frame_crop_pairs:
                    expanded_instances[f"track_{track_id}"] = track['category_name']
                    failed_instances += 1
                    logger.warning(f"    Failed to load frames for track {track_id}")
                    continue

                # Interleave frames and crops: frame1→crop1→frame2→crop2...
                all_instance_images = []
                for frame_img, crop_img in frame_crop_pairs:
                    all_instance_images.append(frame_img)
                    if crop_img is not None:
                        all_instance_images.append(crop_img)

                # Apply image budget limit
                if len(all_instance_images) > max_instance_images:
                    logger.info(f"    Track {track_id}: trimming {len(all_instance_images)} images to {max_instance_images}")
                    all_instance_images = all_instance_images[:max_instance_images]

                # Safety check: ensure we have images
                if not all_instance_images:
                    expanded_instances[f"track_{track_id}"] = track['category_name']
                    failed_instances += 1
                    logger.warning(f"    Track {track_id}: no valid images after processing")
                    continue

                logger.debug(f"    Track {track_id}: sending {len(all_instance_images)} images")

            else:
                # Without bbox, use the track-specific frames directly
                all_instance_images = []
                for frame_path in track_frame_paths:
                    with open(frame_path, 'rb') as f:
                        all_instance_images.append(base64.b64encode(f.read()).decode('utf-8'))
                # Apply budget limit
                if len(all_instance_images) > max_instance_images:
                    all_instance_images = all_instance_images[:max_instance_images]

            # Prompt with source context (no longer includes track_id to prevent pollution)
            source_context = get_source_context(video_name, config)
            base_instance_prompt = config['prompts']['tao_instance_caption'].format(
                category_name=track['category_name'],
                category_def=track['category_def']
            )
            instance_prompt = f"{source_context}\n\n{base_instance_prompt}" if source_context else base_instance_prompt

            max_retries = config['model'].get('max_retries', 3)
            expanded = call_ollama_vision(
                model=config['model']['name'],
                base_url=config['model']['base_url'],
                images=all_instance_images,
                prompt=instance_prompt,
                timeout=config['model']['timeout'],
                max_retries=max_retries
            )

            instance_key = f"track_{track_id}"
            if expanded:
                expanded = validate_and_rewrite_caption(expanded, "instance", config)
                expanded_instances[instance_key] = expanded
            else:
                expanded_instances[instance_key] = track['category_name']
                failed_instances += 1
                logger.warning(f"    Failed to expand track {track_id}")

        # Progress indicator
        if (i + 1) % 10 == 0:
            logger.info(f"    Processed {i + 1}/{len(tracks)} instances")

    save_expanded_instance_captions(output_path, expanded_instances)

    if failed_instances > 0:
        return True, f"OK (with {failed_instances} fallback instances)"
    return True, "OK"


def main():
    """Main entry point."""
    # Load configuration
    script_dir = Path(__file__).parent
    config_path = script_dir / "tao_config.yaml"

    if not config_path.exists():
        logger.error(f"Configuration file not found: {config_path}")
        return

    config = load_config(str(config_path))
    logger.info("Configuration loaded")

    # Validate prompt compatibility
    validate_prompt_compatibility(config)

    # Check OpenCV availability
    try:
        import cv2
        logger.info(f"OpenCV version: {cv2.__version__}")
    except ImportError:
        logger.error("OpenCV (cv2) is required. Install with: pip install opencv-python")
        return

    root = Path(config['data']['root_dir'])

    # Load TAO annotations for each split
    annotations = {}
    for split in config['data']['splits']:
        anno_rel = config['data']['annotations'].get(split)
        if anno_rel:
            anno_path = root / anno_rel
            if anno_path.exists():
                annotations[split] = load_tao_annotations(str(anno_path))
            else:
                logger.warning(f"Annotation file not found: {anno_path}")

    if not annotations:
        logger.error("No annotation files loaded")
        return

    # Get video folders
    video_folders = get_tao_video_folders(config)

    if not video_folders:
        logger.error("No video folders found")
        return

    logger.info(f"Found {len(video_folders)} video folders")

    # Apply max_videos_per_run limit if specified
    max_videos = config['batch'].get('max_videos_per_run')
    if max_videos:
        video_folders = video_folders[:max_videos]
        logger.info(f"Limited to {max_videos} videos per run")

    # Load progress
    progress = load_progress(config)
    skipped_count = 0

    # Check if we should skip existing files
    skip_existing = config.get('batch_processing', {}).get('skip_existing', True)

    # Process each video
    results = []
    total = len(video_folders)

    for i, (video_path, video_name) in enumerate(video_folders, 1):
        # Use video_name as progress key
        # Skip if configured to skip existing and video is already processed
        if skip_existing and (video_name in progress or is_already_processed(video_path, config)):
            skipped_count += 1
            continue

        # Determine split for annotation lookup
        split = video_name.split('/')[0]
        if split not in annotations:
            logger.warning(f"No annotations for split: {split}")
            continue

        logger.info(f"\n[{i}/{total}] {video_name}")
        success, message = process_tao_video(
            video_path,
            video_name,
            annotations[split],
            config
        )
        results.append((video_name, success, message))

        # Save progress after each successful video
        if success:
            progress[video_name] = True
            save_progress(config, progress)

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    success_count = sum(1 for _, s, _ in results if s)
    logger.info(f"Total videos: {total}")
    logger.info(f"Skipped (already done): {skipped_count}")
    logger.info(f"Processed this run: {len(results)}")
    logger.info(f"Success: {success_count}")
    logger.info(f"Failed: {len(results) - success_count}")

    # Show first few results
    if results:
        logger.info("\nResults:")
        for name, success, message in results[:20]:
            status = "OK" if success else "FAILED"
            logger.info(f"  [{status}] {name}: {message}")
        if len(results) > 20:
            logger.info(f"  ... and {len(results) - 20} more")


if __name__ == "__main__":
    main()
