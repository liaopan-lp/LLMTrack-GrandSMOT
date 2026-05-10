import json
import sys
from mmdet.datasets.api_wrappers import COCO
from collections import defaultdict


def check_json_integrity(json_path: str):
    """
    检查 COCO 风格的 JSON：
    1. 检查 'videos' 列表中的条目是否有 'summary', 'caption', 'relation'
       a. 键是否缺失 (Missing Key)
       b. 值是否为空 (Empty Value, e.g., null, "", [], {})
    2. 检查 'images' 中的 video_id 是否都能在 'videos' 列表中找到。
    """
    print(f"🚀 开始检查文件: {json_path}\n")

    # 1. 完整加载一次 JSON 数据
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"❌ 严重错误: 无法加载或解析 JSON 文件。\n{e}")
        return

    # 2. 初始化 COCO API (用于读取 images)
    try:
        coco = COCO(json_path)
    except Exception as e:
        print(f"❌ 严重错误: 无法初始化 COCO API，请检查 'images', 'annotations', 'categories' 格式。\n{e}")
        return

    # --- 检查点 1: 检查 'videos' 列表中的条目 ---
    print("--- 检查点 1: 检查 'videos' 列表中的条目内容 ---")
    if 'videos' not in data:
        print("❌ 严重错误: JSON 文件中没有 'videos' 键。")
        return

    videos_data = data.get('videos', [])
    video_dict_keys = set()

    # 用于存储问题
    videos_with_missing_keys = defaultdict(list)
    videos_with_empty_values = defaultdict(list)

    keys_to_check = ['summary', 'caption', 'relation']

    for video_entry in videos_data:
        if 'id' not in video_entry:
            print("  - 发现一个 'videos' 条目没有 'id'，已跳过。")
            continue

        video_id = video_entry['id']
        video_dict_keys.add(video_id)  # 记录这个 ID 存在

        for key in keys_to_check:
            if key not in video_entry:
                # 问题 1: 键本身不存在
                videos_with_missing_keys[video_id].append(key)
            elif not video_entry[key]:
                # 问题 2: 键存在，但值是 "falsy" (None, "", [], {})
                # 注意：这也会捕获 0 或 False，但在本场景下（summary/caption/relation）
                # 我们主要关心 None, "", [], {}，这些都是 "falsy"
                videos_with_empty_values[video_id].append(key)

    # 报告 "键缺失"
    if not videos_with_missing_keys:
        print("✅ [键缺失] 通过: 'videos' 列表中的所有条目都包含所需键。")
    else:
        print(f"⚠️ [键缺失] 发现 {len(videos_with_missing_keys)} 个 'videos' 条目缺少键：")
        for vid, keys in videos_with_missing_keys.items():
            print(f"  - Video ID {vid}: 缺少 {', '.join(keys)}")

    # 报告 "值为空"
    if not videos_with_empty_values:
        print("✅ [值为空] 通过: 'videos' 列表中的所有条目都有非空值。")
    else:
        print(f"⚠️ [值为空] 发现 {len(videos_with_empty_values)} 个 'videos' 条目值为空 (null, \"\", [], {{}}):")
        for vid, keys in videos_with_empty_values.items():
            print(f"  - Video ID {vid}: {', '.join(keys)} 的值为空")

    print("\n" + "=" * 40 + "\n")

    # --- 检查点 2: 检查 'images' 和 'videos' 的 ID 一致性 ---
    print("--- 检查点 2: 检查 'images' 中的 video_id 是否存在于 'videos' 列表中 ---")
    print("   (这个问题仍然会导致你原代码的 'video_dict[v_id]' 处崩溃)")

    img_ids = coco.get_img_ids()
    raw_imgs = coco.load_imgs(img_ids)

    # 收集所有来自 'images' 的 video_id
    image_video_ids = set()
    single_video_id_count = 0

    for raw_img_info in raw_imgs:
        if 'video_id' not in raw_img_info:
            single_video_id_count += 1
        else:
            image_video_ids.add(raw_img_info['video_id'])

    # 找出在 'images' 中但不在 'videos' 列表中的 ID
    mismatched_ids = image_video_ids - video_dict_keys

    if not mismatched_ids:
        print("✅ [ID 匹配] 通过: 所有 'images' 中的 'video_id' 都能在 'videos' 列表中找到。")
    else:
        print(f"⚠️ [ID 匹配] 发现 {len(mismatched_ids)} 个 'video_id' 存在于 'images' 中, 但不存在于 'videos' 列表：")
        mismatched_list = sorted(list(mismatched_ids))
        if len(mismatched_list) > 20:
            print(f"  - ID 示例: {mismatched_list[:20]}... (及其他 {len(mismatched_list) - 20} 个)")
        else:
            print(f"  - ID 列表: {mismatched_list}")

    if single_video_id_count > 0:
        print(f"\nℹ️ 提示: 发现了 {single_video_id_count} 张图片没有 'video_id'。")
        print("  (在你的代码中, 它们会被分配 100001+ 的ID, 也会导致 ID 匹配失败)")

    print("\n--- 检查完成 ---")


if __name__ == "__main__":


    json_file_path = r"H:\data\BenSMOT\annotations\train.json"
    check_json_integrity(json_file_path)