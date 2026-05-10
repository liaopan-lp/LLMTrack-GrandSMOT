import json
import os
import argparse
import sys
from lxml import etree  # 使用 lxml 来处理带命名空间的 XML
from mmdet.datasets.api_wrappers import COCO
from collections import defaultdict


# --- 辅助函数：解析器 ---

def parse_summary(video_folder_path: str) -> str:
    """从 video_caption.txt 读取摘要"""
    file_path = os.path.join(video_folder_path, 'video_caption.txt')
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except FileNotFoundError:
        print(f"  - 警告: 'summary' 缺失, {file_path} 未找到。")
        return ""  # 返回空字符串，而不是 None


def parse_caption(video_folder_path: str) -> dict:
    """从 instance_captions.txt 读取实例标题"""
    file_path = os.path.join(video_folder_path, 'instance_captions.txt')
    captions_dict = {}
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            id = 0
            for line in f:
                line = line.strip()
                if ':' in line:
                    obj_id, text = line.split(':', 1)
                    captions_dict[id] = text.strip()
                    id += 1
    except FileNotFoundError:
        print(f"  - 警告: 'caption' 缺失, {file_path} 未找到。")
    return captions_dict


def parse_relation(video_folder_path: str) -> list:
    """从 interactions.graphml 读取关系"""
    file_path = os.path.join(video_folder_path, 'interactions.graphml')
    relations_list = []

    # GraphML 使用命名空间, 必须定义
    ns = {'g': 'http://graphml.graphdrawing.org/xmlns'}

    try:
        # 使用 lxml.etree.parse 来正确处理
        tree = etree.parse(file_path)
        root = tree.getroot()

        # 1. 找到 'relationship' 对应的 key id (例如 'd0')
        key_id = None
        for key_elem in root.xpath('//g:key[@attr.name="relationship"]', namespaces=ns):
            key_id = key_elem.get('id')
            break

        if key_id is None:
            # print(f"  - 提示: 'relation' 为空, {file_path} 中没有 'relationship' 键。")
            return []  # 文件存在但没有关系

        # 2. 查找所有 'edge' 并提取数据
        for edge_elem in root.xpath('//g:edge', namespaces=ns):
            source = edge_elem.get('source')
            target = edge_elem.get('target')

            # 查找 'data' 元素
            data_elem = edge_elem.xpath(f'./g:data[@key="{key_id}"]', namespaces=ns)
            relationship_data = data_elem[0].text if data_elem and data_elem[0].text else None

            if source and target and relationship_data:
                relations_list.append({
                    'source': source,
                    'target': target,
                    'relationship': relationship_data.strip()
                })

    except (FileNotFoundError, etree.XMLSyntaxError) as e:
        if isinstance(e, FileNotFoundError):
            print(f"  - 警告: 'relation' 缺失, {file_path} 未找到。")
        else:
            print(f"  - 警告: 'relation' 无法解析, {file_path} XML 错误: {e}")

    return relations_list


# --- 主逻辑 ---

def repair_json(json_path: str, dataset_root: str, output_path: str):
    """
    加载 JSON，查找缺失值，从数据集中读取并填充，然后保存到新文件。
    """
    print(f"🚀 1. 正在加载 JSON 文件: {json_path}")
    try:
        coco = COCO(json_path)
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"❌ 严重错误: 无法加载或解析 JSON 文件。\n{e}")
        return

    if 'videos' not in data:
        print("❌ 严重错误: JSON 中没有 'videos' 键。")
        return

    print("🗺️ 2. 正在构建 Video ID 到文件夹路径的映射...")
    # 这个映射是关键：{ "video_id": "train/dancing_with_child/01Ss_Kfo6ag_0" }
    video_path_map = {}
    video_ids_from_json = {v['id'] for v in data['videos']}

    img_ids = coco.get_img_ids()
    for img_id in img_ids:
        img_info = coco.load_imgs([img_id])[0]
        video_id = img_info.get('video_id')

        # 如果这个 video_id 在 'videos' 列表中，并且我们还没找到它的路径
        if video_id in video_ids_from_json and video_id not in video_path_map:
            file_name = img_info['file_name']
            # file_name = "train/dancing_with_child/01Ss_Kfo6ag_0/imgs/001.jpg"
            # 我们需要 "train/dancing_with_child/01Ss_Kfo6ag_0"
            video_folder_rel_path = os.path.dirname(os.path.dirname(file_name))
            video_path_map[video_id] = video_folder_rel_path

    print(f"   ...映射构建完毕。共找到 {len(video_path_map)} 个 video ID 的路径。")

    print(f"🛠️ 3. 开始检查和修复 'videos' 列表 ({len(data['videos'])} 个条目)...")

    repaired_count = defaultdict(int)
    keys_to_check = ['summary', 'caption', 'relation']

    # 遍历 'videos' 列表中的每一项
    for video_entry in data['videos']:
        video_id = video_entry['id']

        if video_id not in video_path_map:
            print(f"  - 警告: 无法在 'images' 中找到 video_id '{video_id}' 的任何图像。")
            print("     无法确定其文件夹路径，跳过修复。")
            continue

        # 获取此视频的绝对路径
        video_folder_rel_path = video_path_map[video_id]
        video_folder_abs_path = os.path.join(dataset_root, video_folder_rel_path)

        if not os.path.exists(video_folder_abs_path):
            print(f"  - 警告: 路径 {video_folder_abs_path} 不存在, 跳过 video_id '{video_id}'")
            continue

        needs_repair = False

        # 检查 'summary'
        if not video_entry.get('summary'):  # 检查 "falsy" 值 (None, "")
            needs_repair = True
            repaired_summary = parse_summary(video_folder_abs_path)
            video_entry['summary'] = repaired_summary
            if repaired_summary:
                repaired_count['summary'] += 1

        # 检查 'caption'
        if not video_entry.get('caption'):  # 检查 (None, "", [], {})
            needs_repair = True
            repaired_caption = parse_caption(video_folder_abs_path)
            video_entry['caption'] = repaired_caption
            if repaired_caption:
                repaired_count['caption'] += 1

        # 检查 'relation'
        if not video_entry.get('relation'):  # 检查 (None, "", [], {})
            needs_repair = True
            repaired_relation = parse_relation(video_folder_abs_path)
            video_entry['relation'] = repaired_relation
            if repaired_relation:
                repaired_count['relation'] += 1

        if needs_repair:
            print(f"  -> 已检查/修复 Video ID: {video_id}")

    print("\n✅ 4. 修复完成。统计：")
    print(f"   - 修复了 {repaired_count['summary']} 个 'summary' (摘要)")
    print(f"   - 修复了 {repaired_count['caption']} 个 'caption' (实例标题)")
    print(f"   - 修复了 {repaired_count['relation']} 个 'relation' (关系)")

    # 5. 保存新的 JSON 文件
    print(f"\n💾 5. 正在将修复后的数据保存到: {output_path}")
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"❌ 严重错误: 无法写入新的 JSON 文件。\n{e}")
        return

    print("\n🎉 全部完成！")


# --- 命令行入口 ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="修复 COCO 风格 JSON 中的空 'videos' 字段。")
    parser.add_argument(
        "--json_file",
        default=r"H:\data\BenSMOT\annotations\train.json",
        type=str,
        help="有问题的原始 JSON 标注文件路径 (例如: annotations.json)"
    )
    parser.add_argument(
        "--dataset_root",
        default=r"H:\data\BenSMOT\train",
        type=str,
        help="数据集的根目录路径 (例如: ./BenSMOT)"
    )
    parser.add_argument(
        "--output_file",
        default=r"H:\data\BenSMOT\annotations\train_true.json",
        type=str,
        help="修复后新 JSON 文件的保存路径 (例如: annotations.repaired.json)"
    )

    args = parser.parse_args()

    repair_json(args.json_file, args.dataset_root, args.output_file)