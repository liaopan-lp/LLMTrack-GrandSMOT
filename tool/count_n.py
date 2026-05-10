import nltk
from nltk.corpus import wordnet as wn
from nltk.tokenize import word_tokenize, sent_tokenize
import re
from collections import Counter
import argparse
import sys
import json
from nltk.stem import WordNetLemmatizer


# 下载必要的nltk数据
def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet')
    try:
        nltk.data.find('corpora/omw-1.4')
    except LookupError:
        nltk.download('omw-1.4')


# 判断一个词是否是代表物体的名词
def is_object_noun(word):
    # 获取词的名词同义词集
    synsets = wn.synsets(word, pos=wn.NOUN)
    if not synsets:
        return False

    # 检查前3个同义词集的定义是否与物体相关
    for synset in synsets[:3]:
        definition = synset.definition().lower()
        # 排除抽象概念
        if any(term in definition for term in
               ['process', 'activity', 'quality', 'state', 'relation', 'group', 'idea', 'concept']):
            continue
        # 检查是否与物理实体相关
        if any(term in definition for term in
               ['object', 'device', 'tool', 'instrument', 'machine', 'part', 'structure', 'material', 'substance']):
            return True

        # 检查上位词路径是否包含'physical_entity'
        hypernym_paths = synset.hypernym_paths()
        for path in hypernym_paths:
            for node in path:
                if 'physical_entity' in node.name():
                    return True
    return False


# 处理文本并提取物体名词
# 处理文本并提取物体名词
def process_text(text):
    # 去除URL、特殊字符等
    clean_text = re.sub(r'http\S+|www\S+|[^\w\s]', '', text)

    # 分句和分词
    sentences = sent_tokenize(clean_text)
    all_nouns = []
    lemmatizer = WordNetLemmatizer()

    for sentence in sentences:
        words = word_tokenize(sentence)
        for word in words:
            # 检查是否为英文单词且长度大于2
            if re.match(r'^[a-zA-Z]+$', word) and len(word) > 2:
                # 转换为小写
                word_lower = word.lower()
                if is_object_noun(word_lower):
                    # 词形还原，处理单复数
                    lemma = lemmatizer.lemmatize(word_lower, pos='n')
                    all_nouns.append(lemma)

    return all_nouns


# 读取JSON文件内容并提取英文描述
def read_json_file(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            json_data = json.load(file)
            # 提取所有值（英文描述）并合并为一个文本
            all_descriptions = ' '.join(json_data.values())
            return all_descriptions
    except FileNotFoundError:
        print(f"错误: JSON文件 '{file_path}' 不存在。")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"错误: 无法解析JSON文件 '{file_path}': {e}")
        sys.exit(1)
    except Exception as e:
        print(f"错误: 读取JSON文件 '{file_path}' 时发生异常: {e}")
        sys.exit(1)


# 主函数
def main():
    parser = argparse.ArgumentParser(description='统计JSON文件中代表物体的英文名词')
    parser.add_argument('--file_path', default=r"H:\data\BenSMOT\video_summary.json", help='输入JSON文件的路径')
    parser.add_argument('-o', '--output', help='输出结果文件的路径', default='./output.txt ')
    parser.add_argument('-n', '--number', type=int, default=70, help='显示前N个最常见的名词 (默认: 10)')
    args = parser.parse_args()

    # 下载必要的数据
    download_nltk_data()

    # 读取JSON文件并提取英文描述
    text = read_json_file(args.file_path)

    # 处理文本并提取物体名词
    nouns = process_text(text)

    # 统计词频
    noun_counts = Counter(nouns)

    # 输出结果
    if args.output:
        try:
            with open(args.output, 'w', encoding='utf-8') as out_file:
                out_file.write("物体英文名词统计结果:\n")
                out_file.write("-" * 30 + "\n")
                for noun, count in noun_counts.most_common(args.number):
                    out_file.write(f"{noun}. ")

            print(f"结果已保存到文件: {args.output}")
        except Exception as e:
            print(f"错误: 无法写入文件 '{args.output}': {e}")
    else:
        print("物体英文名词统计结果:")
        print("-" * 30)
        for noun, count in noun_counts.most_common(args.number):
            print(f"{noun}: {count}")


if __name__ == "__main__":
    main()
