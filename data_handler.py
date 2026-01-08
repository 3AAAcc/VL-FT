import json
import os
import random

def convert_to_qwen2_vl_format():
    # --- 配置路径 ---
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    IMAGE_DIR = os.path.join(CURRENT_DIR, 'images') # 假设你的图片在 images 文件夹
    INPUT_JSON = os.path.join(CURRENT_DIR, 'captions.json')
    OUTPUT_JSONL = os.path.join(CURRENT_DIR, 'qwen2_vl_train.jsonl')
    
    # 指令（所有样本通用，让模型知道干什么）
    PROMPT = "Describe this clothing item in detail."

    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    all_samples = []
    for img_file, caption_text in raw_data.items():
        # 构建绝对路径 (非常重要，否则训练脚本找不到图)
        img_path = os.path.abspath(os.path.join(IMAGE_DIR, img_file))
        
        # 按照 Qwen2-VL 标准格式构建字典
        sample = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": f"file://{img_path}"},
                        {"type": "text", "text": PROMPT}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": caption_text}
                    ]
                }
            ]
        }
        all_samples.append(sample)

    # 划分并保存为 JSONL
    random.shuffle(all_samples)
    with open(OUTPUT_JSONL, 'w', encoding='utf-8') as f:
        for entry in all_samples:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    print(f"转换完成，共 {len(all_samples)} 条数据，已保存至 {OUTPUT_JSONL}")

if __name__ == '__main__':
    convert_to_qwen2_vl_format()