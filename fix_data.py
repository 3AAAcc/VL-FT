import json

input_file = 'qwen2_vl_train.jsonl'
output_file = 'qwen2_vl_train_fixed.jsonl'

with open(input_file, 'r', encoding='utf-8') as f_in, \
     open(output_file, 'w', encoding='utf-8') as f_out:
    for line in f_in:
        data = json.loads(line)
        # 遍历消息找到图片路径并修改
        for msg in data['messages']:
            if isinstance(msg['content'], list):
                for item in msg['content']:
                    if item.get('type') == 'image':
                        # 去掉 file:// 前缀
                        if item['image'].startswith('file://'):
                            item['image'] = item['image'].replace('file://', '')
        
        f_out.write(json.dumps(data, ensure_ascii=False) + '\n')

print("路径修复完成！新文件为: qwen2_vl_train_fixed.jsonl")