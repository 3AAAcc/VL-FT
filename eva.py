import json
import torch
import os
from tqdm import tqdm
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider

# ================= 配置区 =================
MODEL_PATH = "./output/Qwen2-VL-2B-Instruct/v13-20260108-002452/checkpoint-600-merged"  # 模型本地路径
DATA_JSONL = "qwen2_vl_train.jsonl"      # 你生成的数据路径
NUM_SAMPLES = 2000                        # 评估前多少条数据（建议先设50测试）
MAX_PIXELS = 448 * 28 * 28              # 限制分辨率，防止6GB显存溢出
# =========================================

def load_model_and_processor(path):
    print(f"正在以 4-bit 模式加载模型 (显存优化)...")
    
    # 配置 4-bit 量化
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        path,
        torch_dtype=torch.float16,
        quantization_config=bnb_config,
        device_map="auto",
    )
    
    # 设置分辨率限制（在processor层面全局生效）
    processor = AutoProcessor.from_pretrained(
        path, 
        min_pixels=256*28*28, 
        max_pixels=MAX_PIXELS
    )
    return model, processor

def run_inference(model, processor, messages):
    """单条推理逻辑"""
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to("cuda")

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=64)
        # 裁剪掉输入的 Prompt 部分
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
    return output_text[0]

def calculate_metrics(results):
    """计算 CIDEr 和 BLEU 分数"""
    print("\n--- 正在计算评估指标 ---")
    gts = {}  # Ground Truths
    res = {}  # Results (Predictions)
    
    for i, item in enumerate(results):
        # pycocoevalcap 要求格式: {id: [text]}
        gts[str(i)] = [item['ground_truth']]
        res[str(i)] = [item['prediction']]

    # 计算 BLEU
    bleu_scorer = Bleu(4)
    bleu_score, _ = bleu_scorer.compute_score(gts, res)
    
    # 计算 CIDEr
    cider_scorer = Cider()
    cider_score, _ = cider_scorer.compute_score(gts, res)

    print(f"BLEU-4: {bleu_score[3]:.4f}")
    print(f"CIDEr:  {cider_score:.4f}")
    return {"BLEU-4": bleu_score[3], "CIDEr": cider_score}

def main():
    # 1. 加载模型
    model, processor = load_model_and_processor(MODEL_PATH)

    # 2. 加载数据
    with open(DATA_JSONL, 'r', encoding='utf-8') as f:
        all_data = [json.loads(line) for line in f]
    
    test_samples = all_data[:NUM_SAMPLES]

    # 3. 单张推理测试（取第一张）
    print("\n--- 执行单张图片测试 ---")
    first_sample = test_samples[0]
    msg = first_sample["messages"][:1] # 只取 user 部分
    gt = first_sample["messages"][1]["content"][0]["text"]
    
    pred = run_inference(model, processor, msg)
    print(f"图片路径: {msg[0]['content'][0]['image']}")
    print(f"模型预测: {pred}")
    print(f"标准答案: {gt}")

    # 4. 批量推理评估
    print(f"\n--- 正在批量推理 {NUM_SAMPLES} 条数据 ---")
    eval_results = []
    for item in tqdm(test_samples):
        user_msg = item["messages"][:1]
        ground_truth = item["messages"][1]["content"][0]["text"]
        
        try:
            prediction = run_inference(model, processor, user_msg)
            eval_results.append({
                "prediction": prediction,
                "ground_truth": ground_truth
            })
        except Exception as e:
            print(f"跳过报错样本: {e}")

    # 5. 计算分数
    calculate_metrics(eval_results)

if __name__ == "__main__":
    main()