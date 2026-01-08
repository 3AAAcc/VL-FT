@echo off
set CUDA_VISIBLE_DEVICES=0

swift sft --model ./Qwen2-VL-2B-Instruct --dataset qwen2_vl_train_fixed.jsonl --train_type lora --per_device_train_batch_size 1 --gradient_accumulation_steps 16 --quant_bits 4 --learning_rate 1e-4 --lora_rank 8 --lora_alpha 32 --freeze_vit true --template qwen2_vl --save_steps 50 --eval_steps 50 --system "You are a helpful assistant." --max_pixels 200704

pause