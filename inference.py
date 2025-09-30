import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4"  # 设置使用的GPU编号

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
from peft import PeftModel

# --- 1. 定义你的模型和适配器路径 ---
# 基础模型必须和训练时完全一样
base_model_path = "./models/Qwen/Qwen3-0.6B"
# # 你保存LoRA适配器的路径
# lora_adapter_path = "./output/Qwen3-8B-lora/lora_adapter_final"

# --- 2. 加载分词器 ---
tokenizer = AutoTokenizer.from_pretrained(
    base_model_path,
    trust_remote_code=True
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# --- 3. 加载量化的基础模型 ---
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    trust_remote_code=True,
    device_map="auto",
    torch_dtype=torch.float16,
    load_in_4bit=True
)

# --- 4. 将LoRA适配器融合到基础模型中 ---
# # 这是最关键的一步
# print("🚀 正在融合LoRA适配器...")
# model = PeftModel.from_pretrained(base_model, lora_adapter_path)

# # (可选但推荐) 合并模型权重，让推理速度更快
# model = model.merge_and_unload()
# print("✅ LoRA适配器融合完成！")

model = base_model
print("✅ 模型准备就绪！")

# --- 5. 进行预测 ---
prompt = "你是一位精通中医药理的专家，请根据用户的问题，提供专业、详细且包含思考过程的回答。"
question = "讲一下乳康颗粒的性状。"

# 使用Qwen3的对话模板
messages = [
    {"role": "system", "content": prompt},
    {"role": "user", "content": question}
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

# 流式生成
streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

print("\n=== 预测结果 ===")
print(f"问题：{question}")

with torch.no_grad():
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=2048,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        streamer=streamer
    )

# # 解码时跳过输入部分
# generated_ids = generated_ids[:, len(model_inputs["input_ids"][0]):]
# response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

# print("\n=== 预测结果 ===")
# print(f"问题：{question}")
# print(f"模型回答：{response}")