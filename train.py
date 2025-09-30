"""
@File    ：train_tcm.py
@author  ：AiTao
@Date    ：2025/9/30 9:45
"""
import json
import torch
from datasets import load_dataset
from transformers import(
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
import swanlab
import os
os.environ["CUDA_VISIBLE_DEVICES"] = '4,6'


SYSTEM_PROMPT = "你是一位精通中医药理的专家，请根据用户的问题，提供专业、详细且包含思考过程的回答。"
MAX_LENGTH = 2048

# 使用的模型
MODEL_PATH = "./models/Qwen/Qwen3-0.6B"

# 蒸馏后的数据集路径(DeepSeek蒸馏的传统中医数据集，原始数据来源于网络，未进行人工审查。)
TRAIN_DATA_PATH = "./tcm_train.jsonl"
VAL_DATA_PATH = "./tcm_val.jsonl"

# training 后的模型保存目录
OUTPUT_DIR = "./output/Qwen3-0.6B-TCM-distill"

swanlab.config.update({
    "model": "Qwen/Qwen3-0.6B", # 基础模型
    "prompt": SYSTEM_PROMPT,
    "max_length": MAX_LENGTH,
})


# 定义数据处理函数并加载和预处理数据集
def procces_func(example, tokenizer):
    """
        预处理数据集, 用于适配 instruction-output 格式
    """
    user_question = example['instruction']
    model_answer = example['output']

    message_for_prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_question}
    ]
    prompt_text = tokenizer.apply_chat_template(
        message_for_prompt,
        tokenize=False,
        add_generation_prompt=True
    )
    prompt_tokens= tokenizer(prompt_text, add_special_tokens=False)
    answer_tokens = tokenizer(model_answer + tokenizer.eos_token, add_special_tokens=False)

    input_ids = prompt_tokens["input_ids"] + answer_tokens["input_ids"]
    attention_mask = prompt_tokens["attention_mask"] + answer_tokens["attention_mask"]

    labels = [-100] * len(prompt_tokens["input_ids"]) + answer_tokens["input_ids"]

    if len(input_ids) > MAX_LENGTH:
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }

# 加载toeknizer, model
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = load_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float32

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=False, trust_remote_code= True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=dtype,
    trust_remote_code=True,
    device_map={"": device}
)

try:
    train_dataset = load_dataset("json", data_files=TRAIN_DATA_PATH, split='train')
    val_dataset = load_dataset("json", data_files=VAL_DATA_PATH, split='train')
    print("✅ 数据集加载成功。")
    print(f"训练集样本数: {len(train_dataset)}")
    print(f"验证集样本数: {len(val_dataset)}")



except FileNotFoundError as e:
    print(f"❌ 错误: 找不到数据文件。请检查 Cell 3 中的路径设置是否正确。\n{e}")

# token化
tokenized_train_dataset = train_dataset.map(
    lambda x: procces_func(x, tokenizer),
    remove_columns= train_dataset.column_names,
    desc="正在处理数据集"
)
tokenized_val_dataset = val_dataset.map(
    lambda x: procces_func(x, tokenizer),
    remove_columns= val_dataset.column_names,
    desc="正在处理数据集"
)

print("\n✅ 数据集Token化完成。")

# 查看3个样本
for i in range(3):
    print(f"\n样本 {i+1}:")
    print("输入IDs:", tokenized_train_dataset[i]['input_ids'])
    print("注意力掩码:", tokenized_train_dataset[i]['attention_mask'])
    print("标签:", tokenized_train_dataset[i]['labels'])


# 对齐长度
data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100)

# 配置训练参数
training_args = TrainingArguments(
    output_dir = OUTPUT_DIR,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,

    per_device_eval_batch_size=4,
    eval_strategy="steps",
    eval_steps=100,

    learning_rate=1.5e-5,
    num_train_epochs=2,
    warmup_ratio=0.1,
    weight_decay=0.01,

    #other setting
    logging_steps=10,
    save_steps=100,
    save_total_limit=3,
    load_bset_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

    gradient_checkpointing=True,
    bf16=torch.cuda.is_available(),
    report_to='swanlab',
    run_name="qwen-0.6b-still-ds-tcm"
)

if training_args.gradient_checkpointing:
    model.enable_input_require_grads()

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train_dataset,
    eval_dataset=tokenized_val_dataset,
    data_collator=data_collator
)

print("\n✅ 训练器配置完成。开始训练...\n")
trainer.train()
print("\n✅ 训练完成。")