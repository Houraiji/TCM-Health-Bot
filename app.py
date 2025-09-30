import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from threading import Thread
import gradio as gr
import uvicorn

MODEL_PATH = "./fine_tuned_model"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SYSTEM_PROMPT = "你是一位精通中医药理的专家，请根据用户的问题，提供专业、详细且包含思考过程的回答。"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
).to(DEVICE).eval()
print("✅ 模型加载完成！")

app = FastAPI()

def stream_generator(question: str):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question}
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(DEVICE)
    
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    generation_kwargs = dict(model_inputs, streamer=streamer, max_new_tokens=2048)
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    # 从streamer中逐块yield出新生成的文本
    for new_text in streamer:
        yield new_text

@app.post("/ask_stream")
async def ask_stream(body: dict):
    question = body.get("question", "")
    return StreamingResponse(stream_generator(question), media_type="text/plain")

def gradio_chat_interface(question, history):
    # Gradio 的每次交互都会调用这个函数
    # 我们在这里调用 stream_generator 并返回一个生成器
    return stream_generator(question)

# 使用 Gradio 的 ChatInterface 快速构建界面
demo = gr.ChatInterface(
    fn=gradio_chat_interface,
    title="🌿 智能中医药健康咨询助手",
    description="一个基于Qwen微调模型构建的中医药问答机器人。请输入您的问题开始咨询。",
    examples=[["请问“六味地黄丸”的配方和功效是什么？"], ["什么是“肝火旺盛”？有哪些症状？"]]
)

app = gr.mount_gradio_app(app, demo, path="/")

# --- 8. (可选) 运行 FastAPI 服务器 ---
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
