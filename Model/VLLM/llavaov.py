import os
import torch
from PIL import Image
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def llavaov_load(model_name="AI-ModelScope/llava-onevision-qwen2-7b-ov-hf",device="auto"):
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
    model_name,
    device_map=device,
    torch_dtype=torch.float16, 
    low_cpu_mem_usage=True, 
    )
    processor = AutoProcessor.from_pretrained(model_name)
    return model,processor

def llavaov_inf(model,processor,prompt,image,gen_kwargs):
    image = Image.open(image)
    messages = [
    {"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": prompt}
    ]}
    ]
    input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(
        images=image,
        text=input_text,
        add_special_tokens=False,
        return_tensors="pt"
    ).to(model.device)

    output = model.generate(**inputs, **gen_kwargs)
    output_text = processor.decode(output[0][2:], skip_special_tokens=True)
    return output_text.split("assistant\n")[-1]