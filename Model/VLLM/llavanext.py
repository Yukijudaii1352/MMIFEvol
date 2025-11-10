import os
import torch
from PIL import Image
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def llavanext_load(model_name="llava-hf/llama3-llava-next-8b-hf",device="auto"):
    model = LlavaNextForConditionalGeneration.from_pretrained(
    model_name,
    device_map=device,
    )
    processor = LlavaNextProcessor.from_pretrained(model_name)
    return model,processor

def llavanext_inf(model,processor,prompt,image,gen_kwargs):
    if "http" in image:
        import requests
        from io import BytesIO
        response = requests.get(image)
        image = Image.open(BytesIO(response.content)).convert("RGB")
    else:
        image = Image.open(image).convert("RGB")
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
    output_text = processor.decode(output[0], skip_special_tokens=True)
    return output_text.split("assistant\n\n\n")[-1]