import os
import torch
from PIL import Image
from transformers import MllamaForConditionalGeneration, AutoProcessor
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def llamavl_load(model_name="meta-llama/Llama-3.2-11B-Vision-Instruct",device="auto"):
    model = MllamaForConditionalGeneration.from_pretrained(
    model_name,
    device_map=device,
    )
    processor = AutoProcessor.from_pretrained(model_name)
    return model,processor

def llamavl_inf(model,processor,prompt,image,gen_kwargs):
    image = Image.open(image)
    messages = [
    {"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": prompt}
    ]}
    ]
    input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(
        image,
        input_text,
        add_special_tokens=False,
        return_tensors="pt"
    ).to(model.device)

    output = model.generate(**inputs, **gen_kwargs)
    output_text = processor.decode(output[0])
    return output_text.split("<|end_header_id|>\n")[-1].strip().replace("<|eot_id|>","")