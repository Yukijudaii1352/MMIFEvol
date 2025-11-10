import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch


def qwenvl_load(model_name="Qwen/Qwen2.5-VL-7B-Instruct",device="auto"):
    model_dir = model_name
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map=device,
    )

    processor = AutoProcessor.from_pretrained(model_dir)

    return model, processor


def qwenvl_inf(model, processor, prompt, image, gen_kwargs):
    
    if "http" not in image:
        image= "file://"+image
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image":image,
                },
                {"type": "text", "text": prompt},
            ],
        }
    ]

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
    )
    inputs = inputs.to(model.device)

    generated_ids = model.generate(**inputs, **gen_kwargs)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    return output_text[0]
