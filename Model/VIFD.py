import os
import torch
from qwen_vl_utils import process_vision_info

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


def qwen_vl_inputs(model, processor, image, instruct, response, conditioned=True):
    MAX_LENGTH = getattr(model.config, "max_position_embeddings", 4096)
    if conditioned:
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": "file://" + os.path.abspath(image),
                    },
                    {"type": "text", "text": instruct},
                ],
            }
        ]
    else:
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image,
                    },
                ],
            }
        ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    image_inputs, _ = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        padding=False,
        return_tensors="pt",
    )

    instruction_input_ids = inputs["input_ids"][0]  # shape: [L_prompt]
    instruction_attention_mask = inputs["attention_mask"][0]  # shape: [L_prompt]

    response_encoded = processor.tokenizer(f"{response}", add_special_tokens=False)
    response_input_ids = torch.tensor(response_encoded["input_ids"], dtype=torch.long)
    response_attention_mask = torch.tensor(
        response_encoded["attention_mask"], dtype=torch.long
    )

    pad_token_id = processor.tokenizer.pad_token_id

    input_ids = torch.cat(
        [
            instruction_input_ids,
            response_input_ids,
            torch.tensor([pad_token_id], dtype=torch.long),
        ]
    )
    attention_mask = torch.cat(
        [
            instruction_attention_mask,
            response_attention_mask,
            torch.tensor([1], dtype=torch.long),
        ]
    )
    labels = torch.cat(
        [
            torch.full((instruction_input_ids.size(0),), -100, dtype=torch.long),
            response_input_ids,
            torch.tensor([-100], dtype=torch.long),
        ]
    )

    if input_ids.size(0) > MAX_LENGTH:
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
        labels[-1] = -100

    input_ids = input_ids.unsqueeze(0)
    attention_mask = attention_mask.unsqueeze(0)
    labels = labels.unsqueeze(0)

    pixel_values = inputs["pixel_values"]
    image_grid_thw = inputs["image_grid_thw"]

    inputs_processed = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
    }

    inputs_processed = {k: v.to(model.device) for k, v in inputs_processed.items()}
    return inputs_processed


def VIFD_infer(model, processor, image, instruct, response):

    c_inputs = qwen_vl_inputs(
        model,
        processor,
        image,
        instruct,
        response,
        conditioned=True,
    )

    d_inputs = qwen_vl_inputs(
        model,
        processor,
        image,
        instruct,
        response,
        conditioned=False,
    )

    with torch.no_grad():
        conditioned_answer_score = model(**c_inputs).loss.item()
        direct_answer_score = model(**d_inputs).loss.item()
        vifd = conditioned_answer_score / direct_answer_score

    return vifd.float()
