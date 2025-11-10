import os
import httpx
import base64
from multiprocessing import Pool
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)
from PIL import Image
from volcenginesdkarkruntime import Ark


def image_to_base64(image_path):
    image = Image.open(image_path)
    original_size = os.path.getsize(image_path) / (1024 * 1024)
    if original_size >= 20:
        original_quality = 100
        size = original_size
        original_format = image.format
        while size >= 20:
            original_quality -= 5
            image.save(image_path, format=original_format, quality=original_quality)
            size = os.path.getsize(image_path) / (1024 * 1024)
    with open(image_path, "rb") as img_file:
        image = img_file.read()
    return base64.b64encode(image).decode()


def seedvl_load(model_name, device):
    return model_name, None


@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def seedvl_inf(model, processer, prompt, image, gen_kwargs=None):
    client = Ark(
        api_key="your key",
    )

    image_base64 = image_to_base64(image)

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                },
                {
                    "type": "text",
                    "text": prompt,
                },
            ],
        }
    ]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
    )

    response_text = response.choices[0].message.content
    return response_text
