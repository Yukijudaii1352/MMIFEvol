from openai import OpenAI

client = OpenAI(api_key="your key", base_url="https://api.deepseek.com/v1")


def deepseek_load(model_path, device):
    return model_path, None


from tenacity import retry, stop_after_attempt, wait_exponential


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=4, max=10),  # 指数退避
)
def deepseek_inf(
    model,
    tokenizer,
    message,
    gen_kwargs,
):
    try:
        response = client.chat.completions.create(
            model=model, messages=message, temperature=1.3, max_tokens=2048, timeout=60
        )
        response_text = response.choices[0].message.content
        return response_text
    except Exception as e:
        print(f"{message} API调用异常: {str(e)}")
        if hasattr(e, "response"):
            print(f"响应内容: {e.response.text}")
        return None
