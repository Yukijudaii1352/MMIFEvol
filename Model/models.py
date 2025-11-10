import sys
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
sys.path.append("./")

from LLM.deepseekapi import deepseek_load, deepseek_inf
from LLM.opencompass import judger_load, judger_inf

from VLLM.gptvl import gptvl_load, gptvl_inf
from VLLM.qwenvl import qwenvl_load, qwenvl_inf
from VLLM.gemmavl import gemmavl_load, gemmavl_inf
from VLLM.llamavl import llamavl_load, llamavl_inf
from VLLM.internvl import internvl_load, internvl_inf
from VLLM.llavanext import llavanext_load, llavanext_inf
from VLLM.llavaov import llavaov_load, llavaov_inf
from VLLM.seedvl import seedvl_load, seedvl_inf

base_path = "/Your/Path"

l_model_zoo = {
    "deepseek": "deepseek-chat",
    "deepseekr1": "deepseek-reasoner",
    "judgersmall": base_path + "OpenCompass/CompassJudger-1-14B-Instruct",
    "judger": base_path + "OpenCompass/CompassJudger-1-32B-Instruct",
}

l_load_func_zoo = {
    "deepseek": deepseek_load,
    "deepseekr1": deepseek_load,
    "judgersmall": judger_load,
    "judger": judger_load,
}

l_inf_func_zoo = {
    "deepseek": deepseek_inf,
    "deepseekr1": deepseek_inf,
    "judgersmall": judger_inf,
    "judger": judger_inf,
}

vl_model_zoo = {
    "gpt": "gpt-4o",
    "gptsmall": "gpt-4o-mini",
    "qwensmall": base_path + "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwenmiddle": base_path + "Qwen/Qwen2.5-VL-32B-Instruct",
    "qwenlarge": base_path + "Qwen/Qwen2.5-VL-72B-Instruct",
    "llama": base_path + "Meta/Llama-3.2-11B-Vision-Instruct",
    "gemma": base_path + "Google/Gemma-3-12b-it",
    "seed": "doubao-1-5-thinking-vision-pro-250428",
    "internvlsmall": base_path + "Intern/InternVL3-8B",
    "internvlmiddle": base_path + "Intern/InternVL3-14B",
    "internvllarge": base_path + "Intern/InternVL3-78B",
    "llavanext": base_path + "Llava/Llava-next",
    "llavaov": base_path + "Llava/Llava-onevision",
}


vl_load_func_zoo = {
    "gpt": gptvl_load,
    "gptsmall": gptvl_load,
    "qwensmall": qwenvl_load,
    "qwenmiddle": qwenvl_load,
    "qwenlarge": qwenvl_load,
    "llama": llamavl_load,
    "gemma": gemmavl_load,
    "seed": seedvl_load,
    "internvlsmall": internvl_load,
    "internvlmiddle": internvl_load,
    "internvllarge": internvl_load,
    "llavanext": llavanext_load,
    "llavaov": llavaov_load,
}

vl_inf_func_zoo = {
    "gpt": gptvl_inf,
    "gptsmall": gptvl_inf,
    "qwensmall": qwenvl_inf,
    "qwenmiddle": qwenvl_inf,
    "qwenlarge": qwenvl_inf,
    "llama": llamavl_inf,
    "gemma": gemmavl_inf,
    "seed": seedvl_inf,
    "internvlsmall": internvl_inf,
    "internvlmiddle": internvl_inf,
    "internvllarge": internvl_inf,
    "llavanext": llavanext_inf,
    "llavaov": llavaov_inf,
}

gen_kwargs = {"max_new_tokens": 2048}


def load_l_model(model_name, device):
    return l_load_func_zoo[model_name](
        model_path=l_model_zoo[model_name], device=device
    )


def l_inf(model_name, model, tokenizer, messages):
    if model_name == "deepseekr1":
        gen_kwargs["max_new_tokens"] = 32768
        response = l_inf_func_zoo[model_name](model, tokenizer, messages, gen_kwargs)
        if response is not None:
            response = response.split("</think>")[-1]
        return response
    else:
        return l_inf_func_zoo[model_name](model, tokenizer, messages, gen_kwargs)


def load_vl_model(model_name, device):
    return vl_load_func_zoo[model_name](
        model_name=vl_model_zoo[model_name], device=device
    )


def vl_inf(model_name, model, processer, prompt, image):
    return vl_inf_func_zoo[model_name](model, processer, prompt, image, gen_kwargs)
