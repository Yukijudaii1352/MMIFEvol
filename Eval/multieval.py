import os
import argparse
import random
import json
from tqdm import tqdm
import re


parser = argparse.ArgumentParser(description="MMIFEvol-Evaluation-Multi_Task")
parser.add_argument("--imageset", type=str, default="coco", help="dataset")
parser.add_argument(
    "--testmodel",
    type=str,
    default="qwensmall",
    help="model for evaluation",
)
parser.add_argument(
    "--judgermodel",
    type=str,
    default="deepseek",
    help="model for judgement",
)
parser.add_argument("--gpu", type=str, default="0", help="device for models")
args = parser.parse_args()

if len(args.gpu) > 1:
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    args.device = "auto"
else:
    args.device = f"cuda:{args.gpu}"

import sys

sys.path.append("../")
from Model.models import load_vl_model, vl_inf, load_l_model, l_inf
from Utils.dataprocess import load_data
from Utils.prompt import make_multi_eval_prompt, make_judge_prompt


if __name__ == "__main__":
    data = load_data(f"../Output/Data/{args.imageset}_gt.jsonl")
    random.shuffle(data)

    savepath = f"../Output/Result/{args.testmodel}_{args.imageset}_multi.jsonl"

    testmodel, testprocessor = load_vl_model(args.testmodel, args.device)
    judgermodel, judgertokenizer = load_l_model(args.judgermodel, args.device)

    for item in tqdm(data, desc="Evaluation"):
        image = item["image"]
        for difficulty in ["Hard"]:
            try:
                question, answer = make_multi_eval_prompt(item, difficulty)
                response = vl_inf(
                    args.testmodel, testmodel, testprocessor, question, image
                )
                result_item = {
                    "Image": image,
                    "Difficulty": difficulty,
                    "Question": question,
                    "Answer": answer,
                    "Response": response,
                }
                for type in ["A", "F", "P"]:
                    prompt = make_judge_prompt(question, response, answer, type)
                    score = l_inf(
                        args.judgermodel, judgermodel, judgertokenizer, prompt
                    )
                    pattern = r"Reason\s*:\s*\[([^\]]+)\]"
                    match = re.search(pattern, score)

                    if match:
                        result_item[type] = match.group(1)
                with open(savepath, "a", encoding="utf-8") as f:
                    f.write(json.dumps(result_item, ensure_ascii=False) + "\n")
            except Exception as e:
                print(f"Error processing image {image} {difficulty}: {e}")
                continue
