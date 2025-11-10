import os
import argparse
import random
import json
from tqdm import tqdm

parser = argparse.ArgumentParser(description="Generate Ground Truth")
parser.add_argument("--imageset", type=str, default="coco", help="Dataset name")
parser.add_argument("--gpu", type=str, default="0,1", help="GPU device id(s) for models")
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
from Utils.prompt import make_summarize_prompt

def main():
    """
    Main function to generate ground truth data.
    Loads data, runs inference using multiple models, summarizes results, and saves output.
    """
    data = load_data(f"../Output/Data/{args.imageset}_instruction.jsonl")
    random.shuffle(data)

    gpt_model, gpt_processor = load_vl_model("gpt", args.device)
    seed_model, seed_processor = load_vl_model("seed", args.device)
    qwen_model, qwen_processor = load_vl_model("qwenlarge", args.device)
    summary_model, summary_processor = load_l_model("deepseek", args.device)

    for item in tqdm(data[:1000], total=[1000], desc="Generate Ground Truth"):
        image_path = item["image"]
        for row in range(5):
            for col in range(5):
                prompt = item[f"TL{row}CL{col}"]
                try:
                    # Run inference for each model
                    gpt_response = vl_inf("gpt", gpt_model, gpt_processor, prompt, image_path)
                    seed_response = vl_inf("seed", seed_model, seed_processor, prompt, image_path)
                    qwen_response = vl_inf(args.model, qwen_model, qwen_processor, prompt, image_path)
                    # Generate summarization prompt
                    summarize_prompt = make_summarize_prompt(prompt, gpt_response, seed_response, qwen_response)
                    message = [{"role": "user", "content": summarize_prompt}]
                    # Run summarization model
                    summary_response = l_inf("deepseek", summary_model, summary_processor, message)
                    # Save ground truth response
                    item[f"TL{row}CL{col}_GT"] = summary_response
                except Exception as error:
                    print(f"Error processing image {image_path}: {error}")
                    continue

        # Write updated item with ground truth to output file
        with open(f"Output/{args.imageset}_gt.jsonl", "a", encoding="utf-8") as output_file:
            output_file.write(json.dumps(item, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()