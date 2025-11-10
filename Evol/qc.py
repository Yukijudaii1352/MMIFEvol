import os
import argparse
import random
import json
from tqdm import tqdm

parser = argparse.ArgumentParser(description="Generate Ground Truth")
parser.add_argument("--imageset", type=str, default="coco", help="Dataset name")
parser.add_argument("--gpu", type=str, default="0", help="GPU device id(s) for models")
args = parser.parse_args()

if len(args.gpu) > 1:
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    args.device = "auto"
else:
    args.device = f"cuda:{args.gpu}"

import sys

sys.path.append("../")
from Model.models import load_vl_model
from Model.VIFD import VIFD_infer
from Utils.dataprocess import load_data


def main():
    """
    Main function for Quality Control (QC) script.
    """
    data = load_data(f"../Output/Data/{args.imageset}_gt.jsonl")
    random.shuffle(data)

    qc_model, qc_processor = load_vl_model("Qwen/Qwen2.5-VL-3B-Instruct", args.device)

    data_selected = []
    for item in tqdm(data, desc="Quality Control"):
        image_path = item["image"]
        vifd = 0
        for row in range(5):
            for col in range(5):
                prompt = item[f"TL{row}CL{col}"]
                try:
                    vifd += VIFD_infer(
                        qc_model,
                        qc_processor,
                        image_path,
                        prompt,
                        item[f"TL{row}CL{col}_GT"],
                    )
                except Exception as error:
                    print(f"Error processing image {image_path}: {error}")
                    continue
        if vifd > 0.4:
            with open(
                f"Output/{args.imageset}_gt.jsonl", "w", encoding="utf-8"
            ) as output_file:
                output_file.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
