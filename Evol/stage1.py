"""
Stage 1: Image Selection Module

This script performs image selection based on image complexity and sharpness metrics.
It loads a pre-trained image complexity model, calculates complexity and sharpness
scores for images in a dataset, and filters the top percentage based on these metrics.
"""

import torch
import argparse
import json
from tqdm import tqdm

import sys
sys.path.append("../")
from Model.ICNet import ICNet, ica
from Model.Tenegrad import tenegrad_sharpness
from Utils.dataprocess import find_all_images


def main():
    """Main function to execute the image selection pipeline."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Stage1: Image Selection")
    parser.add_argument("--imageset", type=str, default="coco", help="dataset")
    parser.add_argument(
        "--icmodel",
        type=str,
        default="../Model/IC9600/ck.pth",
        help="image complexity model",
    )
    parser.add_argument("--gpu", type=str, default="0", help="device for ic model")
    parser.add_argument("--partition", type=float, default=0.3, help="select partition")
    args = parser.parse_args()

    # Find all images in the specified dataset
    image_list = find_all_images(args.imageset)
    print(f"Image Set: {args.imageset} with {len(image_list)} figs")

    # Load and initialize the image complexity model
    ic_model = ICNet()
    ic_model.load_state_dict(torch.load(args.icmodel, map_location=torch.device("cpu"), weights_only=True))
    ic_model.to(torch.device(args.gpu))
    ic_model.device = torch.device(args.gpu)
    ic_model.eval()

    # Calculate complexity and sharpness scores for each image
    image_scores = []
    for image_path in tqdm(image_list, desc="Calculating Image Complexity"):
        try:
            # Calculate image complexity score
            image_complexity = ica(ic_model, image_path)
            # Calculate image sharpness score using Tenengrad method
            image_sharpness = tenegrad_sharpness(image_path)
            # Store results as tuple: (image_path, complexity_score, sharpness_score)
            image_scores.append((image_path, image_complexity, image_sharpness))
        except Exception as e:
            print(f"Error processing image '{image_path}': {e}")
            continue

    # Sort images by complexity and sharpness scores in descending order
    image_scores = sorted(image_scores, key=lambda x: (x[1], x[2]), reverse=True)
    # Select top percentage of images based on partition parameter
    selected_images = image_scores[: int(len(image_scores) * args.partition)]

    # Save filtered results to JSONL file
    with open(f"../Output/Data/{args.imageset}_filter.jsonl", "a", encoding="utf-8") as f:
        for image_path, complexity_score in selected_images:
            # Write image path and complexity score to file
            f.write(json.dumps({"image": image_path, "ic": complexity_score}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()