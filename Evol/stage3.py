"""
Stage 3: Constraint Evolution
Multimodal instruction hierarchical classification and constraint evolution processing.
This script processes instruction data through constraint evolution using language models.
"""

import argparse
import json
from tqdm import tqdm
import concurrent.futures
import sys
from typing import Dict, Any

# Add parent directory to Python path for module imports
sys.path.append("../")
from Model.models import load_l_model, l_inf
from Utils.dataprocess import load_data
from Utils.prompt import make_constraint_evol_prompt


def parse_arguments() -> argparse.Namespace:
    """
    Parse command line arguments for multimodal instruction hierarchical classification.
    
    Returns:
        argparse.Namespace: Parsed command line arguments
    """
    parser = argparse.ArgumentParser(description="Multimodal instruction hierarchical classification")
    parser.add_argument("--imageset", type=str, default="coco", help="Dataset name")
    parser.add_argument(
        "--model",
        type=str,
        default="gpt",
        help="Model name for constraint evolution",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device for model inference")
    parser.add_argument("--nproc", type=int, default=10, help="Number of parallel processes")
    return parser.parse_args()


def process_item(item: Dict[str, Any], args: argparse.Namespace, model: Any, tokenizer: Any) -> Dict[str, Any]:
    """
    Process a single data item through constraint evolution.
    
    Args:
        item (Dict[str, Any]): Input data item containing image and task information
        args (argparse.Namespace): Command line arguments
        model (Any): Language model for inference
        tokenizer (Any): Tokenizer for the language model
    
    Returns:
        Dict[str, Any]: Processed item with evolved constraints
    """
    image_path = item["image"]
    
    # Iterate through task levels (TL) and constraint levels (CL)
    for task_level in range(5):
        for constraint_level in range(5):
            try:
                # Generate constraint evolution prompt
                prompt = make_constraint_evol_prompt(constraint_level, item["TL" + str(task_level)])
                
                # Generate instruction using language model
                instruction = l_inf(args.model, model, tokenizer, prompt)
                
                # Store the evolved instruction with TL{task_level}CL{constraint_level} key
                item[f"TL{task_level}CL{constraint_level}"] = instruction
                
            except Exception as error:
                print(f"Error processing image {image_path} TL{task_level}CL{constraint_level}: {error}")
    
    return item


def main() -> None:
    """
    Main function to orchestrate the constraint evolution process.
    """
    # Parse command line arguments
    args = parse_arguments()
    
    # Load input data from specified dataset
    data = load_data(f"../Output/Data/{args.imageset}_task.jsonl")
    
    # Load language model and tokenizer
    model, tokenizer = load_l_model(args.model, args.device)
    
    # Process data items in parallel using ThreadPoolExecutor
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.nproc) as executor:
        # Submit all processing tasks
        futures = [executor.submit(process_item, item, args, model, tokenizer) for item in data]
        
        # Process completed tasks and save results
        for future in tqdm(concurrent.futures.as_completed(futures),
                          total=len(data),
                          desc="Constraint Evolution"):
            processed_item = future.result()
            
            # Append processed item to output file
            with open(f"../Output/{args.imageset}_instruction.jsonl", "a", encoding="utf-8") as output_file:
                output_file.write(json.dumps(processed_item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()