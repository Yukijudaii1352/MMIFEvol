"""
Stage 2: Task Evolution
This script performs task evolution on filtered dataset by generating questions
at different complexity levels using vision-language models.
"""

import sys
import json
import argparse
import threading
from typing import Dict, Any
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm


sys.path.append("../")

from Model.models import load_vl_model, vl_inf
from Utils.dataprocess import load_data
from Utils.prompt import make_task_evol_prompt


def parse_arguments() -> argparse.Namespace:
    """
    Parse command line arguments for task evolution configuration.
    
    Returns:
        argparse.Namespace: Parsed command line arguments
    """
    parser = argparse.ArgumentParser(description="Stage 2: Task Evolution")
    parser.add_argument(
        "--imageset", 
        type=str, 
        default="coco", 
        help="Dataset name to process"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt",
        help="Model name for instruction generation",
    )
    parser.add_argument(
        "--nproc", 
        type=int, 
        default=10, 
        help="Number of parallel processes for multiprocessing"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run the model on (cuda/cpu)"
    )
    return parser.parse_args()


def process_item_with_evolution(
    item: Dict[str, Any], 
    args: argparse.Namespace, 
    model: Any, 
    processor: Any,
    write_lock: threading.Lock,
    progress_bar: tqdm
) -> None:
    """
    Process a single data item by generating evolved tasks at different complexity levels.
    
    Args:
        item (Dict[str, Any]): Data item containing image and metadata
        args (argparse.Namespace): Command line arguments
        model (Any): Vision-language model for inference
        processor (Any): Model processor for input preprocessing
        write_lock (threading.Lock): Thread lock for safe file writing
        progress_bar (tqdm): Progress bar for tracking completion
    """
    image_path = item["image"]
    
    # Generate questions for 5 different task levels (TL0-TL4)
    for task_level in range(5):
        try:
            # Create prompt for current task evolution level
            prompt = make_task_evol_prompt(task_level)
            
            # Generate question using vision-language model
            evolved_question = vl_inf(args.model, model, processor, prompt, image_path)
            
            # Store evolved question in the item
            item[f"TL{task_level}"] = evolved_question
            
        except Exception as error:
            # Print error with thread safety
            with write_lock:
                print(f"Error processing image {image_path} TL{task_level}: {error}")
            continue
    
    # Write processed item to output file with thread safety
    output_file_path = f"../Output/{args.imageset}_task.jsonl"
    with write_lock:
        with open(output_file_path, "a", encoding="utf-8") as output_file:
            output_file.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    # Update progress bar safely
    progress_bar.update(1)


def main() -> None:
    """
    Main function to orchestrate the task evolution process.
    """
    # Parse command line arguments
    args = parse_arguments()
    
    # Load filtered dataset
    input_data_path = f"../Output/Data/{args.imageset}_filter.jsonl"
    dataset = load_data(input_data_path)
    
    # Load vision-language model and processor
    vl_model, vl_processor = load_vl_model(args.model, args.device)
    
    # Create thread lock for safe file writing operations
    file_write_lock = threading.Lock()
    
    # Initialize progress bar for tracking processing
    progress_bar = tqdm(total=len(dataset), desc="Task Evolution Progress")
    
    # Create wrapper function for ThreadPoolExecutor
    def process_wrapper(data_item: Dict[str, Any]) -> None:
        """
        Wrapper function for processing items in thread pool.
        
        Args:
            data_item (Dict[str, Any]): Individual data item to process
        """
        process_item_with_evolution(
            data_item, args, vl_model, vl_processor, file_write_lock, progress_bar
        )
    
    # Process all items using thread pool for parallel execution
    with ThreadPoolExecutor(max_workers=args.nproc) as thread_executor:
        thread_executor.map(process_wrapper, dataset)
    
    # Close progress bar
    progress_bar.close()
    
    print(f"Task evolution completed. Results saved to ../Output/{args.imageset}_task.jsonl")


if __name__ == "__main__":
    main()