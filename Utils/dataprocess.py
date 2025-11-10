import json
import os
from pathlib import Path
from typing import List


def find_all_images(img_path_base: str, imageset: str) -> List[str]:
    """
    Recursively find all image files in the specified directory.
    
    Args:
        img_path_base (str): Base path for image directory
        imageset (str): Subdirectory name within the base path
        
    Returns:
        List[str]: List of absolute paths to all found image files
    """
    # Construct the full directory path
    img_directory = os.path.join(img_path_base, imageset)
    
    # Define supported image file extensions
    image_extensions = ['.jpg', '.jpeg', '.png']
    
    # Convert to Path object and get absolute path
    dir_path = Path(img_directory).absolute()
    
    # Use rglob to recursively find all matching files
    image_files = [
        str(file) for file in dir_path.rglob('*')
        if file.is_file() and file.suffix.lower() in image_extensions
    ]
    
    return image_files


def load_data(filepath: str) -> List[dict]:
    """
    Load JSON data from a file where each line contains a JSON object.
    
    Args:
        filepath (str): Path to the JSON file to be loaded
        
    Returns:
        List[dict]: List of parsed JSON objects from the file
    """
    json_data = []
    
    # Open file with UTF-8 encoding for proper character handling
    with open(filepath, 'r', encoding='utf-8') as file:
        for line in file:
            try:
                # Parse each line as a separate JSON object
                json_data.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                # Log error for malformed JSON lines
                print(f"Error decoding JSON from line: {line.strip()}")
                
    return json_data