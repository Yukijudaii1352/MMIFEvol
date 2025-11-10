import cv2
import numpy as np

def tenegrad_sharpness(image_path: str) -> float:
    """
    Calculate image sharpness score using Tenegrad method
    
    Args:
        image_path (str): Path to the image file
    
    Returns:
        float: Sharpness score, higher values indicate sharper images
    """
    try:
        # Read the image from file
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Unable to read image: {image_path}")
        
        # Convert to grayscale image
        if len(image.shape) == 3:
            gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray_image = image.copy()
        
        # Calculate gradients in x and y directions using Sobel operator
        grad_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
        
        # Calculate gradient magnitude
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Calculate Tenegrad score: mean of squared gradient magnitudes
        tenegrad_score = np.mean(gradient_magnitude**2)
        
        return tenegrad_score
        
    except Exception as e:
        print(f"Error calculating sharpness: {e}")
        return None


# Usage example
if __name__ == "__main__":
    image_path = "../Data/coco/val2017/000000399462.jpg"  # Replace with your image path
    
    sharpness_score = tenegrad_sharpness(image_path)
    if sharpness_score is not None:
        print(f"Image sharpness score (Tenegrad): {sharpness_score:.2f}")