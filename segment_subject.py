import os
import torch
import numpy as np
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import cv2

# Parameters
IMAGE_PATH = "test_airplane.jpg"
OUTPUT_MASK_PATH = "airplane_mask.png"

# Adjust paths to point into the cloned repo
CHECKPOINT = "segment-anything-2/checkpoints/sam2.1_hiera_base_plus.pt"
CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"

def run_segmentation():
    # 1. Initialize Model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # SAM 2.1 requires the config name from the configs directory
    sam2_model = build_sam2(CONFIG, CHECKPOINT, device=device)
    predictor = SAM2ImagePredictor(sam2_model)

    # 2. Load Image
    if not os.path.exists(IMAGE_PATH):
        print(f"Error: {IMAGE_PATH} not found. Please save the airplane image to this folder.")
        return

    image = cv2.imread(IMAGE_PATH)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    predictor.set_image(image)

    # 3. Semantic Reasoning (Prompting)
    # Target the fuselage (approx center)
    h, w, _ = image.shape
    input_point = np.array([[w // 2, h // 2]]) 
    input_label = np.array([1]) # 1 means 'Foreground'

    print("Predicting mask...")
    masks, scores, logits = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=False,
    )

    # 4. Save the Mask
    mask = (masks[0] * 255).astype(np.uint8)
    cv2.imwrite(OUTPUT_MASK_PATH, mask)
    print(f"Success! Mask saved to {OUTPUT_MASK_PATH}")

if __name__ == "__main__":
    run_segmentation()
