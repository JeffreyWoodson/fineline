import os
import sys
import click
import cv2
import numpy as np

# Ensure the local SAM2 repository can be imported
sys.path.append(os.path.join(os.path.dirname(__file__), "segment-anything-2"))

try:
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
except ImportError:
    pass # Handled in status and commands

@click.group()
def cli():
    """FineLine: High-precision AI Centerline Vectorizer."""
    pass

@cli.command()
@click.option('--image', required=True, help='Path to the input image')
@click.option('--output', default='mask.png', help='Path to save the output mask')
def mask(image, output):
    """Shard 01: Isolate subject from background noise."""
    click.echo(f"Initializing SAM 2 for {image}...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    click.echo(f"Using compute device: {device}")
    
    checkpoint = "segment-anything-2/checkpoints/sam2.1_hiera_base_plus.pt"
    # Note: SAM 2.1 requires the config to just be the filename or relative config name 
    # if it's installed as a package. If running from local clone, we might need the exact path or name.
    config = "configs/sam2.1/sam2.1_hiera_b+.yaml"
    
    try:
        sam2_model = build_sam2(config, checkpoint, device=device)
        predictor = SAM2ImagePredictor(sam2_model)
    except Exception as e:
        click.echo(f"Failed to load SAM 2 model: {e}")
        return

    if not os.path.exists(image):
        click.echo(f"Error: Image {image} not found.")
        return

    img_data = cv2.imread(image)
    if img_data is None:
        click.echo(f"Error: Could not read image {image}.")
        return
        
    img_data_rgb = cv2.cvtColor(img_data, cv2.COLOR_BGR2RGB)
    predictor.set_image(img_data_rgb)

    # For now, targeting the center of the image as the semantic subject
    h, w, _ = img_data.shape
    input_point = np.array([[w // 2, h // 2]]) 
    input_label = np.array([1]) # Foreground

    click.echo("Predicting mask for central subject...")
    masks, scores, logits = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=False,
    )

    mask_img = (masks[0] * 255).astype(np.uint8)
    cv2.imwrite(output, mask_img)
    click.echo(f"Success! Exact semantic mask saved to {output}")

@cli.command()
@click.option('--image', required=True, help='Path to the original image')
@click.option('--mask', required=True, help='Path to the input mask image')
@click.option('--output', default='centerline.png', help='Path to save the centerline output')
def thin(image, mask, output):
    """Shard 02: Generate skeletonized centerline from image strokes."""
    click.echo(f"Extracting strokes from {image} using {mask}...")
    try:
        from skimage.morphology import skeletonize
    except ImportError:
        click.echo("Error: scikit-image not found.")
        return

    if not os.path.exists(image) or not os.path.exists(mask):
        click.echo("Error: Image or Mask not found.")
        return

    # Load original image and mask
    orig_img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
    mask_img = cv2.imread(mask, cv2.IMREAD_GRAYSCALE)
    
    # 1. Apply mask to the original image to remove background noise
    _, binary_mask = cv2.threshold(mask_img, 127, 255, cv2.THRESH_BINARY)
    isolated_subject = cv2.bitwise_and(orig_img, orig_img, mask=binary_mask)
    
    # 2. Extract the actual "drawn lines" / features via Adaptive Thresholding
    click.echo("Extracting strokes via adaptive thresholding...")
    # Using inverted threshold because skeletonize expects the lines to be True (white)
    strokes = cv2.adaptiveThreshold(
        isolated_subject, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # Optional: morph open to remove single-pixel speckles from the thresholding
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    strokes = cv2.morphologyEx(strokes, cv2.MORPH_OPEN, kernel)

    # 3. Collapse the extracted strokes to a true centerline
    click.echo("Applying topological skeletonization to strokes...")
    skeleton = skeletonize(strokes)

    skeleton_img = (skeleton * 255).astype(np.uint8)
    cv2.imwrite(output, skeleton_img)
    click.echo(f"Success! Stroke centerlines mathematically derived and saved to {output}")

@cli.command()
@click.option('--centerline', required=True, help='Path to the thin centerline image')
@click.option('--radius', default=3, help='Inference radius to heal line fragments')
@click.option('--output', default='knitted_lines.png', help='Path to save the knitted output')
def knit(centerline, radius, output):
    """Shard 04: Fast raster-based Knitting Heuristic to heal line fragments."""
    click.echo(f"Knitting broken lines in {centerline} with radius {radius}...")
    
    try:
        from skimage.morphology import skeletonize
    except ImportError:
        click.echo("Error: scikit-image not found.")
        return

    if not os.path.exists(centerline):
        click.echo(f"Error: Centerline image {centerline} not found.")
        return

    # Load the 1-pixel centerline
    lines_img = cv2.imread(centerline, cv2.IMREAD_GRAYSCALE)
    _, binary_lines = cv2.threshold(lines_img, 127, 255, cv2.THRESH_BINARY)
    
    # 1. Expand the lines by the knitting radius to bridge gaps
    # This simulates the "Knitting Slider" proximity matrix computationally
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius))
    bridged = cv2.dilate(binary_lines, kernel)
    
    # 2. Collapse the bridged mesh back into a perfect 1-pixel topology
    click.echo("Collapsing stitched mesh back into 1-pixel topology...")
    binary_bridged = bridged > 127
    re_skeletonized = skeletonize(binary_bridged)
    
    knitted_img = (re_skeletonized * 255).astype(np.uint8)
    cv2.imwrite(output, knitted_img)
    click.echo(f"Success! Hand-drawn fragments mathematically healed and saved to {output}")

@cli.command()
@click.option('--image', required=False, help='Path to the input image')
@click.option('--output', default='neural_lines.png', help='Path to save the neural lines')
def neural_draw(image, output):
    """Intelligently extract line drawings using a Neural Network (ControlNet Lineart)."""
    
    if not image:
        image = click.prompt("No --image specified. Please enter the path to the image (e.g., rocket.jpg)", type=click.Path(exists=True))

    click.echo(f"Initializing Neural Line Extractor for {image}...")
    
    try:
        from controlnet_aux import LineartDetector
        from PIL import Image
    except ImportError:
        click.echo("Error: controlnet_aux not found. Please run: ./venv/bin/pip install controlnet_aux timm")
        return

    if not os.path.exists(image):
        click.echo(f"Error: Image {image} not found.")
        return

    # Load image using PIL (required format for controlnet_aux)
    img = Image.open(image).convert("RGB")
    
    click.echo("Loading Neural Network weights (Lineart Realistic)...")
    # This will download the weights automatically on the first run
    processor = LineartDetector.from_pretrained("lllyasviel/Annotators")
    
    click.echo("Extracting intelligent structural lines. Please wait...")
    # Process the image. We can adjust the coarse parameter based on the image type.
    processed_image = processor(img, coarse=False)
    
    processed_image.save(output)
    click.echo(f"Success! Intelligent neural lines extracted and saved to {output}")


@cli.command()
def status():
    """Check environment and model status."""
    click.echo("Checking FineLine Environment...")
    click.echo(f"Python: {sys.version.split(' ')[0]}")
    
    checkpoint = "segment-anything-2/checkpoints/sam2.1_hiera_base_plus.pt"
    if os.path.exists(checkpoint):
        click.echo(f"SAM 2 Checkpoint: FOUND ({checkpoint})")
    else:
        click.echo(f"SAM 2 Checkpoint: MISSING ({checkpoint})")

if __name__ == '__main__':
    cli()
