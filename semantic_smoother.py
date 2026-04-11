import click
import requests
import base64
import os
from io import BytesIO
from PIL import Image

def encode_image_to_b64(filepath):
    """Convert an image to a base64 string for the API payload."""
    with open(filepath, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def save_b64_to_image(b64_str, output_path):
    """Convert the API's base64 response back into a viewable image."""
    image_data = base64.b64decode(b64_str)
    image = Image.open(BytesIO(image_data))
    image.save(output_path)
    return image

@click.group()
def cli():
    """FineLine Module: Semantic Photography Smoother (Stable Diffusion Bridge)"""
    pass

@cli.command()
@click.option('--image', required=True, help='Path to original photograph')
@click.option('--mask', required=True, help='Path to black/white mask highlighting chaotic areas')
@click.option('--prompt', default='smooth flat shadows, solid colors, clean geometry', help='Semantic instruction for the area')
@click.option('--output', default='cleaned_source.jpg', help='Path to save output')
@click.option('--api_url', default='http://127.0.0.1:7860', help='Local Automatic1111 Stable Miffusion API URL')
def inpaint(image, mask, prompt, output, api_url):
    """Inpaint a specific region of a photo via local Stable Diffusion."""
    click.echo(f"Initializing Semantic Smoother for '{image}'...")
    
    if not os.path.exists(image) or not os.path.exists(mask):
        click.echo("Error: Both original image and mask image must exist.")
        return

    # 1. Prepare images for API transmission
    click.echo("Encoding photography payload...")
    init_img_b64 = encode_image_to_b64(image)
    mask_img_b64 = encode_image_to_b64(mask)

    # 2. Build the exact Img2Img API payload
    payload = {
        "init_images": [init_img_b64],
        "mask": mask_img_b64,
        "prompt": prompt,
        "negative_prompt": "noise, scribbles, crosshatching, texture, chaotic details, birds, dirt",
        "inpainting_fill": 1, # Original fill (keeps colors relatively intact)
        "inpaint_full_res": True, # Focus massive compute solely on the masked area
        "inpaint_full_res_padding": 32,
        "denoising_strength": 0.75, # High strength to guarantee texture destruction
        "steps": 20,
        "cfg_scale": 7.0,
        "width": 512,  # Typical base resolution, can be parameterized
        "height": 512,
        "sampler_name": "Euler a"
    }

    # 3. Fire the Payload to the Local Diffusion Engine
    click.echo(f"Dispatching payload to Local Diffusion API at {api_url}...")
    try:
        response = requests.post(f"{api_url}/sdapi/v1/img2img", json=payload)
        response.raise_for_status()
    except requests.exceptions.ConnectionError:
        click.echo(f"\nCRITICAL CONNECTION ERROR: Could not connect to Stable Diffusion at {api_url}.")
        click.echo("Make sure Automatic1111 WebUI is running and you launched it with the '--api' flag enabled!")
        return
    except requests.exceptions.HTTPError as e:
        click.echo(f"\nAPI REJECTION: The Stable Diffusion server rejected the request: {e.response.text}")
        return

    # 4. Extract and Save the Result
    click.echo("Processing API response...")
    data = response.json()
    returned_image_b64 = data["images"][0] # Grab the first generated image
    
    save_b64_to_image(returned_image_b64, output)
    
    click.echo("\n=== SEMANTIC SMOOTHING COMPLETE ===")
    click.echo(f"Source texture hallucinated and replaced.")
    click.echo(f"Cleaned photograph prepped for Neural Vectorization: {output}")

if __name__ == '__main__':
    cli()
