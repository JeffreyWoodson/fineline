# Semantic Smoother: Stable Diffusion (A1111) API Bridge

This document preserves the architecture for bridging the FineLine edge-extraction engine with a local generative **Stable Diffusion** instance. 

## The Problem
Photographs often contain chaotic textures (e.g., deep shadows on a jet intake or rough concrete) that cause the `neural-draw` baseline to generate "fake crosshatching." If this crosshatching is sent to a Cricut plotter, the physical pencil will "peck" at the watercolor paper and destroy it.

## The Solution: Local API Inpainting
Instead of trying to algorithmically filter the generated lines (which degrades quality), we use Stable Diffusion to **inpaint/smooth the original photograph** *before* extracting the structural lines. 

The standalone app `semantic_smoother.py` handles this.

### Requirements
You must have a local instance of [Automatic1111 Stable Diffusion WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui) running in the background with API mode enabled.
*Launch argument:* `COMMANDLINE_ARGS="--api"`

### Usage
Execute the standalone smoother from your terminal:

```bash
./venv/bin/python semantic_smoother.py inpaint \
  --image src_photo.jpg \
  --mask mask_drawn_over_chaos.jpg \
  --prompt "smooth flat shadows" \
  --output clean_photo.jpg
```

Once the photo is smoothed out, pipe it directly into our core Plen Air extraction engine:
```bash
./venv/bin/python fineline.py neural-draw
# Select clean_photo.jpg from the File Chooser!
```

### The API Payload (The Secret Sauce)
The success of this tool relies heavily on the specific JSON payload configured in `semantic_smoother.py`. It is mathematically tuned to **destroy texture** while preserving structural boundaries.

```json
{
  "prompt": "smooth flat shadows, solid colors, clean geometry",
  "negative_prompt": "noise, scribbles, crosshatching, texture, chaotic details, birds, dirt",
  "inpainting_fill": 1, 
  "inpaint_full_res": true, 
  "inpaint_full_res_padding": 32,
  "denoising_strength": 0.75, 
  "steps": 20,
  "cfg_scale": 7.0,
  "sampler_name": "Euler a"
}
```
*   **`inpaint_full_res: true`**: Tells the AI to focus all its compute *solely* inside your masked area, guaranteeing the rest of the photograph remains perfectly untouched.
*   **`denoising_strength: 0.75`**: High compute strength ensures the AI completely obliterates the chaotic original texture (like bird flocks or crosshatching) rather than just blending it.
