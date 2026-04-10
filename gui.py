import gradio as gr
import cv2
import numpy as np
import os
from PIL import Image

# Global loaded processor to prevent memory reloading
processor_cache = None

def load_processor():
    global processor_cache
    if processor_cache is None:
        from controlnet_aux import LineartDetector
        processor_cache = LineartDetector.from_pretrained("lllyasviel/Annotators")
    return processor_cache

def extract_lines(input_image, shadow_thresh):
    if input_image is None: 
        return None
    proc = load_processor()
    pil_img = Image.fromarray(input_image)
    lines_pil = proc(pil_img, coarse=False)
    
    # Convert raw neural lineart to binary cv2 format
    lines_cv = np.array(lines_pil)
    if len(lines_cv.shape) == 3:
        lines_gray = cv2.cvtColor(lines_cv, cv2.COLOR_RGB2GRAY)
    else:
        lines_gray = lines_cv
    _, lines_binary = cv2.threshold(lines_gray, 127, 255, cv2.THRESH_BINARY)
    
    # ==============================================================
    # THE SHADOW CONSOLIDATION PROTOCOL
    # ==============================================================
    if shadow_thresh > 0:
        print(f"[Core] Applying Shadow Consolidation Engine (Threshold: {shadow_thresh})...")
        
        # 1. Resize the raw photograph to perfectly match the Neural Output's downsampled resolution
        orig_resized = cv2.resize(input_image, (lines_binary.shape[1], lines_binary.shape[0]))
        
        # 2. Identify raw shadows in the downsampled source photograph
        orig_gray = cv2.cvtColor(orig_resized, cv2.COLOR_RGB2GRAY)
        _, shadow_mask = cv2.threshold(orig_gray, shadow_thresh, 255, cv2.THRESH_BINARY_INV)
        
        # 2. Morphological filter to ignore tiny dark specs and only target macro-shadows (like intakes)
        kernel = np.ones((7, 7), np.uint8)
        shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_OPEN, kernel)
        
        # 3. Vaporize the AI's messy cross-hatching inside the shadows
        # (Where shadow_mask is white, we overwrite the neural lines to pure black)
        lines_binary[shadow_mask == 255] = 0
        
        # 4. Extract programmatic structural contours (clean single paths) around the boundaries
        contours, _ = cv2.findContours(shadow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 5. Draft the crisp perimeter of the shadow directly onto the master canvas
        cv2.drawContours(lines_binary, contours, -1, (255), 2)
        print(f"[Core] Successfully consolidated and outlined {len(contours)} dense shadow regions.")
        
    # Return to UI as RGB NumPy array
    return cv2.cvtColor(lines_binary, cv2.COLOR_GRAY2RGB)

def apply_targeted_cleanup(editor_dict, raw_input_image):
    if editor_dict is None or raw_input_image is None: 
        return None
        
    bg_lines = editor_dict['background']
    if bg_lines is None: 
        return None
    
    # 1. Get the fine lines (the highly detailed, sometimes scribbly baseline)
    if len(bg_lines.shape) == 3:
        fine_gray = cv2.cvtColor(bg_lines, cv2.COLOR_RGB2GRAY)
    else:
        fine_gray = bg_lines
    _, fine_binary = cv2.threshold(fine_gray, 127, 255, cv2.THRESH_BINARY)
    
    # 2. Extract exactly where the user painted their "Targeted Eraser"
    mask_bin = np.zeros_like(fine_binary)
    if 'layers' in editor_dict and editor_dict['layers']:
        for layer in editor_dict['layers']:
            if layer.shape[-1] == 4:
                alpha = layer[:, :, 3]
                mask_bin = cv2.bitwise_or(mask_bin, alpha)
    
    _, mask_bin = cv2.threshold(mask_bin, 10, 255, cv2.THRESH_BINARY)
    
    # 3. SENDBACK PROTOCOL: Process the ORIGINAL image again, but with COARSE=True
    # This invokes a structurally simplified neural draftsman that ignores internal shading/scribbles
    print("[Core] Running Secondary Coarse Neural Draftsman...")
    proc = load_processor()
    pil_img = Image.fromarray(raw_input_image)
    coarse_lines_pil = proc(pil_img, coarse=True)
    
    coarse_lines = np.array(coarse_lines_pil)
    if len(coarse_lines.shape) == 3:
        coarse_gray = cv2.cvtColor(coarse_lines, cv2.COLOR_RGB2GRAY)
    else:
        coarse_gray = coarse_lines
    _, coarse_binary = cv2.threshold(coarse_gray, 127, 255, cv2.THRESH_BINARY)
    
    # 4. Neural Composite
    # We take the highly detailed lines everywhere EXCEPT where the user painted.
    # Where the user painted (mask_bin > 0), we seamlessly drop in the Coarse/Simplified lines!
    clean_canvas = np.where(mask_bin > 0, coarse_binary, fine_binary)

    print("[Core] Localized Neural Wipe Complete!")
    return cv2.cvtColor(clean_canvas.astype(np.uint8), cv2.COLOR_GRAY2RGB)

# =========================================================================
# User Interface (Gradio Web App)
# =========================================================================
with gr.Blocks(theme=gr.themes.Monochrome()) as app:
    gr.Markdown("# FineLine: Cognitive Semantic Drafting Studio")
    gr.Markdown("### Advanced Plotter Preparation Pipeline\nAutomatically extract Neural Outlines, then use the **Targeted Semantic Eraser** to brush over noisy artifact areas (like intakes/cockpits) to logically prune the scribbles without harming the rest of the canvas.")
    
    with gr.Row():
        # Left Panel - Input Phase
        with gr.Column(scale=1):
            input_image = gr.Image(label="1. Upload Source Image")
            
            gr.Markdown("### Automatic Pre-Processing")
            shadow_thresh = gr.Slider(minimum=0, maximum=100, value=35, step=1, label="Shadow Consolidation Level (0 = Off)", info="Identifies pure dark areas and replaces messy neural crosshatching with a clean vector outline.")
            
            extract_btn = gr.Button("Extract Neural Lines", variant="primary")
            gr.Markdown("*Note: First run will load heavy AI Neural Models. Please wait ~10 seconds.*")
        
        # Right Panel - Drafting Phase
        with gr.Column(scale=2):
            editor = gr.ImageEditor(
                label="2. Master Drafting Canvas",
                type="numpy",
                brush=gr.Brush(colors=["#ff0000"], color_mode="fixed")
            )
            gr.Markdown("**Drafting Instructions:** Use the Red Brush to highlight messy/scribbled nodes. The system will send those specific areas back to the Neural Engine on a 'Coarse/Simplified' setting, seamlessly fusing a clean shape back into your detailed drawing.")
            
            with gr.Row():
                clean_btn = gr.Button("Send Paint to Coarse Neural Engine", variant="secondary")
            
            final_output = gr.Image(label="3. Plen Air Plotter Output")

    # Wire up the execution pipelines
    extract_btn.click(fn=extract_lines, inputs=[input_image, shadow_thresh], outputs=[editor])
    clean_btn.click(fn=apply_targeted_cleanup, inputs=[editor, input_image], outputs=[final_output])

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860)
