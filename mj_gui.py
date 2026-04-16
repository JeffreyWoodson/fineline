import gradio as gr
import requests
import glob
import os
import traceback

def get_styles():
    md_files = [f for f in glob.glob("*.md") if "AESTHETICS" in f or "STYLE" in f or "ART" in f]
    styles = []
    for f in md_files:
        with open(f, 'r') as file:
            lines = file.readlines()
        
        base_style = ""
        for line in lines:
            if line.startswith(">"):
                base_style = line.replace('>', '').replace('"', '').replace('*', '').strip()
                break
        if base_style:
            styles.append(f"{f}:: {base_style}")
            
    if not styles:
        styles.append("MANUAL:: A 1960s concept art painting")
    return styles

def upload_image(filepath):
    if not filepath:
        return None
    try:
        with open(filepath, 'rb') as f:
            response = requests.post(
                'https://freeimage.host/api/1/upload',
                data={'key': '6d207e02198a847aa98d0a2a901485a5', 'action': 'upload'},
                files={'source': f}
            )
        response.raise_for_status()
        url = response.json()['image']['url']
        return url
    except Exception as e:
        return None

def generate_prompt(source_img_path, style_img_paths, style_selection, subject, structural_fidelity):
    try:
        if not source_img_path:
            return "Error: You must drag in a Photograph to Process."
        
        source_url = upload_image(source_img_path)
        if not source_url:
            return "Error: Cloud upload failed for the Core Photograph."
            
        ref_urls = []
        if style_img_paths:
            for p in style_img_paths:
                u = upload_image(p)
                if u: ref_urls.append(u)
        
        if not ref_urls:
             return "Error: You must drag in at least one Style Image. Upload may have failed."
             
        ref_url_string = " ".join(ref_urls)
        
        base_style = style_selection.split(":: ")[-1]
        
        if subject and "futuristic canyon house" in base_style:
            base_style = base_style.replace("futuristic canyon house", subject)
        elif subject:
            base_style = f"A painting of {subject}, " + base_style
            
        final_command = f"/imagine prompt: {source_url} {base_style} --sref {ref_url_string} --iw {structural_fidelity} --v 6.0"
        return final_command
    except Exception as e:
        print("CRASH:", traceback.format_exc())
        return f"CRITICAL CRASH: {str(e)}\n\n{traceback.format_exc()}"

with gr.Blocks() as demo:
    gr.Markdown("# ⚡ FineLine: Midjourney Prompt Forger")
    gr.Markdown("Drag your local files directly onto the web interface. The Cloud-Uploader runs entirely in the background.")
    
    with gr.Row():
        with gr.Column():
            source_img = gr.Image(type="filepath", label="1. Drag Photograph to Process Here")
            subject = gr.Textbox(label="What is the subject?", placeholder="e.g., 'A towering Saturn V rocket'")
            structural_fidelity = gr.Slider(minimum=0.0, maximum=2.0, value=2.0, step=0.1, label="Structural Fidelity (Image Weight: 2.0 = Strict Match)")
            style_dropdown = gr.Dropdown(choices=get_styles(), label="Curated Aesthetic Guide", value=get_styles()[0] if get_styles() else None)
        
        with gr.Column():
            gr.Markdown("### 2. Assemble Style Reference Board")
            style_upload = gr.Image(type="filepath", label="Drop a Style Artwork here (It will snap into the gallery below)")
            style_gallery = gr.Gallery(label="Your Blended Style Mix", columns=3, height="auto")
            style_state = gr.State([])
            
            def add_style(img_path, current_list):
                if img_path:
                    current_list.append(img_path)
                return current_list, current_list, None
                
            style_upload.upload(
                fn=add_style,
                inputs=[style_upload, style_state],
                outputs=[style_gallery, style_state, style_upload]
            )
            
            generate_btn = gr.Button("🔥 Forge Master Prompt", variant="primary", size="lg")
            
    output_prompt = gr.Textbox(
        label="Final Midjourney Prompt", 
        lines=4,
        placeholder="Your assembled string will appear here..."
    )
    
    generate_btn.click(
        fn=generate_prompt,
        inputs=[source_img, style_state, style_dropdown, subject, structural_fidelity],
        outputs=[output_prompt]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7862, quiet=True, theme=gr.themes.Monochrome())
