import click
import webbrowser
import glob
import os
import subprocess
import requests

def upload_to_catbox(filepath):
    """Silently upload a local image to Catbox API to generate a public URL for Midjourney."""
    # Strip terminal escape characters and quotes sometimes added by Drag and Drop
    filepath = filepath.strip(" '\"&")
    
    if not os.path.exists(filepath):
        click.secho(f"  -> Critical: File not found at path: {filepath}", fg="red")
        return None
        
    click.echo(f"  -> Uploading {os.path.basename(filepath)} to cloud server...")
    try:
        with open(filepath, 'rb') as f:
            response = requests.post(
                'https://freeimage.host/api/1/upload',
                data={'key': '6d207e02198a847aa98d0a2a901485a5', 'action': 'upload'},
                files={'source': f}
            )
        response.raise_for_status()
        url = response.json()['image']['url']
        click.secho(f"  -> ✓ Success: {url}", fg="cyan")
        return url
    except Exception as e:
        click.secho(f"  -> x Failed to upload: {e}", fg="red")
        return None

def copy_to_clipboard(text):
    """Silent fallback clipboard logic for Linux explicitly using xclip to avoid missing libraries."""
    try:
        process = subprocess.Popen(['xclip', '-selection', 'c'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        process.communicate(input=text.encode('utf-8'))
        return True
    except Exception:
        return False

@click.command()
def assemble():
    """Generates a perfectly structured Midjourney /imagine command using custom Style Guides."""
    click.echo("\n=== EXACT-STRUCTURE MIDJOURNEY ASSEMBLER ===\n")
    
    # 2. Select Style Guide
    click.echo("\n--- STYLE SELECTION ---")
    md_files = [f for f in glob.glob("*.md") if "AESTHETICS" in f or "STYLE" in f or "ART" in f]
    
    if not md_files:
        click.echo("Error: No aesthetic .md files found in this directory.")
        base_style = click.prompt("Type your style keywords manually (e.g., '1960s gouache concept art')")
    else:
        for i, filepath in enumerate(md_files):
            click.echo(f"[{i+1}] {filepath}")
        
        val = click.prompt("\nSelect an aesthetics guide by number", type=int, default=1)
        selected_file = md_files[val-1]
        
        # Read the file to extract the Pro-Tip formula blockquote 
        # (It specifically hunts for the line starting with > inside the .md)
        with open(selected_file, 'r') as f:
            lines = f.readlines()
            
        base_style = ""
        for line in lines:
            if line.startswith(">"):
                # Strip the quote markings giving us pure prompt text
                base_style = line.replace('>', '').replace('"', '').replace('*', '').strip()
                break
                
        if not base_style:
            base_style = click.prompt("Could not automatically find the `> quote` block in the .md. Enter style tags manually")
        else:
            click.echo(f"\n[Detected Formula]: {base_style}")

    # 3. Request Image Links
    click.echo("\n--- IMAGE ASSOCIATION ---")
    click.echo("Drag and drop your local images directly into the terminal.")
    
    source_path = click.prompt("1. Path to the Original Photograph", type=str)
    source_url = upload_to_catbox(source_path)
    if not source_url:
        click.secho("Critical Error: Core photograph upload failed.", fg="red")
        return
        
    ref_urls = []
    click.echo("\n[STYLE MODIFIER]")
    while True:
        ref_path = click.prompt("2. Path to Art Style Image (Drag image here, or leave blank/hit enter to finish)", default="", show_default=False, type=str)
        if not ref_path.strip():
            if not ref_urls:
                click.secho("  -> You must provide at least one style image.", fg="yellow")
                continue
            break
            
        url = upload_to_catbox(ref_path)
        if url:
            ref_urls.append(url)
            
    ref_url_string = " ".join(ref_urls)

    # 4. Request the Subject Context
    # We ask for the subject to weave it securely into the style guide parameters
    subject = click.prompt("\nWhat is the subject of the photograph? (e.g., 'A towering Saturn V Rocket' or 'A canyon house')")

    # 5. Assemble the Master Command (Injecting the subject into the style block)
    # Replaces my dummy example from the MD guide with your actual physical subject
    if "futuristic canyon house" in base_style:
        base_style = base_style.replace("futuristic canyon house", subject)
    else:
        base_style = f"A painting of {subject}, " + base_style

    final_command = f"/imagine prompt: {source_url} {base_style} --sref {ref_url_string} --v 6.0"

    # 6. Output & Clipboard
    click.echo("\n" + "="*80)
    click.echo("\n[SUCCESS! MASTER COMMAND ASSEMBLED]:\n")
    click.secho(final_command, fg="green", bold=True)
    click.echo("\n" + "="*80)

    # Attempt terminal copy
    if copy_to_clipboard(final_command):
        click.secho("\n=> ✅ Command securely copied to clipboard! Hit CTRL+V in Discord.", fg="yellow", bold=True)
    else:
        click.secho("\n=> ⚠️ Could not auto-copy on this Linux distro. Highlight the green text above and press CTRL+C.", fg="yellow", bold=True)

if __name__ == '__main__':
    assemble()
