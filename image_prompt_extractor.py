import os
import json
import torch
import numpy as np
from PIL import Image, ImageOps
import folder_paths
import re

class LoadImageAndExtractPrompt:
    @classmethod
    def INPUT_TYPES(s):
        # Fetch available images from the default ComfyUI input directory
        input_dir = folder_paths.get_input_directory()
        files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
        return {"required":
                    {"image": (sorted(files), {"image_upload": True})},
                }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "prompt")
    FUNCTION = "load_image_and_extract"
    CATEGORY = "image"

    def load_image_and_extract(self, image):
        # Locate and open the image
        image_path = folder_paths.get_annotated_filepath(image)
        i = Image.open(image_path)
        
        # 1. Process the Image for ComfyUI Output (Convert to tensor)
        i = ImageOps.exif_transpose(i)
        img = i.convert("RGB")
        img = np.array(img).astype(np.float32) / 255.0
        img = torch.from_numpy(img)[None,] # Add batch dimension
        
        # 2. Extract the Metadata Prompt
        prompt_text = "No prompt found."
        
        # ComfyUI typically embeds the graph in the "prompt" key
        if "prompt" in i.info:
            try:
                prompt_dict = json.loads(i.info["prompt"])
                found_prompt = False
                
                # Strategy A: Try finding the KSampler and tracing to the positive prompt
                for k, v in prompt_dict.items():
                    if v.get("class_type") == "KSampler":
                        pos_link = v.get("inputs", {}).get("positive", [None])[0]
                        if pos_link and str(pos_link) in prompt_dict:
                            pos_node = prompt_dict[str(pos_link)]
                            prompt_text = pos_node.get("inputs", {}).get("text", "")
                            found_prompt = True
                            break
                
                # Strategy B: Fallback to searching titles for "Positive"
                if not found_prompt:
                    for k, v in prompt_dict.items():
                        if v.get("class_type") == "CLIPTextEncode":
                            title = v.get("_meta", {}).get("title", "")
                            if "Positive" in title:
                                prompt_text = v.get("inputs", {}).get("text", "")
                                found_prompt = True
                                break
                
                # Strategy C: Absolute fallback to the very first text encode found
                if not found_prompt:
                    for k, v in prompt_dict.items():
                        if v.get("class_type") == "CLIPTextEncode":
                            prompt_text = v.get("inputs", {}).get("text", "")
                            break
                            
            except Exception as e:
                print(f"Failed to parse prompt metadata: {e}")

        # 3. Clean up the Prompt (Remove LoRAs and stray commas)
        if prompt_text != "No prompt found.":
            # Remove anything matching <lora:...>
            prompt_text = re.sub(r'<lora:[^>]+>', '', prompt_text)
            # Clean up resulting double commas (e.g. if a lora was between two commas)
            prompt_text = re.sub(r',\s*,', ',', prompt_text)
            # Strip trailing or leading spaces and commas
            prompt_text = prompt_text.strip(', \n\t')

        return (img, prompt_text)

# Node mappings for ComfyUI recognition
NODE_CLASS_MAPPINGS = {
    "LoadImageAndExtractPrompt": LoadImageAndExtractPrompt
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadImageAndExtractPrompt": "Load Image & Extract Prompt"
}