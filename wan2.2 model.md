cd ~/ComfyUI
BASE="https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files"
wget -O models/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors "$BASE/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors"
wget -O models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors "$BASE/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
wget -O models/vae/wan2.2_vae.safetensors "$BASE/vae/wan2.2_vae.safetensors"
