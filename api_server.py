import base64
import io
import os
import sys
import urllib.request
from datetime import datetime
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from deep_translator import GoogleTranslator

src_path = "/content/diffusers/src"
if os.path.exists(src_path):
    sys.path = [src_path] + [p for p in sys.path if p != src_path]

from diffusers import (
    AutoencoderKL,
    AutoPipelineForText2Image,
    DPMSolverMultistepScheduler,
)

LORA_DIR = "/content/drive/MyDrive/AI学習_出力LoRA"
OUT_DIR = "/content/drive/MyDrive/Generated_Images"

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
pipe = None
upsampler = None


def get_pipeline():
    global pipe
    if pipe is None:
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype)
        p = AutoPipelineForText2Image.from_pretrained(
            "gsdf/Counterfeit-V2.5", vae=vae, torch_dtype=dtype, use_safetensors=True
        )
        p.scheduler = DPMSolverMultistepScheduler.from_config(p.scheduler.config, use_karras_sigmas=True)
        if device == "cuda":
            p.enable_model_cpu_offload()
        pipe = p
    return pipe


def get_upsampler():
    global upsampler
    if upsampler is None:
        from spandrel import ModelLoader
        os.makedirs("/content/upscale_models", exist_ok=True)
        m_path = "/content/upscale_models/RealESRGAN_x4plus_anime_6B.pth"
        if not os.path.exists(m_path):
            url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
            urllib.request.urlretrieve(url, m_path)
        m = ModelLoader().load_from_file(m_path).to(device).eval()
        upsampler = m.half() if device == "cuda" else m
    return upsampler


@torch.inference_mode()
def apply_upscale(image: Image.Image, scale: float) -> Image.Image:
    model = get_upsampler()
    orig_w, orig_h = image.size
    arr = np.array(image).astype(np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    if device == "cuda":
        t = t.half()
    out = model(t).squeeze(0).permute(1, 2, 0).clamp(0, 1).float().cpu().numpy()
    res = Image.fromarray((out * 255.0).round().astype(np.uint8))
    if scale != 4.0:
        res = res.resize((int(orig_w * scale), int(orig_h * scale)), Image.Resampling.LANCZOS)
    return res


class GenReq(BaseModel):
    lora_mode: str = "drive"
    lora_name: str = ""
    trigger: str = ""
    lora_scale: float = 0.75
    prompt: str
    neg_prompt: str = "hat, headwear, close-up, simple background"
    width: int = 640
    height: int = 960
    steps: int = 35
    upscale: float = 2.0
    seed: int = -1


@app.get("/loras")
def list_loras():
    if not os.path.isdir(LORA_DIR):
        return {"loras": [], "gpu": device}
    files = sorted([f for f in os.listdir(LORA_DIR) if f.endswith(".safetensors")])
    return {"loras": files, "gpu": device}


@app.post("/generate")
def generate(req: GenReq):
    os.makedirs(OUT_DIR, exist_ok=True)
    p = get_pipeline()
    p.unload_lora_weights()

    lora_path = ""
    if req.lora_mode == "drive" and req.lora_name:
        lora_path = os.path.join(LORA_DIR, req.lora_name)
    elif req.lora_mode == "ext" and req.lora_name:
        lora_path = req.lora_name

    if lora_path and os.path.isfile(lora_path):
        p.load_lora_weights(os.path.dirname(lora_path) or ".", weight_name=os.path.basename(lora_path), adapter_name="active")
        p.set_adapters(["active"], adapter_weights=[req.lora_scale])

    en_p = GoogleTranslator(source="ja", target="en").translate(req.prompt) if any(ord(c) > 127 for c in req.prompt) else req.prompt
    en_n = GoogleTranslator(source="ja", target="en").translate(req.neg_prompt) if any(ord(c) > 127 for c in req.neg_prompt) else req.neg_prompt

    parts = ["masterpiece, best quality, ultra-detailed, sharp focus, intricate details", en_p]
    if req.lora_mode != "none" and req.trigger.strip():
        parts.insert(0, req.trigger.strip())
    final_prompt = ", ".join([x for x in parts if x])
    final_neg = f"lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry, {en_n}"

    actual_seed = req.seed if req.seed >= 0 else torch.randint(0, 2**32 - 1, (1,)).item()
    gen = torch.Generator("cpu").manual_seed(actual_seed)

    img = p(
        prompt=final_prompt,
        negative_prompt=final_neg,
        width=req.width,
        height=req.height,
        num_inference_steps=req.steps,
        guidance_scale=7.5,
        generator=gen,
    ).images[0]

    if req.upscale > 1.0:
        img = apply_upscale(img, req.upscale)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"illust_{ts}_seed{actual_seed}.png"
    save_path = os.path.join(OUT_DIR, fname)
    img.save(save_path, format="PNG")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return {"image": f"data:image/png;base64,{b64}", "seed": actual_seed, "size": f"{img.width}x{img.height}", "path": save_path}
