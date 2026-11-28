import argparse
import os
import sys
import urllib.request
from datetime import datetime
import numpy as np
import torch
from PIL import Image
from deep_translator import GoogleTranslator

src_path = "/content/diffusers/src"
if os.path.exists(src_path):
    sys.path = [src_path] + [p for p in sys.path if p != src_path]

from diffusers import (
    AutoencoderKL,
    AutoPipelineForText2Image,
    DPMSolverMultistepScheduler,
)


def translate_if_needed(text: str) -> str:
    if not text or not text.strip():
        return ""
    if any(ord(c) > 127 for c in text):
        return GoogleTranslator(source="ja", target="en").translate(text)
    return text


def build_upscaler(device: str):
    from spandrel import ModelLoader

    model_dir = "/content/upscale_models"
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "RealESRGAN_x4plus_anime_6B.pth")

    if not os.path.exists(model_path):
        url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
        print("AI超解像モデル（RealESRGAN_x4plus_anime_6B）をダウンロード中...")
        urllib.request.urlretrieve(url, model_path)

    model = ModelLoader().load_from_file(model_path)
    model = model.to(device).eval()
    if device == "cuda":
        model = model.half()
    return model


@torch.inference_mode()
def upscale_image(image: Image.Image, model, scale: float, device: str) -> Image.Image:
    orig_w, orig_h = image.size
    img_np = np.array(image).astype(np.float32) / 255.0
    tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(device)
    if device == "cuda":
        tensor = tensor.half()

    # 4倍超解像モデルで推論
    output = model(tensor)
    output = output.squeeze(0).permute(1, 2, 0).clamp(0, 1).float().cpu().numpy()
    upscaled = Image.fromarray((output * 255.0).round().astype(np.uint8))

    # 指定された倍率（例: 2.0倍）にリサイズ調整
    if scale != 4.0:
        target_size = (int(orig_w * scale), int(orig_h * scale))
        upscaled = upscaled.resize(target_size, resample=Image.Resampling.LANCZOS)
    return upscaled


def main():
    parser = argparse.ArgumentParser(description="高画質AIイラスト生成 CLI")
    parser.add_argument("--prompt", type=str, required=True, help="プロンプト（日本語・英語対応）")
    parser.add_argument("--neg_prompt", type=str, default="hat, headwear, close-up, simple background", help="ネガティブプロンプト")
    parser.add_argument("--lora", type=str, default=None, help="LoRAファイルのパス（不要なら省略）")
    parser.add_argument("--trigger", type=str, default="", help="トリガーワード")
    parser.add_argument("--lora_scale", type=float, default=0.75, help="LoRA適用強度")
    parser.add_argument("--width", type=int, default=640, help="基本幅 (px)")
    parser.add_argument("--height", type=int, default=960, help="基本高さ (px)")
    parser.add_argument("--steps", type=int, default=35, help="ステップ数")
    parser.add_argument("--cfg", type=float, default=7.5, help="CFG Scale")
    parser.add_argument("--upscale", type=float, default=2.0, help="AI超解像の拡大倍率（1で無効、2で2倍高画質化）")
    parser.add_argument("--count", type=int, default=1, help="生成枚数")
    parser.add_argument("--seed", type=int, default=-1, help="シード値（-1でランダム）")
    parser.add_argument("--output_dir", type=str, default="/content/drive/MyDrive/Generated_Images", help="保存先フォルダ")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print("モデルを読み込んでいます...")
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype)
    pipe = AutoPipelineForText2Image.from_pretrained(
        "gsdf/Counterfeit-V2.5", vae=vae, torch_dtype=dtype, use_safetensors=True
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, use_karras_sigmas=True
    )
    if device == "cuda":
        pipe.enable_model_cpu_offload()

    if args.lora and os.path.isfile(args.lora):
        print(f"LoRAを読み込み中: {args.lora} (強度: {args.lora_scale})")
        pipe.load_lora_weights(
            os.path.dirname(args.lora) or ".",
            weight_name=os.path.basename(args.lora),
            adapter_name="active_lora",
        )
        pipe.set_adapters(["active_lora"], adapter_weights=[args.lora_scale])

    upsampler = build_upscaler(device) if args.upscale > 1.0 else None

    en_prompt = translate_if_needed(args.prompt)
    en_neg = translate_if_needed(args.neg_prompt)

    parts = ["masterpiece, best quality, ultra-detailed, sharp focus, intricate details", en_prompt]
    if args.trigger.strip():
        parts.insert(0, args.trigger.strip())
    final_prompt = ", ".join([p for p in parts if p])

    final_neg = (
        "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, "
        "fewer digits, cropped, worst quality, low quality, normal quality, "
        f"jpeg artifacts, signature, watermark, username, blurry, {en_neg}"
    )

    for i in range(args.count):
        actual_seed = args.seed if (args.seed >= 0 and args.count == 1) else torch.randint(0, 2**32 - 1, (1,)).item()
        generator = torch.Generator("cpu").manual_seed(actual_seed)
        print(f"[{i+1}/{args.count}] 生成中... (Seed: {actual_seed})")

        image = pipe(
            prompt=final_prompt,
            negative_prompt=final_neg,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
            guidance_scale=args.cfg,
            generator=generator,
        ).images[0]

        if upsampler is not None:
            print(f"AI超解像（Real-ESRGAN x{args.upscale}）を適用中...")
            image = upscale_image(image, upsampler, args.upscale, device)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"illust_{timestamp}_seed{actual_seed}.png"
        save_path = os.path.join(args.output_dir, filename)
        image.save(save_path, format="PNG")
        print(f"✅ 保存完了 ({image.width}x{image.height}): {save_path}")


if __name__ == "__main__":
    main()
