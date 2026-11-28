import argparse
import os
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration


def main():
    parser = argparse.ArgumentParser(description="学習用画像にBLIPでキャプションを付与")
    parser.add_argument("--data_dir", type=str, required=True, help="画像フォルダのパス")
    parser.add_argument("--trigger", type=str, default="New_history_style", help="トリガーワード")
    parser.add_argument("--overwrite", action="store_true", help="既存のtxtを上書きするか")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print("画像解析AI（BLIP）を読み込んでいます...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-large", torch_dtype=dtype
    ).to(device)

    valid_exts = (".png", ".jpg", ".jpeg", ".webp")
    image_files = sorted([f for f in os.listdir(args.data_dir) if f.lower().endswith(valid_exts)])

    count = 0
    for fname in image_files:
        stem = os.path.splitext(fname)[0]
        txt_path = os.path.join(args.data_dir, f"{stem}.txt")
        if os.path.exists(txt_path) and not args.overwrite:
            continue

        img_path = os.path.join(args.data_dir, fname)
        raw_image = Image.open(img_path).convert("RGB")
        inputs = processor(raw_image, return_tensors="pt").to(device, dtype)
        out = model.generate(**inputs, max_new_tokens=50)
        caption_en = processor.decode(out[0], skip_special_tokens=True)

        full_caption = f"{args.trigger.strip()}, {caption_en}"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(full_caption)
        count += 1
        print(f"作成完了: {stem}.txt -> {full_caption}")

    print(f"\n完了: 合計 {count} 件のテキストファイルを保存しました。")


if __name__ == "__main__":
    main()
