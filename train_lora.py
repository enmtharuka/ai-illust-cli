import argparse
import json
import os
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description="DiffusersによるLoRA学習スクリプト")
    parser.add_argument("--data_dir", type=str, required=True, help="学習画像フォルダ")
    parser.add_argument("--output_dir", type=str, required=True, help="LoRA保存先フォルダ")
    parser.add_argument("--output_name", type=str, default="Old_history_style.safetensors", help="出力ファイル名")
    parser.add_argument("--base_model", type=str, default="gsdf/Counterfeit-V2.5")
    parser.add_argument("--steps", type=int, default=1000, help="学習ステップ数")
    parser.add_argument("--lr", type=float, default=1e-4, help="学習率")
    parser.add_argument("--rank", type=int, default=16, help="LoRAランク")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    valid_exts = (".png", ".jpg", ".jpeg", ".webp")
    entries = []

    for fname in sorted(os.listdir(args.data_dir)):
        if fname.lower().endswith(valid_exts):
            stem = os.path.splitext(fname)[0]
            txt_path = os.path.join(args.data_dir, f"{stem}.txt")
            if os.path.exists(txt_path):
                with open(txt_path, "r", encoding="utf-8") as f:
                    entries.append({"file_name": fname, "text": f.read().strip()})

    if not entries:
        raise RuntimeError("対応する .txt ファイルが見つかりません。先に caption.py を実行してください。")

    metadata_path = os.path.join(args.data_dir, "metadata.jsonl")
    with open(metadata_path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"学習データセット準備完了: {len(entries)} 件")

    temp_out = "/content/lora_train_temp"
    shutil.rmtree(temp_out, ignore_errors=True)
    os.makedirs(temp_out, exist_ok=True)

    train_script = "/content/diffusers/examples/text_to_image/train_text_to_image_lora.py"
    cmd = [
        "accelerate", "launch", "--mixed_precision=fp16", train_script,
        f"--pretrained_model_name_or_path={args.base_model}",
        f"--train_data_dir={args.data_dir}",
        "--caption_column=text",
        "--resolution=512",
        "--random_flip",
        "--train_batch_size=1",
        "--gradient_accumulation_steps=4",
        "--gradient_checkpointing",
        "--use_8bit_adam",
        "--mixed_precision=fp16",
        f"--max_train_steps={args.steps}",
        f"--learning_rate={args.lr}",
        "--lr_scheduler=cosine",
        "--lr_warmup_steps=100",
        f"--rank={args.rank}",
        "--seed=42",
        f"--output_dir={temp_out}",
    ]

    subprocess.run(cmd, check=True)

    generated = os.path.join(temp_out, "pytorch_lora_weights.safetensors")
    out_name = args.output_name if args.output_name.endswith(".safetensors") else f"{args.output_name}.safetensors"
    final_path = os.path.join(args.output_dir, out_name)
    shutil.copy2(generated, final_path)
    print(f"\n✅ LoRA保存完了: {final_path}")


if __name__ == "__main__":
    main()
