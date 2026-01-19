"""
Utility: Convert full training checkpoint -> clean model weights

Usage:
    python convert_checkpoint.py --input checkpoints/model_epoch6.pth --output checkpoints/gui_model_clean.pth
"""

import torch
import argparse
import os

def convert_checkpoint(input_path, output_path):
    if not os.path.exists(input_path):
        print(f"❌ Error: Input checkpoint not found at {input_path}")
        return

    print(f"📦 Loading checkpoint from: {input_path}")
    checkpoint = torch.load(input_path, map_location='cpu')

    # If it's a full checkpoint
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
        print("✅ Extracted 'model_state' from full checkpoint.")
    else:
        state_dict = checkpoint
        print("⚠️ Input file is already a pure state_dict.")

    # Save clean weights
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(state_dict, output_path)
    print(f"✅ Clean model saved to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert full training checkpoint to clean model weights.")
    parser.add_argument("--input", required=True, help="Path to full training checkpoint (.pth)")
    parser.add_argument("--output", required=True, help="Path to save cleaned model weights")
    args = parser.parse_args()

    convert_checkpoint(args.input, args.output)
