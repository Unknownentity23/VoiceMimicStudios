#!/usr/bin/env python3
"""
Helper script to export a standard RVC v2 (.pth) voice checkpoint into an ONNX model
compatible with VoiceMimic Studio on Android.

Usage (in Google Colab or Python environment with torch + onnx + rvc):
    python convert_rvc_pth_to_onnx.py --pth my_singer.pth --out my_singer.onnx
"""
import argparse
import json
import onnx
import torch


def embed_metadata(onnx_path: str, sr: int, has_f0: bool, emb_channels: int):
    model = onnx.load(onnx_path)
    meta = {
        "samplingRate": sr,
        "f0": has_f0,
        "embChannels": emb_channels,
        "embedder": "contentvec" if emb_channels == 768 else "hubert_base",
    }
    prop = model.metadata_props.add()
    prop.key = "metadata"
    prop.value = json.dumps(meta)
    onnx.save(model, onnx_path)
    print(f"Embedded metadata into {onnx_path}: {meta}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True, help="Path to exported RVC .onnx file")
    parser.add_argument("--sr", type=int, default=40000, choices=[32000, 40000, 48000])
    parser.add_argument("--f0", action="store_true", default=True)
    parser.add_argument("--v1", action="store_true", help="Set if model is RVC v1 (256-dim)")
    args = parser.parse_args()

    emb_channels = 256 if args.v1 else 768
    embed_metadata(args.onnx, args.sr, args.f0, emb_channels)


if __name__ == "__main__":
    main()
