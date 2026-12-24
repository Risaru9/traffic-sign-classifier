"""Inferensi satu crop rambu: python inference.py gambar.jpg."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf


def predict(image_path: Path, model_path: Path) -> dict:
    with Image.open(image_path) as image:
        rgb = ImageOps.equalize(image.convert("RGB"))
        rgb = rgb.resize((32, 32), Image.Resampling.BILINEAR)
        batch = np.asarray(rgb, dtype=np.float32)[None, ...] / 255.0
    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=4)
    interpreter.allocate_tensors()
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    interpreter.set_tensor(input_info["index"], batch)
    interpreter.invoke()
    probabilities = interpreter.get_tensor(output_info["index"])[0]
    labels = (model_path.parent / "label.txt").read_text(encoding="utf-8").splitlines()
    top3 = np.argsort(probabilities)[-3:][::-1]
    return {"image": str(image_path), "top3": [
        {"class_id": int(i), "label": labels[i], "probability": float(probabilities[i])}
        for i in top3
    ]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path(__file__).parent / "tflite/model.tflite")
    args = parser.parse_args()
    print(json.dumps(predict(args.image, args.model), indent=2))
