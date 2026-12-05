from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from pathlib import Path
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
OUT = Path("model")
OUT.mkdir(exist_ok=True)

print("Downloading tokenizer...")
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
tok.save_pretrained(OUT)

print("Downloading model...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

dummy = tok("This is a test", return_tensors="pt", padding="max_length", max_length=128, truncation=True)
onnx_path = OUT / "model.onnx"

print("Exporting to ONNX with opset 14...")
torch.onnx.export(
    model,
    (dummy["input_ids"], dummy["attention_mask"]),
    str(onnx_path),
    input_names=["input_ids", "attention_mask"],
    output_names=["logits"],
    dynamic_axes={
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    },
    opset_version=14,  # <--- ЖЕСТКО ЗАДАЕМ OPSET 14
    # Отключаем константную свертку, чтобы избежать проблем с Shape в новых версиях PyTorch
    do_constant_folding=False 
)

print("Quantizing to int8...")
quantized_path = OUT / "model_int8.onnx"
quantize_dynamic(str(onnx_path), str(quantized_path), weight_type=QuantType.QInt8)

onnx_path.unlink()
print(f"Done. Model size: {quantized_path.stat().st_size / 1024 / 1024:.1f} MB")