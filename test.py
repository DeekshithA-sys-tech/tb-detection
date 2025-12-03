import sys
from pathlib import Path
import onnxruntime as ort
import os

# --- CONFIG ---
# Either build a path relative to your script or set an absolute path.
# Example: project root -> voyage-imaging\backend\src\ml_model\tuberModel.onnx
MODEL_REL_PATH = Path("voyage-imaging") / "backend" / "src" / "ml_model" / "tuberModel.onnx"

# If the ONNX is in a different folder, set MODEL_PATH = Path(r"C:\full\path\to\tuberModel.onnx")
MODEL_PATH = MODEL_REL_PATH.resolve()

USE_GPU = False  # set True only if you have onnxruntime with CUDA installed

# --- Helpers ---
def load_session(model_path: Path, use_gpu: bool = False) -> ort.InferenceSession:
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model file not found: {model_path}")
    # Print for debugging
    print("Loading ONNX model from:", model_path)
    providers = ["CPUExecutionProvider"]
    if use_gpu:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(model_path), providers=providers)
    return sess

def show_model_io(sess: ort.InferenceSession):
    print("\nModel inputs:")
    for i in sess.get_inputs():
        print("  name:", i.name, "shape:", i.shape, "type:", i.type)
    print("\nModel outputs:")
    for o in sess.get_outputs():
        print("  name:", o.name, "shape:", o.shape, "type:", o.type)

# --- Main ---
if __name__ == "__main__":
    try:
        sess = load_session(MODEL_PATH, use_gpu=USE_GPU)
        show_model_io(sess)
        print("\nModel loaded successfully.")
    except FileNotFoundError as e:
        print("FileNotFoundError:", e, file=sys.stderr)
        print("Please check the model path. If the file exists, try printing MODEL_PATH to confirm.")
        sys.exit(1)
    except Exception as e:
        # Catch ONNXRuntime errors and show a more helpful message
        print("Failed to load the ONNX model. Error:", repr(e), file=sys.stderr)
        print("Possible causes:\n"
              "- model path incorrect or string had escape sequences\n"
              "- model file corrupted or incomplete\n"
              "- onnxruntime not compatible with this model\n"
              "- missing permissions\n")
        sys.exit(2)


import numpy as np
from PIL import Image
import onnxruntime as ort

# If you already have `sess` from before, you don't need this
MODEL_PATH = r"voyage-imaging\backend\src\ml_model\tuberModel.onnx"
sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])

# ImageNet-style normalization (very common; change if needed)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))          # (W, H)

    arr = np.array(img).astype(np.float32) / 255.0   # [0,1], shape (H, W, 3)
    arr = (arr - MEAN) / STD                         # normalize
    arr = np.transpose(arr, (2, 0, 1))               # (3, H, W)
    arr = np.expand_dims(arr, axis=0)                # (1, 3, 224, 224)
    return arr

def predict(image_path: str):
    x = preprocess(image_path)

    input_name = sess.get_inputs()[0].name   # "actual_input"
    output_name = sess.get_outputs()[0].name # "output"

    logits = sess.run([output_name], {input_name: x})[0]  # shape (1, 2)
    logits = logits[0]  # (2,)

    # softmax to get probabilities
    exp = np.exp(logits - np.max(logits))
    probs = exp / exp.sum()

    pred_class = int(np.argmax(probs))
    return pred_class, probs

if __name__ == "__main__":
    img_path = r"C:\Users\deeks\Downloads\tb.jpg"   # put your image path here
    pred, probs = predict(img_path)
    print("Raw probs:", probs)
    print("Predicted class index:", pred)
    if pred == 0:
        print("Predicted Class: Normal")
    else:
        print("Predicted Class: Tuberculosis")