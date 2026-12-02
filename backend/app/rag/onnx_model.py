"""Build the int8 ONNX embedding model: `python -m app.rag.onnx_model [--out DIR]`.

Downloads the model's official fp32 ONNX export and SentencePiece file from the Hugging Face Hub
(at the pinned `EMBEDDING_MODEL_REVISION`) and quantizes the weights to int8 (per channel) with
onnxruntime's dynamic quantization: 470 MB -> ~120 MB, so the model fits a 512 MB host. Dynamic
quantization stores weights as int8 and quantizes activations on the fly: no calibration data.

We quantize ourselves instead of using the repo's prebuilt int8 file, which targets one CPU
feature set (AVX-512 VNNI); this one runs on any x86 or ARM CPU.

Runs once at Docker build time (needs the `embeddings-build` extra); the runtime image only gets
the result. Retrieval quality of the result vs. the original: docs/technical-notes.md,
"Embeddings".
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from app.config import get_settings
from app.rag.embedder import ONNX_MODEL_FILE, SPM_FILE


def build(model_name: str, revision: str, out_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download
    from onnxruntime.quantization import QuantType, quantize_dynamic

    fp32 = Path(hf_hub_download(model_name, "onnx/model.onnx", revision=revision))
    spm_model = Path(hf_hub_download(model_name, f"onnx/{SPM_FILE}", revision=revision))

    out_dir.mkdir(parents=True, exist_ok=True)
    model_file = out_dir / ONNX_MODEL_FILE
    # per_channel: one scale per output column instead of one per matrix. Measured against the
    # original on our corpus: mean cosine 0.997 (per tensor: 0.988), same size.
    quantize_dynamic(fp32, model_file, weight_type=QuantType.QInt8, per_channel=True)
    shutil.copyfile(spm_model, out_dir / SPM_FILE)

    # Where the files came from, so a model directory can always be traced back.
    manifest = {
        "model": model_name,
        "revision": revision,
        "quantization": "onnxruntime quantize_dynamic, weights QInt8, per channel",
        "model_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return model_file


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(settings.embedding_onnx_dir))
    args = parser.parse_args()
    model_file = build(settings.embedding_model, settings.embedding_model_revision, args.out)
    print(f"{model_file} ({model_file.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
