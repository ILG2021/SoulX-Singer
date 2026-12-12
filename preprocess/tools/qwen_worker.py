"""Run in the dedicated Qwen ASR environment."""
import json
from pathlib import Path
import sys

import torch
from qwen_asr import Qwen3ASRModel


def transcribe(request):
    device = request["device"]
    dtype = torch.float32
    if device.startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    options = dict(device_map=device, dtype=dtype)
    root = Path(request["model_dir"])

    def source(name):
        local = root / name
        return str(local) if local.is_dir() else f"Qwen/{name}"

    model = Qwen3ASRModel.from_pretrained(
        source("Qwen3-ASR-0.6B"),
        forced_aligner=source("Qwen3-ForcedAligner-0.6B"),
        forced_aligner_kwargs=options,
        max_inference_batch_size=1,
        **options,
    )
    results = []
    for path in request["paths"]:
        result = model.transcribe(
            audio=path, language=request["language"], return_time_stamps=True
        )[0]
        if result.text.strip() and not result.time_stamps:
            raise ValueError(f"Missing Qwen timestamps for {path}")
        results.append([
            [item.text.strip(), item.start_time, item.end_time]
            for item in (result.time_stamps or []) if item.text.strip()
        ])
    return results


if __name__ == "__main__":
    data = json.load(sys.stdin.buffer)
    Path(sys.argv[1]).write_text(json.dumps(transcribe(data)), encoding="utf-8")
