"""SVC fine-tuning from isolated vocals grouped by singer."""
import argparse
import random
import re
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from tqdm import tqdm

from cli.inference_svc import build_model
from preprocess.svc_slicing import vocal_ranges
from soulxsinger.models.modules import svc_lora
from soulxsinger.utils.audio_utils import load_wav
from soulxsinger.utils.file_utils import load_config


MAX_CHECKPOINTS = 10
FREE_VRAM = 2 * 1024 ** 3


def vocal_clips(files, audio):
    sr, hop = audio.sample_rate, audio.hop_size
    for path in tqdm(files, desc="Encoding vocals"):
        wav = load_wav(str(path), sr)
        length = wav.size(-1)
        if length < 2 * sr:
            tqdm.write(f"Skipping {path}: shorter than 2 seconds")
            continue
        sidecar = path.with_name(path.stem + "_f0.npy")
        pitch = np.load(sidecar) if sidecar.exists() else None
        if pitch is not None and (pitch.ndim != 1 or abs(len(pitch) - length / hop) > 2):
            raise ValueError(f"{sidecar}: expected full-length 50 Hz F0")
        for start, end in vocal_ranges(wav[0].numpy(), sr, hop):
            sliced = start != 0 or end != length
            segment_pitch = None
            if pitch is not None:
                segment_pitch = pitch[start // hop:(end + hop - 1) // hop]
            yield path, wav[:, start:end], segment_pitch, sliced


@torch.no_grad()
def prepare(model, files, device, singer_root=None):
    audio = model.audio_cfg
    extractor = None
    groups = {}
    for path, wav, pitch, sliced in vocal_clips(files, audio):
        singer = path.relative_to(singer_root).parts[0] if singer_root else "default"
        clips = groups.setdefault(singer, [])
        if pitch is None:
            if extractor is None:
                from preprocess.tools.f0_extraction import F0Extractor
                extractor = F0Extractor(
                    "pretrained_models/SoulX-Singer-Preprocess/rmvpe/rmvpe.pt",
                    device=device, target_sr=audio.sample_rate, hop_size=audio.hop_size,
                    verbose=False,
                )
            if sliced:
                with TemporaryDirectory() as folder:
                    segment = Path(folder) / "clip.wav"
                    sf.write(segment, wav[0].numpy(), audio.sample_rate, subtype="FLOAT")
                    pitch = extractor.process(str(segment))
            else:
                pitch = extractor.process(str(path))
        wav = wav.to(device)
        mel = model.mel(wav)
        frames = mel.size(1)
        if pitch.ndim != 1 or abs(len(pitch) - frames) > 2 or not np.isfinite(pitch).all():
            raise ValueError(f"{path}: expected {frames} finite F0 values at 50 Hz")
        if sliced and not (pitch > 0).any():
            continue
        if not (pitch > 0).any() or not mel.isfinite().all():
            raise ValueError(f"{path}: invalid audio or no voiced frames")
        f0 = torch.as_tensor(pitch, device=device, dtype=torch.float32)[None]
        f0 = F.pad(f0[:, :frames], (0, max(0, frames - f0.size(1))))
        content = model.whisper_encoder.encode(wav, sr=audio.sample_rate)
        content = F.pad(content[:, :frames], (0, 0, 0, max(0, frames - content.size(1))))
        features = content + model.f0_encoder(model.f0_to_coarse(f0))
        clips.append((mel.cpu(), features.cpu()))
    expected = {p.relative_to(singer_root).parts[0] for p in files} if singer_root else {"default"}
    for singer in sorted(expected):
        count = len(groups.get(singer, []))
        if count < 2:
            raise ValueError(f"{singer}: need at least two usable clips after slicing, got {count}")
        print(f"{singer}: prepared {count} vocal clips")
    return list(groups.values())


def step_checkpoints(output):
    """Map step to path for files such as lora_step100.pt next to lora.pt."""
    pattern = re.compile(re.escape(output.stem) + r"_step(\d+)" + re.escape(output.suffix))
    matches = ((pattern.fullmatch(p.name), p) for p in output.parent.glob("*"))
    return {int(match[1]): path for match, path in matches if match}


def prune_checkpoints(output):
    saved = step_checkpoints(output)
    for step in sorted(saved)[:-MAX_CHECKPOINTS]:
        try:
            saved[step].unlink()
        except OSError as error:  # Windows locks files that another program is reading.
            tqdm.write(f"Could not remove {saved[step]}: {error}")


def save_model(model, optimizer, args, step):
    output = args.output
    if args.layers is None:
        checkpoint = {
            "format": "svc-lora-v1", "rank": args.rank, "alpha": args.alpha,
            "include_ffn": args.ffn, "adapter": svc_lora.adapter_state(model, args.ffn),
            "optimizer": optimizer.state_dict(),
            "rng": {
                "python": random.getstate(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(args.device) if args.device.startswith("cuda") else None,
            },
        }
        output = output.with_name(f"{output.stem}_step{step}{output.suffix}")
    else:
        checkpoint = {"state_dict": model.state_dict()}
    checkpoint["step"] = step
    save_atomic(checkpoint, output)
    if args.layers is None:
        prune_checkpoints(args.output)


def restore(model, optimizer, checkpoint, args):
    svc_lora.load_adapter(model, checkpoint["adapter"], args.ffn)
    if "optimizer" not in checkpoint:
        print("No optimizer state in checkpoint. Continuing with a fresh optimizer.")
        # Avoid replaying the random pairs drawn at the start of the original run.
        random.seed(args.seed + checkpoint["step"])
        torch.manual_seed(args.seed + checkpoint["step"])
        return
    optimizer.load_state_dict(checkpoint["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = args.lr
    rng = checkpoint["rng"]
    random.setstate(rng["python"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and args.device.startswith("cuda"):
        torch.cuda.set_rng_state(rng["cuda"], args.device)


def save_atomic(checkpoint, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        torch.save(checkpoint, temp)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


def limit_vram(device):
    """Keep 2 GB free. PyTorch releases its cache and retries when it reaches the limit.

    Clip lengths vary, so cached blocks fragment and reserved VRAM would otherwise keep growing.
    """
    index = torch.device(device).index
    device = torch.cuda.current_device() if index is None else index
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(device)
    if free <= FREE_VRAM:
        print(f"Warning: only {free / 1024 ** 3:.1f} GB VRAM free, running without a limit")
        return
    limit = torch.cuda.memory_reserved(device) + free - FREE_VRAM
    torch.cuda.set_per_process_memory_fraction(limit / total, device)
    print(f"VRAM limit: {limit / 1024 ** 3:.1f} of {total / 1024 ** 3:.1f} GB")


def train(model, groups, args, checkpoint=None):
    dit = model.cfm_decoder.model.diff_estimator
    model.eval().requires_grad_(False)
    if args.layers is None:
        svc_lora.attach(model, args.rank, args.alpha, args.ffn)
    else:
        if not 1 <= args.layers <= len(dit.layers):
            raise ValueError(f"--layers must be between 1 and {len(dit.layers)}")
        for module in [*dit.layers[-args.layers:], dit.norm, dit.mel_out_mlp]:
            module.train().requires_grad_(True)
    dit.gradient_checkpointing = args.gradient_checkpointing
    print(f"Gradient checkpointing: {'on' if args.gradient_checkpointing else 'off'}")
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in params):,}")
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    start = 0
    if checkpoint is not None:
        restore(model, optimizer, checkpoint, args)
        start = checkpoint["step"]
    progress = tqdm(range(start + 1, args.steps + 1), desc="Fine-tuning",
                    initial=start, total=args.steps)
    if args.device.startswith("cuda"):
        limit_vram(args.device)
    for step in progress:
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for _ in range(args.accumulate):
            clips = random.choice(groups) if len(groups) > 1 else groups[0]
            reference, target = random.sample(clips, 2)
            mel, features = [torch.cat(pair, dim=1).to(args.device)
                             for pair in zip(reference, target)]
            loss = model(mel, features, reference[0].size(1)) / args.accumulate
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        progress.set_postfix(loss=total)
        if step % args.save_every == 0 or step == args.steps:
            save_model(model, optimizer, args, step)


def load_resume(parser, args):
    if args.resume == "latest":
        saved = step_checkpoints(args.output)
        if not saved:
            parser.error(f"No {args.output.stem}_stepN{args.output.suffix} in {args.output.parent}. Pass --resume PATH")
        path = saved[max(saved)]
    else:
        path = Path(args.resume)
        if not path.is_file():
            parser.error(f"Resume checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "svc-lora-v1":
        parser.error("--resume expects a SoulX SVC LoRA checkpoint")
    for name in ("rank", "alpha"):
        if getattr(args, name) not in (None, checkpoint[name]):
            parser.error(f"--{name} differs from the checkpoint ({checkpoint[name]})")
        setattr(args, name, checkpoint[name])
    if args.ffn and not checkpoint["include_ffn"]:
        parser.error("--ffn differs from the checkpoint")
    args.ffn = checkpoint["include_ffn"]
    if args.lr is None and "optimizer" in checkpoint:
        args.lr = checkpoint["optimizer"]["param_groups"][0]["lr"]
    print(f"Loaded {path}")
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true", help="Extract and save features, then exit")
    parser.add_argument("--multi-singer", action="store_true", help="One singer per top-level folder")
    parser.add_argument("--model_path", type=Path, default="pretrained_models/SoulX-Singer/model-svc.pt")
    parser.add_argument("--output", type=Path, help="Checkpoint file or existing directory (default: checkpoints/). "
                        "LoRA files are saved as NAME_stepN.pt")
    parser.add_argument("--resume", nargs="?", const="latest", metavar="PATH",
                        help="Continue from this LoRA checkpoint. The latest step of --output is used automatically")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--layers", type=int, help="Use legacy last-N-block tuning instead of LoRA")
    parser.add_argument("--rank", type=int)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--ffn", action="store_true", help="Also adapt MLP projections")
    parser.add_argument("--steps", type=int, default=500, help="Total steps, including resumed ones")
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=False,
                        help="Recompute activations to save VRAM at the cost of speed (default: off)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    lora = args.layers is None
    if not lora and (args.rank is not None or args.alpha is not None or args.ffn):
        parser.error("--layers cannot be combined with LoRA options")
    if args.resume and (not lora or args.prepare_only):
        parser.error("--resume only applies to LoRA training")
    if args.output is None or args.output == Path("checkpoints") or args.output.is_dir():
        directory = args.output or Path("checkpoints")
        args.output = directory / ("lora.pt" if lora else "finetuned.pt")
    if lora and not args.prepare_only and not args.resume and step_checkpoints(args.output):
        args.resume = "latest"
    checkpoint = load_resume(parser, args) if args.resume else None
    if args.rank is None:
        args.rank = 16
    if args.alpha is None:
        args.alpha = 2 * args.rank
    if args.rank < 1 or not np.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("rank and alpha must be positive")
    if args.lr is None:
        args.lr = 1e-4 if lora else 1e-5
    if min(args.steps, args.save_every, args.accumulate, args.lr) <= 0:
        parser.error("steps, save_every, accumulate and lr must be positive")
    output = args.output.resolve()
    if args.model_path.resolve() == output:
        parser.error("Choose an output different from the input checkpoint")
    cache = args.data / ".svc_features.pt"
    if cache.resolve() in (output, args.model_path.resolve()):
        parser.error("Feature cache must be separate from model checkpoints")
    config = load_config("soulxsinger/config/soulxsinger.yaml")
    if args.prepare_only:
        files = sorted(p for p in args.data.rglob("*") if p.suffix.lower() == ".wav" and p.is_file())
        if not files:
            parser.error("Provide WAV vocals")
        if args.multi_singer and any(path.parent == args.data for path in files):
            parser.error("--multi-singer requires every WAV under a singer folder")
        model = build_model(str(args.model_path), config, args.device)
        model.whisper_encoder.model.eval()
        groups = prepare(model, files, args.device, args.data if args.multi_singer else None)
        save_atomic({
            "format": "svc-features-v1",
            "multi_singer": args.multi_singer,
            "f0_weight": model.f0_encoder.weight.detach().cpu(),
            "groups": groups,
        }, cache)
        print(f"Saved features: {cache}")
        return

    if output.suffix.lower() in (".wav", ".npy"):
        parser.error("Checkpoint output cannot be a WAV or NumPy file")
    if lora:
        start = checkpoint["step"] if checkpoint else 0
        if start >= args.steps:
            parser.error(f"Checkpoint is already at step {start}. Set --steps above it, or choose another --output to start over")
        # Pruning keeps the highest steps, so leftovers from another run must not mix in.
        newer = [path.name for step, path in step_checkpoints(output).items() if step > start]
        if newer:
            parser.error(f"{output.parent} already has checkpoints beyond step {start}, such as "
                         f"{newer[0]}. Omit --resume to continue from the latest, or choose another --output")
    if not cache.is_file():
        parser.error(f"Missing {cache}. Run with --prepare-only first.")
    data = torch.load(cache, map_location="cpu", weights_only=True, mmap=True)
    if data.get("format") != "svc-features-v1" or data["multi_singer"] != args.multi_singer:
        parser.error("Rebuild features with --prepare-only and matching --multi-singer setting")
    groups = data["groups"]
    print(f"Loaded {sum(map(len, groups))} clips from {cache}")
    print(f"Checkpoint: {output.with_name(f'{output.stem}_stepN{output.suffix}') if lora else output}")
    if checkpoint:
        print(f"Resuming from step {checkpoint['step']}")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = build_model(str(args.model_path), config, args.device, load_whisper=False)
    if not torch.equal(data["f0_weight"], model.f0_encoder.weight.detach().cpu()):
        parser.error("F0 encoder changed. Run --prepare-only with the matching --model_path")
    model.vocoder.cpu()
    train(model, groups, args, checkpoint)


if __name__ == "__main__":
    main()
