"""Low-rank adapters for the SVC diffusion transformer."""
import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.down = nn.Linear(base.in_features, rank, bias=False).to(base.weight)
        self.up = nn.Linear(rank, base.out_features, bias=False).to(base.weight)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.scale


def projections(model, include_ffn):
    layers = model.cfm_decoder.model.diff_estimator.layers
    for index, layer in enumerate(layers):
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            yield f"{index}.self_attn.{name}", layer.self_attn, name
        if include_ffn:
            for name in ("gate_proj", "up_proj", "down_proj"):
                yield f"{index}.mlp.{name}", layer.mlp, name


def attach(model, rank, alpha, include_ffn):
    if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    model.requires_grad_(False)
    for _, parent, name in projections(model, include_ffn):
        setattr(parent, name, LoRALinear(getattr(parent, name), rank, alpha))


def adapter_state(model, include_ffn):
    state = {}
    for key, parent, name in projections(model, include_ffn):
        module = getattr(parent, name)
        state[key + ".down"] = module.down.weight.detach()
        state[key + ".up"] = module.up.weight.detach()
    return state


@torch.no_grad()
def load_adapter(model, state, include_ffn):
    """Restore weights into attached adapters to continue training."""
    current = adapter_state(model, include_ffn)
    if current.keys() != state.keys():
        raise ValueError("Adapter layers do not match SVC model")
    for key, weight in current.items():
        if weight.shape != state[key].shape:
            raise ValueError(f"Incompatible LoRA shape at {key}")
        weight.copy_(state[key])


@torch.no_grad()
def merge_adapter(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "svc-lora-v1":
        raise ValueError("Expected a SoulX SVC LoRA checkpoint")
    rank = checkpoint["rank"]
    alpha = checkpoint["alpha"]
    if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Invalid LoRA scaling")
    state = checkpoint["adapter"]
    targets = list(projections(model, checkpoint["include_ffn"]))
    if len(state) != 2 * len(targets):
        raise ValueError("Adapter layer count does not match SVC model")
    updates = []
    for key, parent, name in targets:
        layer = getattr(parent, name)
        down, up = state[key + ".down"], state[key + ".up"]
        if down.shape != (rank, layer.in_features) or up.shape != (layer.out_features, rank):
            raise ValueError(f"Incompatible LoRA shape at {key}")
        updates.append((layer.weight, up, down))
    for weight, up, down in updates:
        weight.addmm_(up.to(weight), down.to(weight), alpha=alpha / rank)
