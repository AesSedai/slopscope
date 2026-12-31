"""Top-K Sparse Autoencoder, centered TopKSAEEncoder, and AuditedSAEBank.

Supports both fast inference scoring and exact differentiable PyTorch loss computation for
downstream activation-space regularization (push-away training).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
from torch import nn

BANK_SCHEMA = "slopscope-bank/2"


class TopKSAE(nn.Module):
    """Top-K Sparse Autoencoder with unit-norm decoder columns and dead-latent auxiliary loss."""

    def __init__(self, d_in: int, n_latents: int, k: int = 16, aux_k: int = 64):
        super().__init__()
        self.d_in = int(d_in)
        self.n_latents = int(n_latents)
        self.k = min(int(k), self.n_latents)
        self.aux_k = min(int(aux_k), self.n_latents)

        self.b_pre = nn.Parameter(torch.zeros(self.d_in))
        self.W_dec = nn.Parameter(torch.empty(self.n_latents, self.d_in))
        self.W_enc = nn.Parameter(torch.empty(self.n_latents, self.d_in))
        self.b_enc = nn.Parameter(torch.zeros(self.n_latents))

        nn.init.kaiming_uniform_(self.W_dec, a=math.sqrt(5))
        with torch.no_grad():
            self.W_dec.div_(self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8))
            self.W_enc.copy_(self.W_dec)

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.div_(self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8))

    def encode_pre(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x - self.b_pre, self.W_enc, self.b_enc)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = self.encode_pre(x)
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, idx, F.relu(vals))

    def forward(
        self,
        x: torch.Tensor,
        dead_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pre = self.encode_pre(x)
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        z = torch.zeros_like(pre).scatter(-1, idx, F.relu(vals))
        x_hat = z @ self.W_dec + self.b_pre
        recon_loss = (x - x_hat).pow(2).sum(dim=-1).mean()

        aux_loss = x.new_zeros(())
        if dead_mask is not None and dead_mask.any():
            e = x - x_hat.detach()
            dead_pre = pre.masked_fill(~dead_mask.unsqueeze(0), -1e9)
            ak = min(self.aux_k, int(dead_mask.sum().item()))
            if ak > 0:
                av, ai = torch.topk(dead_pre, k=ak, dim=-1)
                z_aux = torch.zeros_like(pre).scatter(-1, ai, F.relu(av))
                aux_loss = (e - z_aux @ self.W_dec).pow(2).sum(dim=-1).mean()
        return x_hat, z, recon_loss, aux_loss


class TopKSAEEncoder(nn.Module):
    """Frozen centered unit-norm competing Top-K SAE encoder (`u = normalize(h - mu)`)."""

    def __init__(
        self,
        mu: torch.Tensor,
        b_pre: torch.Tensor,
        W_enc: torch.Tensor,
        b_enc: torch.Tensor,
        *,
        k: int = 16,
    ):
        super().__init__()
        self.k = int(k)
        self.d_in = int(b_pre.shape[0])
        self.n_latents = int(b_enc.shape[0])
        self.register_buffer("mu", mu.detach().float().clone())
        self.register_buffer("b_pre", b_pre.detach().float().clone())
        self.register_buffer("W_enc", W_enc.detach().float().clone())
        self.register_buffer("b_enc", b_enc.detach().float().clone())

    @classmethod
    def from_sae(cls, sae: TopKSAE, mu: torch.Tensor | None = None) -> TopKSAEEncoder:
        mu_t = torch.zeros(sae.d_in, dtype=torch.float32) if mu is None else mu.float()
        return cls(mu=mu_t, b_pre=sae.b_pre, W_enc=sae.W_enc, b_enc=sae.b_enc, k=sae.k)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_or_path: Path | str | dict[str, Any],
        *,
        map_location: str | torch.device = "cpu",
    ) -> TopKSAEEncoder:
        ckpt = (
            torch.load(ckpt_or_path, map_location=map_location, weights_only=True)
            if isinstance(ckpt_or_path, (str, Path))
            else ckpt_or_path
        )
        sd = ckpt.get("state_dict", ckpt)
        b_pre = sd["b_pre"].float()
        W_enc = sd["W_enc"].float()
        b_enc = sd["b_enc"].float()
        k = int(ckpt.get("k", 16))
        if "mu" not in ckpt:
            raise ValueError("The SAE checkpoint is missing its discovery mean.")
        return cls(mu=ckpt["mu"], b_pre=b_pre, W_enc=W_enc, b_enc=b_enc, k=k)

    def pre_activations(self, h: torch.Tensor) -> torch.Tensor:
        u = F.normalize(h.float() - self.mu, dim=-1, eps=1e-8)
        return F.linear(u - self.b_pre, self.W_enc, self.b_enc)

    def encode_sparse(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pre = self.pre_activations(h)
        vals, idx = torch.topk(pre, k=min(self.k, pre.shape[-1]), dim=-1)
        return idx, F.relu(vals)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        pre = self.pre_activations(h)
        vals, idx = torch.topk(pre, k=min(self.k, pre.shape[-1]), dim=-1)
        return torch.zeros_like(pre).scatter(-1, idx, F.relu(vals))


def compute_collinearity_weights(W_dec_selected: torch.Tensor) -> torch.Tensor:
    """Within-layer collinearity de-weighting: `1 / (1 + sum_{j != i} max(0, cos(v_i, v_j)))`."""
    n = W_dec_selected.shape[0]
    if n <= 1:
        return torch.ones(n, dtype=torch.float32, device=W_dec_selected.device)
    v = F.normalize(W_dec_selected.float(), dim=-1, eps=1e-8)
    g = (v @ v.T).clamp_min(0.0)
    g.fill_diagonal_(0.0)
    return 1.0 / (1.0 + g.sum(dim=-1))


def assign_layer_bands(layers: list[int], n_bands: int = 3) -> dict[int, int]:
    uniq = sorted(set(layers))
    if not uniq:
        return {}
    if len(uniq) <= n_bands:
        return {L: i for i, L in enumerate(uniq)}
    lo, hi = uniq[0], uniq[-1]
    span = max(1, hi - lo + 1)
    return {L: min(n_bands - 1, int(((L - lo) * n_bands) / span)) for L in uniq}


def compute_band_scales(
    layer_weights: dict[int, torch.Tensor],
    *,
    n_bands: int = 3,
) -> tuple[dict[int, int], list[float]]:
    """Compute per-band equalization multipliers so early/mid/late bands contribute equally."""
    band_map = assign_layer_bands(list(layer_weights.keys()), n_bands=n_bands)
    band_totals = [0.0] * n_bands
    for L, w in layer_weights.items():
        band_totals[band_map[L]] += float(w.sum().item())
    active = [t for t in band_totals if t > 0]
    target = (sum(active) / len(active)) if active else 1.0
    scales = [(target / t) if t > 0 else 1.0 for t in band_totals]
    return band_map, scales


def huber_excess_loss(z: torch.Tensor, delta: float = 3.0) -> torch.Tensor:
    """Elementwise Huber loss for nonnegative standardized excess `z >= 0`."""
    d = float(delta)
    return torch.where(z <= d, 0.5 * z.square(), d * z - 0.5 * d * d)


class LayerBankEntry(nn.Module):
    """Audited target-latent slice on a single transformer layer."""

    def __init__(
        self,
        layer: int,
        encoder: TopKSAEEncoder,
        target_ids: torch.Tensor,
        tau_act: torch.Tensor,
        scale_act: torch.Tensor,
        w_dir: torch.Tensor,
        names: list[str],
    ):
        super().__init__()
        self.layer = int(layer)
        self.encoder = encoder
        self.names = list(names)
        self.register_buffer("target_ids", target_ids.detach().long().clone())
        self.register_buffer("tau_act", tau_act.detach().float().clone())
        self.register_buffer("scale_act", scale_act.detach().float().clamp_min(1e-4).clone())
        self.register_buffer("w_dir", w_dir.detach().float().clone())

    @property
    def n_dirs(self) -> int:
        return int(self.target_ids.numel())

    def standardized_excess(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(act_sel, z)` where `z = relu((act_sel - tau_act) / scale_act)`."""
        act = self.encoder(h)
        act_sel = act.index_select(-1, self.target_ids)
        z = F.relu((act_sel - self.tau_act) / self.scale_act)
        return act_sel, z

    def score_sentences(self, h: torch.Tensor, *, z_cap: float = 3.0) -> dict[str, torch.Tensor]:
        act_sel, z = self.standardized_excess(h)
        clamped = z.clamp_max(float(z_cap))
        return {
            "act": act_sel,
            "z": z,
            "hits": (z > 0),
            "sent_severity": clamped.sum(dim=-1),
            "sent_weighted_severity": (clamped * self.w_dir).sum(dim=-1),
        }

    def differentiable_loss(
        self,
        h: torch.Tensor,
        *,
        ref_norms: torch.Tensor | None = None,
        length_weights: torch.Tensor | None = None,
        huber_delta: float = 3.0,
        norm_guard_weight: float = 1.0,
        norm_deadband: float = 0.05,
        n_hooked_layers: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable centered Top-K SAE push-away loss + `±norm_deadband` log-norm guard.

        Returns:
            `(slop_loss, norm_guard_loss, n_hits_detached)`
        """
        _, z = self.standardized_excess(h)
        huber = huber_excess_loss(z, delta=huber_delta)
        weighted = (huber * self.w_dir).sum(dim=-1)

        m = max(1, h.shape[0])
        if length_weights is not None:
            lw = length_weights.to(device=h.device, dtype=torch.float32)
            slop_loss = (weighted * lw).sum() / m
        else:
            slop_loss = weighted.mean()

        if ref_norms is not None and norm_guard_weight > 0.0:
            norms = h.float().norm(dim=-1).clamp_min(1e-8)
            ref_n = ref_norms.to(device=h.device, dtype=torch.float32).clamp_min(1e-8)
            log_ratio = (norms / ref_n).log()
            hi_lim = math.log(1.0 + norm_deadband)
            lo_lim = math.log(max(1e-4, 1.0 - norm_deadband))
            exc = F.relu(log_ratio - hi_lim) + F.relu(lo_lim - log_ratio)
            norm_loss = (0.5 * exc.square()).mean() * (float(norm_guard_weight) / max(1, n_hooked_layers))
        else:
            norm_loss = h.new_zeros((), dtype=torch.float32)

        n_hits = (z > 0).float().sum().detach()
        return slop_loss, norm_loss, n_hits


def _bank_path(path: Path | str) -> Path:
    path = Path(path)
    if path.suffix != ".safetensors":
        raise ValueError("Expected a .safetensors bank. Rebuild it with `slopscope build RUN`.")
    return path


def _export_model_id(model_id: str) -> str:
    """Keep Hub IDs intact and reduce local paths to the checkpoint directory name."""
    model_id = (model_id or "").strip()
    path = PureWindowsPath(model_id)  # Handles both slash styles on any host.
    if path.anchor or "\\" in model_id or model_id.startswith(("./", "../", "~")):
        return path.name
    if model_id.count("/") == 1 and not Path(model_id).is_dir():
        return model_id  # Hugging Face org/repo
    return path.name


def _bank_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class AuditedSAEBank(nn.Module):
    """Multi-layer collection of audited centered Top-K SAE encoders."""

    def __init__(self, entries: dict[int, LayerBankEntry], meta: dict[str, Any] | None = None):
        super().__init__()
        self.meta: dict[str, Any] = dict(meta or {})
        self.entries = nn.ModuleDict({str(int(L)): entry for L, entry in sorted(entries.items())})

    @property
    def layers(self) -> list[int]:
        return sorted(int(k) for k in self.entries)

    @property
    def n_dirs(self) -> int:
        return sum(self[L].n_dirs for L in self.layers)

    def __getitem__(self, layer: int) -> LayerBankEntry:
        return self.entries[str(int(layer))]  # type: ignore[return-value]

    def __contains__(self, layer: int) -> bool:
        return str(int(layer)) in self.entries

    def to_layer_devices(self, dec_layers: nn.ModuleList) -> AuditedSAEBank:
        for L in self.layers:
            dev = next(dec_layers[L].parameters()).device
            self[L].to(dev)
        return self

    def save(self, path: Path | str) -> dict[str, Any]:
        """Save a self-contained bank with per-layer names and Top-K settings in the header."""
        path = _bank_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        layers = {key: {"names": e.names, "k": e.encoder.k} for key, e in self.entries.items()}
        local_keys = {"bank_path", "bank_sha256", "sha256", "audit_source", "approved_source"}
        meta_out = {
            **{k: v for k, v in self.meta.items() if k not in local_keys},
            "kind": "slopscope_topk_sae_encoder_bank",
            "schema": BANK_SCHEMA,
            "n_dirs": self.n_dirs,
            "n_layers": len(layers),
        }
        if "model_id" in meta_out:
            meta_out["model_id"] = _export_model_id(meta_out["model_id"])
        tensors = {}
        for key, tensor in self.state_dict().items():
            if key.endswith(".W_enc"):
                tensor = tensor.half()
            tensors[key] = tensor.cpu().contiguous()
        header = json.dumps({"meta": meta_out, "layers": layers}, ensure_ascii=False)
        tmp_path = path.with_name(f".{path.name}.tmp")
        save_file(tensors, str(tmp_path), metadata={"slopscope": header})
        tmp_path.replace(path)
        meta_out["sha256"] = _bank_sha256(path)
        return meta_out

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        map_location: str | torch.device = "cpu",
    ) -> AuditedSAEBank:
        p = _bank_path(path)
        entries: dict[int, LayerBankEntry] = {}
        try:
            with safe_open(str(p), framework="pt", device=str(map_location)) as f:
                header = json.loads((f.metadata() or {})["slopscope"])
                meta = header["meta"]
                if meta["schema"] != BANK_SCHEMA:
                    raise ValueError(f"Unsupported bank schema in {p}. Rebuild with `slopscope build RUN`.")
                for key, layer in header["layers"].items():
                    prefix = f"entries.{key}."
                    encoder = TopKSAEEncoder(
                        mu=f.get_tensor(prefix + "encoder.mu"),
                        b_pre=f.get_tensor(prefix + "encoder.b_pre"),
                        W_enc=f.get_tensor(prefix + "encoder.W_enc"),
                        b_enc=f.get_tensor(prefix + "encoder.b_enc"),
                        k=layer["k"],
                    )
                    entries[int(key)] = LayerBankEntry(
                        layer=int(key),
                        encoder=encoder,
                        target_ids=f.get_tensor(prefix + "target_ids"),
                        tau_act=f.get_tensor(prefix + "tau_act"),
                        scale_act=f.get_tensor(prefix + "scale_act"),
                        w_dir=f.get_tensor(prefix + "w_dir"),
                        names=layer["names"],
                    )
        except (SafetensorError, KeyError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid SlopScope bank: {p}. Rebuild with `slopscope build RUN`.") from exc
        meta["bank_path"] = str(p)
        meta["bank_sha256"] = _bank_sha256(p)
        return cls(entries=entries, meta=meta)
