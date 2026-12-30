"""SSD-streamed PyTorch inference engine for Fish Audio Drama 3 on 4GB VRAM GPUs.

Implements the exact FishOmniModel specification (40-layer Qwen3.5 MoE hybrid
GatedDeltaNet + GQA backbone with bsgemm-moe FP8 experts, 13-layer Codebook-MTP
AudioDecoder tower, and Modded-DAC 44.1 kHz vocoder) using AirLLM-style
layer-wise + per-expert safetensors streaming directly from the original HF shards.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

import sys
sys.path.insert(0, "/home/kali/Desktop/Drama3-AirLLM")
from src.dac_codec import load_drama3_codec
from src.memory_monitor import MemoryMonitor

# Constants from sglang_omni.models.fishaudio_drama3.prompt & sampling
TTS_INSTRUCTION = "convert the provided text to speech"
REFERENCE_INSTRUCTION = "convert the provided text to speech reference to the following:"
MESSAGE_END = "<|im_end|>\n"
GENERATION_START = "<|im_start|>assistant\n<|voice|>"
SEMANTIC_BEGIN_TOKEN = "<|semantic:0|>"
SPEAKER_TAG_PATTERN = re.compile(r"<\|speaker:([0-9]+)\|>")

RAS_WINDOW_FRAMES = 16
RAS_TEMPERATURE = 1.0
RAS_TOP_P = 0.95
RAS_TOP_K = 30
CODEBOOK_TOP_K = 30
MINIMUM_TEMPERATURE = 1e-5


def rms_norm_zero_centered(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    out = out * (1.0 + weight.float())
    return out.to(x.dtype)


def rms_norm_gated(x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    out = weight * out.to(x.dtype)
    out = out * F.silu(gate.float())
    return out.to(x.dtype)


def dequantize_fp8_blockwise(
    w_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: int = 128,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    rows, cols = w_fp8.shape
    blocks = w_fp8.to(out_dtype).view(rows // block_size, block_size, cols // block_size, block_size)
    return (blocks * scale_inv.to(out_dtype)[:, None, :, None]).reshape(rows, cols)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_partial_rope_neox(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backbone non-interleaved partial RoPE: q/k [B, H, S, D], cos/sin [B, 1, S, rotary_dim]."""
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_emb = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_emb = (k_rot * cos) + (rotate_half(k_rot) * sin)
    return torch.cat([q_emb, q_pass], dim=-1), torch.cat([k_emb, k_pass], dim=-1)


def apply_partial_rope_interleaved(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """AudioDecoder tower interleaved partial RoPE: q/k [S, H, D], cos/sin [S, 1, rotary_dim//2]."""
    rotary_dim = cos.shape[-1] * 2
    q_rot = q[..., :rotary_dim]
    k_rot = k[..., :rotary_dim]
    q_even, q_odd = q_rot[..., 0::2].float(), q_rot[..., 1::2].float()
    k_even, k_odd = k_rot[..., 0::2].float(), k_rot[..., 1::2].float()
    q_out = torch.stack((q_even * cos - q_odd * sin, q_odd * cos + q_even * sin), dim=-1).flatten(-2).to(q.dtype)
    k_out = torch.stack((k_even * cos - k_odd * sin, k_odd * cos + k_even * sin), dim=-1).flatten(-2).to(k.dtype)
    return (
        torch.cat([q_out, q[..., rotary_dim:]], dim=-1),
        torch.cat([k_out, k[..., rotary_dim:]], dim=-1),
    )


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch chunked Gated DeltaNet forward from transformers Qwen3_5Moe."""
    initial_dtype = query.dtype
    batch_size, sequence_length, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, g)
    ]
    query = l2norm(query, dim=-1, eps=1e-6) * (query.shape[-1] ** -0.5)
    key = l2norm(key, dim=-1, eps=1e-6)

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
    beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))
    num_chunks = (sequence_length + pad_size) // chunk_size

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)
    strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = (cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)).masked_fill(strictly_upper_mask, float("-inf")).exp()

    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)
    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)

    if initial_state is None:
        last_recurrent_state = torch.zeros((batch_size, num_v_heads, k_head_dim, v_head_dim), dtype=torch.float32, device=query.device)
    else:
        last_recurrent_state = initial_state.to(torch.float32)
    core_attn_out = torch.zeros_like(new_values)

    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_recurrent_state
        inter_chunk_attn = query[:, :, i] @ last_recurrent_state
        core_attn_out[:, :, i] = inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new
        last_recurrent_state = last_recurrent_state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new

    core_attn_out = core_attn_out.reshape(batch_size, num_v_heads, -1, v_head_dim)[:, :, :sequence_length]
    return core_attn_out.transpose(1, 2).to(initial_dtype).contiguous(), last_recurrent_state


def torch_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    initial_dtype = query.dtype
    batch_size, sequence_length, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, g)
    ]
    query = l2norm(query, dim=-1, eps=1e-6) * (query.shape[-1] ** -0.5)
    key = l2norm(key, dim=-1, eps=1e-6)
    if initial_state is None:
        state = torch.zeros((batch_size, num_v_heads, k_head_dim, v_head_dim), dtype=torch.float32, device=query.device)
    else:
        state = initial_state.to(torch.float32)
    out = torch.zeros_like(value)
    for i in range(sequence_length):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        state = state * decay[:, :, i].exp()[..., None, None]
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta[:, :, i].unsqueeze(-1)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, i] = (state * q_t.unsqueeze(-1)).sum(dim=-2)
    return out.transpose(1, 2).contiguous().to(initial_dtype), state


class CheckpointStreamer:
    """Zero-duplication random-access safetensors streamer over the 15 HF shards."""

    def __init__(self, model_dir: Path, ram_cache_mb: int = 0) -> None:
        self.model_dir = model_dir
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx["weight_map"]
        self.handles: dict[str, object] = {}
        self.bytes_read: int = 0
        self.ram_cache_bytes = ram_cache_mb * 1024 * 1024
        self.cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.cache_used_bytes: int = 0

    def _handle(self, shard_name: str):
        if shard_name not in self.handles:
            self.handles[shard_name] = safe_open(
                str(self.model_dir / shard_name), framework="pt", device="cpu"
            )
        return self.handles[shard_name]

    def get_tensor(self, name: str, cache_eligible: bool = False) -> torch.Tensor:
        if cache_eligible and name in self.cache:
            self.cache.move_to_end(name)
            return self.cache[name]
        shard = self.weight_map[name]
        t = self._handle(shard).get_tensor(name)
        nbytes = t.numel() * t.element_size()
        self.bytes_read += nbytes
        if cache_eligible and self.ram_cache_bytes > 0 and nbytes <= self.ram_cache_bytes:
            while self.cache_used_bytes + nbytes > self.ram_cache_bytes and self.cache:
                _, old = self.cache.popitem(last=False)
                self.cache_used_bytes -= old.numel() * old.element_size()
            self.cache[name] = t
            self.cache_used_bytes += nbytes
        return t

    def get_embedding_rows(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Gather rows from `embed_tokens.weight` directly off NVMe without loading 1GB."""
        key = "model.language_model.embed_tokens.weight"
        sl = self._handle(self.weight_map[key]).get_slice(key)
        rows = []
        for tid in token_ids.tolist():
            r = sl[int(tid)]
            self.bytes_read += r.numel() * r.element_size()
            rows.append(r)
        return torch.stack(rows, dim=0)

    def get_lm_head_candidates(self, candidate_ids: torch.Tensor) -> torch.Tensor:
        """Load ONLY the 4,097 semantic+EOS rows of `lm_head.weight` (16 MiB)."""
        key = "lm_head.weight"
        sl = self._handle(self.weight_map[key]).get_slice(key)
        rows = []
        for tid in candidate_ids.tolist():
            r = sl[int(tid)]
            self.bytes_read += r.numel() * r.element_size()
            rows.append(r)
        return torch.stack(rows, dim=0)

    def close(self) -> None:
        self.handles.clear()
        self.cache.clear()
        self.cache_used_bytes = 0


def sample_top_k_top_p(logits: torch.Tensor, temperature: float, top_k: int, top_p: float, keep_crossing: bool = False) -> torch.Tensor:
    if temperature <= MINIMUM_TEMPERATURE or top_k == 1:
        return torch.argmax(logits.float(), dim=-1)
    scaled = logits.float() / max(temperature, MINIMUM_TEMPERATURE)
    sorted_logits, sorted_ids = torch.sort(scaled, dim=-1, descending=True)
    cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    ranks = torch.arange(sorted_logits.shape[-1], device=logits.device).unsqueeze(0)
    dropped = cum_probs > top_p
    if keep_crossing:
        dropped[:, 1:] = dropped[:, :-1].clone()
    if top_k > 0:
        dropped |= ranks >= top_k
    dropped[:, 0] = False
    probs = torch.softmax(sorted_logits.masked_fill(dropped, float("-inf")), dim=-1)
    choice = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return torch.gather(sorted_ids, -1, choice.unsqueeze(-1)).squeeze(-1)


class Drama3State:
    """Holds all recurrent, conv, and KV caches across backbone & tower on GPU."""

    def __init__(self, config: dict, device: torch.device) -> None:
        tc = config["text_config"]
        ad = config["audio_decoder_config"]
        self.device = device
        self.layer_types = tc["layer_types"]
        self.conv_states: dict[int, torch.Tensor] = {}
        self.recurrent_states: dict[int, torch.Tensor] = {}
        self.backbone_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.tower_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        conv_dim = tc["linear_num_key_heads"] * tc["linear_key_head_dim"] * 2 + tc["linear_num_value_heads"] * tc["linear_value_head_dim"]
        for i, lt in enumerate(self.layer_types):
            if lt == "linear_attention":
                self.conv_states[i] = torch.zeros((1, conv_dim, tc["linear_conv_kernel_dim"]), dtype=torch.bfloat16, device=device)
                self.recurrent_states[i] = torch.zeros(
                    (1, tc["linear_num_value_heads"], tc["linear_key_head_dim"], tc["linear_value_head_dim"]),
                    dtype=torch.float32,
                    device=device,
                )
        self.num_tower_layers = ad["shared_enrichment_layers"] + ad["num_codebooks"] - 1


class Drama3Engine:
    """Full SSD-streamed Fish Audio Drama 3 inference engine."""

    def __init__(self, model_dir: Path, device: str = "cuda:0", ram_cache_mb: int = 0, keep_tower_on_gpu: bool = False) -> None:
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.config = json.loads((self.model_dir / "config.json").read_text())
        self.tc = self.config["text_config"]
        self.ad = self.config["audio_decoder_config"]
        self.eos_token_id = int(self.config["eos_token_id"])
        self.semantic_start_id = int(self.config["semantic_start_token_id"])
        self.semantic_end_id = int(self.config["semantic_end_token_id"])
        self.codebook_size = int(self.ad["vocab_size"])
        self.num_codebooks = int(self.ad["num_codebooks"])
        self.backbone_cb_count = int(self.ad["vq_backbone_codebooks"])
        self.keep_tower_on_gpu = keep_tower_on_gpu

        self.candidate_ids = torch.tensor(
            sorted({self.eos_token_id, *range(self.semantic_start_id, self.semantic_end_id + 1)}),
            dtype=torch.int64,
            device=self.device,
        )
        self.streamer = CheckpointStreamer(self.model_dir, ram_cache_mb=ram_cache_mb)
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))

        # Precompute RoPE frequencies
        # Backbone (non-interleaved partial RoPE)
        b_rot_dim = int(self.tc["head_dim"] * self.tc["rope_parameters"]["partial_rotary_factor"])
        b_theta = float(self.tc["rope_parameters"]["rope_theta"])
        self.backbone_inv_freq = (
            1.0 / (b_theta ** (torch.arange(0, b_rot_dim, 2, dtype=torch.float32) / b_rot_dim))
        ).to(self.device)
        # Tower (interleaved partial RoPE)
        t_rot_dim = int(self.ad["head_dim"] * self.ad["rotary_percent"])
        t_theta = float(self.ad["rope_base"])
        self.tower_inv_freq = (
            1.0 / (t_theta ** (torch.arange(0, t_rot_dim, 2, dtype=torch.float32) / t_rot_dim))
        ).to(self.device)

        # Small resident tensors on GPU (~16 MiB lm_head + ~160 MiB codebook_embeddings)
        self.lm_head_cand = self.streamer.get_lm_head_candidates(self.candidate_ids.cpu()).to(self.device)
        self.codebook_embeddings = self.streamer.get_tensor("audio_decoder.codebook_embeddings.weight", cache_eligible=True).to(self.device)
        self.cb_offsets = torch.arange(self.num_codebooks, device=self.device) * self.codebook_size

    def _backbone_rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions[None, :, None].float() * self.backbone_inv_freq[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().unsqueeze(1).to(self.dtype), emb.sin().unsqueeze(1).to(self.dtype)

    def _tower_rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        angles = positions.unsqueeze(-1).float() * self.tower_inv_freq.unsqueeze(0)
        return angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)

    def encode_reference_audio(self, ref_audio_path: Path) -> torch.Tensor:
        """Load reference WAV/FLAC, resample to 44.1 kHz, encode to [10, frames] VQ codes on GPU, then free codec."""
        from scipy.signal import resample_poly
        audio_np, sr = sf.read(str(ref_audio_path), always_2d=True)
        mono = audio_np.mean(axis=1).astype("float32")
        codec, _, _ = load_drama3_codec(self.model_dir / "codec.pth", device=self.device)
        target_sr = int(codec.sample_rate)
        if sr != target_sr:
            g = math.gcd(sr, target_sr)
            mono = resample_poly(mono, target_sr // g, sr // g).astype("float32")
        wav_t = torch.from_numpy(mono).unsqueeze(0).to(self.device)  # [1, samples]
        with torch.no_grad():
            codes, _ = codec.encode(wav_t)
        codes_cpu = codes[0].cpu().to(torch.long)  # [10, frames]
        del codec, wav_t, codes
        gc.collect()
        torch.cuda.empty_cache()
        return codes_cpu

    def build_prompt_rows(
        self,
        text: str,
        ref_audio_codes: torch.Tensor | None = None,
        ref_text: str | None = None,
    ) -> torch.Tensor:
        if SPEAKER_TAG_PATTERN.match(text.lstrip()) is None:
            text = f"<|speaker:0|> {text}"
        has_ref = ref_audio_codes is not None and ref_text is not None
        segments: list[str | torch.Tensor] = [
            "<|im_start|>system\n",
            REFERENCE_INSTRUCTION if has_ref else TTS_INSTRUCTION,
        ]
        if has_ref:
            rt = ref_text.strip()
            if SPEAKER_TAG_PATTERN.match(rt) is None:
                rt = f"<|speaker:0|> {rt}"
            segments += [
                f"\n\n[Reference 1]\nText: {rt}\nSpeech: ",
                ref_audio_codes,
            ]
        segments += [
            MESSAGE_END,
            "<|im_start|>user\n",
            text,
            MESSAGE_END,
            GENERATION_START,
        ]
        rows = []
        for seg in segments:
            if isinstance(seg, str):
                ids = torch.tensor(self.tokenizer.encode(seg).ids, dtype=torch.long)
                tr = torch.zeros((ids.numel(), self.num_codebooks + 1), dtype=torch.long)
                tr[:, 0] = ids
                rows.append(tr)
            else:
                ac = seg.to(device="cpu", dtype=torch.long)
                rows.append(torch.cat([ac[:1] + self.semantic_start_id, ac]).T)
        return torch.cat(rows, dim=0)

    def _is_semantic(self, token_ids: torch.Tensor) -> torch.Tensor:
        return (token_ids >= self.semantic_start_id) & (token_ids <= self.semantic_end_id)

    def _embed_backbone(self, frames: torch.Tensor) -> torch.Tensor:
        text_emb = self.streamer.get_embedding_rows(frames[:, 0].cpu()).to(self.device, dtype=self.dtype)
        cb_rows = frames[:, 2 : 2 + self.backbone_cb_count].clamp(0, self.codebook_size - 1) + self.cb_offsets[1 : 1 + self.backbone_cb_count]
        cb_emb = F.embedding_bag(cb_rows, self.codebook_embeddings, mode="sum")
        mixed = (text_emb + cb_emb.to(self.dtype)) * (1.0 / math.sqrt(1.0 + self.backbone_cb_count))
        return torch.where(self._is_semantic(frames[:, 0]).unsqueeze(-1), mixed, text_emb)

    def _shared_input(self, frames: torch.Tensor) -> torch.Tensor:
        start = 1 + self.backbone_cb_count
        cb_rows = frames[:, 1 + start : 1 + self.num_codebooks].clamp(0, self.codebook_size - 1) + self.cb_offsets[start : self.num_codebooks]
        cb_emb = F.embedding_bag(cb_rows, self.codebook_embeddings, mode="sum")
        return torch.where(self._is_semantic(frames[:, 0]).unsqueeze(-1), cb_emb, 0.0)

    @torch.no_grad()
    def _run_backbone_layer(self, lid: int, x: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        p = f"model.language_model.layers.{lid}"
        eps = float(self.tc["rms_norm_eps"])
        lt = self.tc["layer_types"][lid]

        # Load non-expert weights for layer `lid`
        w_in_norm = self.streamer.get_tensor(f"{p}.input_layernorm.weight", True).to(self.device)
        residual = x
        h = rms_norm_zero_centered(x, w_in_norm, eps)
        del w_in_norm

        bsz, seq_len, _ = h.shape
        if lt == "linear_attention":
            in_qkv = self.streamer.get_tensor(f"{p}.linear_attn.in_proj_qkv.weight", True).to(self.device)
            in_z = self.streamer.get_tensor(f"{p}.linear_attn.in_proj_z.weight", True).to(self.device)
            in_b = self.streamer.get_tensor(f"{p}.linear_attn.in_proj_b.weight", True).to(self.device)
            in_a = self.streamer.get_tensor(f"{p}.linear_attn.in_proj_a.weight", True).to(self.device)
            conv_w = self.streamer.get_tensor(f"{p}.linear_attn.conv1d.weight", True).to(self.device).squeeze(1)
            dt_bias = self.streamer.get_tensor(f"{p}.linear_attn.dt_bias.weight" if False else f"{p}.linear_attn.dt_bias", True).to(self.device)
            a_log = self.streamer.get_tensor(f"{p}.linear_attn.A_log", True).to(self.device)
            g_norm_w = self.streamer.get_tensor(f"{p}.linear_attn.norm.weight", True).to(self.device)
            out_proj = self.streamer.get_tensor(f"{p}.linear_attn.out_proj.weight", True).to(self.device)

            mixed_qkv = F.linear(h, in_qkv).transpose(1, 2)
            z = F.linear(h, in_z).reshape(bsz, seq_len, -1, self.tc["linear_value_head_dim"])
            b = F.linear(h, in_b)
            a = F.linear(h, in_a)
            del in_qkv, in_z, in_b, in_a

            conv_state = state.conv_states[lid]
            if seq_len == 1 and int(positions[0].item()) > 0:
                cat_qkv = torch.cat([conv_state, mixed_qkv], dim=-1).to(conv_w.dtype)
                conv_state.copy_(cat_qkv[:, :, -conv_state.shape[-1] :])
                mixed_qkv = F.silu(F.conv1d(cat_qkv, conv_w.unsqueeze(1), None, padding=0, groups=conv_w.shape[0])[:, :, -1:])
            else:
                k_dim = conv_state.shape[-1]
                conv_state.copy_(F.pad(mixed_qkv, (max(0, k_dim - seq_len), 0))[:, :, -k_dim:])
                mixed_qkv = F.silu(
                    F.conv1d(mixed_qkv.to(conv_w.dtype), conv_w.unsqueeze(1), None, padding=k_dim - 1, groups=conv_w.shape[0])[:, :, :seq_len]
                )

            mixed_qkv = mixed_qkv.transpose(1, 2)
            key_dim = self.tc["linear_num_key_heads"] * self.tc["linear_key_head_dim"]
            val_dim = self.tc["linear_num_value_heads"] * self.tc["linear_value_head_dim"]
            q, k, v = torch.split(mixed_qkv, [key_dim, key_dim, val_dim], dim=-1)
            q = q.reshape(bsz, seq_len, self.tc["linear_num_key_heads"], self.tc["linear_key_head_dim"])
            k = k.reshape(bsz, seq_len, self.tc["linear_num_key_heads"], self.tc["linear_key_head_dim"])
            v = v.reshape(bsz, seq_len, self.tc["linear_num_value_heads"], self.tc["linear_value_head_dim"])
            n_rep = self.tc["linear_num_value_heads"] // self.tc["linear_num_key_heads"]
            q = q.repeat_interleave(n_rep, dim=2)
            k = k.repeat_interleave(n_rep, dim=2)

            beta = b.sigmoid()
            g = -a_log.float().exp() * F.softplus(a.float() + dt_bias.float())
            if seq_len == 1:
                core_out, new_rec = torch_recurrent_gated_delta_rule(q, k, v, g, beta, state.recurrent_states[lid])
            else:
                core_out, new_rec = torch_chunk_gated_delta_rule(q, k, v, g, beta, initial_state=state.recurrent_states[lid])
            state.recurrent_states[lid].copy_(new_rec)

            core_out = rms_norm_gated(
                core_out.reshape(-1, self.tc["linear_value_head_dim"]),
                g_norm_w,
                z.reshape(-1, self.tc["linear_value_head_dim"]),
                eps,
            ).reshape(bsz, seq_len, -1)
            attn_out = F.linear(core_out, out_proj)
            del conv_w, dt_bias, a_log, g_norm_w, out_proj, mixed_qkv, z, b, a, q, k, v, core_out
        else:
            q_w = self.streamer.get_tensor(f"{p}.self_attn.q_proj.weight", True).to(self.device)
            k_w = self.streamer.get_tensor(f"{p}.self_attn.k_proj.weight", True).to(self.device)
            v_w = self.streamer.get_tensor(f"{p}.self_attn.v_proj.weight", True).to(self.device)
            o_w = self.streamer.get_tensor(f"{p}.self_attn.o_proj.weight", True).to(self.device)
            qn_w = self.streamer.get_tensor(f"{p}.self_attn.q_norm.weight", True).to(self.device)
            kn_w = self.streamer.get_tensor(f"{p}.self_attn.k_norm.weight", True).to(self.device)

            n_heads = self.tc["num_attention_heads"]
            n_kv = self.tc["num_key_value_heads"]
            hd = self.tc["head_dim"]
            q_states, gate = torch.chunk(F.linear(h, q_w).view(bsz, seq_len, n_heads, hd * 2), 2, dim=-1)
            gate = gate.reshape(bsz, seq_len, -1)
            q_states = rms_norm_zero_centered(q_states, qn_w, eps).transpose(1, 2)
            k_states = rms_norm_zero_centered(F.linear(h, k_w).view(bsz, seq_len, n_kv, hd), kn_w, eps).transpose(1, 2)
            v_states = F.linear(h, v_w).view(bsz, seq_len, n_kv, hd).transpose(1, 2)

            cos, sin = self._backbone_rope(positions)
            q_states, k_states = apply_partial_rope_neox(q_states, k_states, cos, sin)
            if lid in state.backbone_kv:
                prev_k, prev_v = state.backbone_kv[lid]
                k_states = torch.cat([prev_k, k_states], dim=2)
                v_states = torch.cat([prev_v, v_states], dim=2)
            state.backbone_kv[lid] = (k_states, v_states)

            k_rep = k_states.repeat_interleave(n_heads // n_kv, dim=1)
            v_rep = v_states.repeat_interleave(n_heads // n_kv, dim=1)
            attn_out = F.scaled_dot_product_attention(q_states, k_rep, v_rep, is_causal=(seq_len > 1))
            attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1) * torch.sigmoid(gate)
            attn_out = F.linear(attn_out, o_w)
            del q_w, k_w, v_w, o_w, qn_w, kn_w, q_states, k_states, v_states, k_rep, v_rep, gate

        x = residual + attn_out
        del residual, attn_out

        # MoE FFN
        post_norm_w = self.streamer.get_tensor(f"{p}.post_attention_layernorm.weight", True).to(self.device)
        residual = x
        h_mlp = rms_norm_zero_centered(x, post_norm_w, eps).view(-1, self.tc["hidden_size"])
        del post_norm_w

        gate_w = self.streamer.get_tensor(f"{p}.mlp.gate.weight", True).to(self.device)
        router_probs = F.softmax(F.linear(h_mlp, gate_w).float(), dim=-1)
        top_w, top_idx = torch.topk(router_probs, self.tc["num_experts_per_tok"], dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(self.dtype)
        del gate_w, router_probs

        se_g_w = self.streamer.get_tensor(f"{p}.mlp.shared_expert.gate_proj.weight", True).to(self.device)
        se_u_w = self.streamer.get_tensor(f"{p}.mlp.shared_expert.up_proj.weight", True).to(self.device)
        se_d_w = self.streamer.get_tensor(f"{p}.mlp.shared_expert.down_proj.weight", True).to(self.device)
        se_gate_w = self.streamer.get_tensor(f"{p}.mlp.shared_expert_gate.weight", True).to(self.device)
        se_out = F.sigmoid(F.linear(h_mlp, se_gate_w)) * F.linear(
            F.silu(F.linear(h_mlp, se_g_w)) * F.linear(h_mlp, se_u_w), se_d_w
        )
        del se_g_w, se_u_w, se_d_w, se_gate_w

        # Stream ONLY hit experts one-by-one from SSD -> GPU -> dequantize -> compute -> free
        exp_acc = torch.zeros_like(h_mlp)
        expert_mask = F.one_hot(top_idx, num_classes=self.tc["num_experts"]).permute(2, 1, 0)
        hit_experts = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
        for eid in hit_experts:
            k_pos, tok_idx = torch.where(expert_mask[eid])
            cur_in = h_mlp[tok_idx]
            ep = f"{p}.mlp.experts.{eid}"
            wg = dequantize_fp8_blockwise(
                self.streamer.get_tensor(f"{ep}.gate_proj.weight").to(self.device),
                self.streamer.get_tensor(f"{ep}.gate_proj.weight_scale_inv").to(self.device),
            )
            wu = dequantize_fp8_blockwise(
                self.streamer.get_tensor(f"{ep}.up_proj.weight").to(self.device),
                self.streamer.get_tensor(f"{ep}.up_proj.weight_scale_inv").to(self.device),
            )
            wd = dequantize_fp8_blockwise(
                self.streamer.get_tensor(f"{ep}.down_proj.weight").to(self.device),
                self.streamer.get_tensor(f"{ep}.down_proj.weight_scale_inv").to(self.device),
            )
            cur_out = F.linear(F.silu(F.linear(cur_in, wg)) * F.linear(cur_in, wu), wd)
            cur_out = cur_out * top_w[tok_idx, k_pos, None]
            exp_acc.index_add_(0, tok_idx, cur_out.to(exp_acc.dtype))
            del wg, wu, wd, cur_out

        out = residual + (exp_acc + se_out).view_as(residual)
        return out

    @torch.no_grad()
    def _run_tower_layer(
        self,
        layer_idx: int,
        prefix: str,
        emb_key: str,
        hidden_states: torch.Tensor,
        code_ids: torch.Tensor,
        label_is_semantic: torch.Tensor,
        shared_input: torch.Tensor | None,
        positions: torch.Tensor,
        state: Drama3State,
    ) -> torch.Tensor:
        eps = float(self.ad["norm_eps"])
        n_head = int(self.ad["n_head"])
        n_kv = int(self.ad["n_local_heads"])
        hd = int(self.ad["head_dim"])
        q_w_dim = n_head * hd
        kv_w_dim = n_kv * hd
        seq_len = hidden_states.shape[0]

        tok_emb_w = self.streamer.get_tensor(f"{prefix}.{emb_key}", True).to(self.device)
        emb = torch.where(
            label_is_semantic.unsqueeze(-1),
            F.embedding(code_ids.clamp(0, tok_emb_w.shape[0] - 1), tok_emb_w),
            0.0,
        )
        del tok_emb_w
        if shared_input is not None:
            emb = emb + shared_input.to(emb.dtype)

        enorm_w = self.streamer.get_tensor(f"{prefix}.enorm.weight", True).to(self.device)
        hnorm_w = self.streamer.get_tensor(f"{prefix}.hnorm.weight", True).to(self.device)
        eh_w = self.streamer.get_tensor(f"{prefix}.eh_proj.weight", True).to(self.device)
        mixed = F.linear(
            torch.cat([rms_norm_zero_centered(emb, enorm_w, eps), rms_norm_zero_centered(hidden_states, hnorm_w, eps)], dim=-1),
            eh_w,
        )
        del enorm_w, hnorm_w, eh_w, emb

        in_norm_w = self.streamer.get_tensor(f"{prefix}.transformer_layer.attention_norm.weight", True).to(self.device)
        normed_in = rms_norm_zero_centered(mixed, in_norm_w, eps)
        del in_norm_w

        wqkv_w = self.streamer.get_tensor(f"{prefix}.transformer_layer.attention.wqkv.weight", True).to(self.device)
        wo_w = self.streamer.get_tensor(f"{prefix}.transformer_layer.attention.wo.weight", True).to(self.device)
        qn_w = self.streamer.get_tensor(f"{prefix}.transformer_layer.attention.q_norm.weight", True).to(self.device)
        kn_w = self.streamer.get_tensor(f"{prefix}.transformer_layer.attention.k_norm.weight", True).to(self.device)

        q, gate, k, v = F.linear(normed_in, wqkv_w).split([q_w_dim, q_w_dim, kv_w_dim, kv_w_dim], dim=-1)
        q = rms_norm_zero_centered(q.view(seq_len, n_head, hd), qn_w, eps)
        k = rms_norm_zero_centered(k.view(seq_len, n_kv, hd), kn_w, eps)
        v = v.view(seq_len, n_kv, hd)
        cos, sin = self._tower_rope(positions)
        q, k = apply_partial_rope_interleaved(q, k, cos, sin)

        q_b = q.transpose(0, 1).unsqueeze(0)
        k_b = k.transpose(0, 1).unsqueeze(0)
        v_b = v.transpose(0, 1).unsqueeze(0)
        if layer_idx in state.tower_kv:
            pk, pv = state.tower_kv[layer_idx]
            k_b = torch.cat([pk, k_b], dim=2)
            v_b = torch.cat([pv, v_b], dim=2)
        state.tower_kv[layer_idx] = (k_b, v_b)

        k_rep = k_b.repeat_interleave(n_head // n_kv, dim=1)
        v_rep = v_b.repeat_interleave(n_head // n_kv, dim=1)
        attended = F.scaled_dot_product_attention(q_b, k_rep, v_rep, is_causal=(seq_len > 1))
        attended = attended.squeeze(0).transpose(0, 1).reshape(seq_len, q_w_dim)
        attn_out = F.linear(attended * torch.sigmoid(gate), wo_w)
        del wqkv_w, wo_w, qn_w, kn_w, q, k, v, q_b, k_b, v_b, k_rep, v_rep, attended, gate, normed_in

        res1 = mixed + attn_out
        del mixed, attn_out
        ffn_norm_w = self.streamer.get_tensor(f"{prefix}.transformer_layer.ffn_norm.weight", True).to(self.device)
        ffn_in = rms_norm_zero_centered(res1, ffn_norm_w, eps)
        del ffn_norm_w

        w1 = self.streamer.get_tensor(f"{prefix}.transformer_layer.feed_forward.w1.weight", True).to(self.device)
        w2 = self.streamer.get_tensor(f"{prefix}.transformer_layer.feed_forward.w2.weight", True).to(self.device)
        w3 = self.streamer.get_tensor(f"{prefix}.transformer_layer.feed_forward.w3.weight", True).to(self.device)
        mlp_out = F.linear(F.silu(F.linear(ffn_in, w1)) * F.linear(ffn_in, w3), w2)
        del w1, w2, w3, ffn_in

        res2 = res1 + mlp_out
        del res1, mlp_out
        fin_norm_w = self.streamer.get_tensor(f"{prefix}.final_layernorm.weight", True).to(self.device)
        out = rms_norm_zero_centered(res2, fin_norm_w, eps)
        del fin_norm_w, res2
        return out

    @torch.no_grad()
    def forward_backbone(self, frames: torch.Tensor, positions: torch.Tensor, state: Drama3State) -> torch.Tensor:
        x = self._embed_backbone(frames).unsqueeze(0)  # [1, seq, hidden]
        for lid in range(self.tc["num_hidden_layers"]):
            x = self._run_backbone_layer(lid, x, positions, state)
        norm_w = self.streamer.get_tensor("model.language_model.norm.weight", True).to(self.device)
        x = rms_norm_zero_centered(x.squeeze(0), norm_w, float(self.tc["rms_norm_eps"]))
        del norm_w
        return x

    @torch.no_grad()
    def prefill_tower(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, input_frames: torch.Tensor, next_frames: torch.Tensor, state: Drama3State
    ) -> None:
        if hidden_states.shape[0] == 0:
            return
        label_is_sem = self._is_semantic(next_frames[:, 0])
        h = hidden_states
        sh_in = self._shared_input(input_frames)
        n_shared = int(self.ad["shared_enrichment_layers"])
        for i in range(n_shared):
            h = self._run_tower_layer(
                i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight",
                h, next_frames[:, 1], label_is_sem, sh_in if i == 0 else None, positions, state,
            )
        for r in range(self.num_codebooks - 1):
            h = self._run_tower_layer(
                n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight",
                h, next_frames[:, 1 + r], label_is_sem, None, positions, state,
            )

    @torch.no_grad()
    def decode_frame(
        self,
        hidden_state: torch.Tensor,
        position: torch.Tensor,
        input_frame: torch.Tensor,
        ras_window: torch.Tensor,
        state: Drama3State,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> torch.Tensor:
        logits = F.linear(hidden_state, self.lm_head_cand)
        first_draw = self.candidate_ids[sample_top_k_top_p(logits, temperature, top_k, top_p, keep_crossing=True)]
        ras_draw = self.candidate_ids[sample_top_k_top_p(logits, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, keep_crossing=True)]
        is_rep = (ras_window == first_draw.unsqueeze(-1)).any(dim=-1)
        is_sem = self._is_semantic(first_draw)
        main_tok = torch.where(is_rep & is_sem, ras_draw, first_draw)
        cb0 = (main_tok - self.semantic_start_id).clamp(0, self.codebook_size - 1)

        label_is_sem = self._is_semantic(main_tok)
        h = hidden_state
        sh_in = self._shared_input(input_frame)
        n_shared = int(self.ad["shared_enrichment_layers"])
        for i in range(n_shared):
            h = self._run_tower_layer(
                i, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding.weight",
                h, cb0, label_is_sem, sh_in if i == 0 else None, position, state,
            )
        codes = [cb0]
        cb_top_k = min(top_k, CODEBOOK_TOP_K) if top_k > 0 else CODEBOOK_TOP_K
        for r in range(self.num_codebooks - 1):
            h = self._run_tower_layer(
                n_shared + r, f"audio_decoder_mtp.layers.{r}", "codebook_embedding.weight",
                h, codes[-1], label_is_sem, None, position, state,
            )
            head_w = self.streamer.get_tensor(f"audio_decoder_mtp.heads.{r}.weight", True).to(self.device)
            cb_logits = F.linear(h, head_w)
            del head_w
            codes.append(sample_top_k_top_p(cb_logits, temperature, cb_top_k, top_p, keep_crossing=False))

        return torch.stack([main_tok, *codes], dim=-1)

    @torch.no_grad()
    def generate(
        self,
        text: str,
        output_wav: Path,
        max_new_frames: int = 200,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.9,
        ref_audio: Path | None = None,
        ref_text: str | None = None,
        monitor: MemoryMonitor | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        ref_codes = None
        if ref_audio is not None:
            if not ref_text:
                raise ValueError("--ref-text is required when --ref-audio is provided")
            ref_codes = self.encode_reference_audio(ref_audio)
        prompt_rows = self.build_prompt_rows(text, ref_codes, ref_text).to(self.device)
        n_prompt = prompt_rows.shape[0]
        state = Drama3State(self.config, self.device)
        torch.cuda.reset_peak_memory_stats(self.device)

        if monitor:
            monitor.check_safety("prefill_start")

        # 1. Prefill backbone on all prompt rows 0..N-1
        t_prefill = time.perf_counter()
        pos_all = torch.arange(n_prompt, dtype=torch.int64, device=self.device)
        h_all = self.forward_backbone(prompt_rows, pos_all, state)
        # Prefill tower on rows 0..N-2 (next_frames = prompt_rows[1:])
        self.prefill_tower(h_all[:-1], pos_all[:-1], prompt_rows[:-1], prompt_rows[1:], state)
        prefill_time = time.perf_counter() - t_prefill

        ras_window = torch.full((1, RAS_WINDOW_FRAMES), -1, dtype=torch.int64, device=self.device)
        cur_frame = self.decode_frame(
            h_all[-1:], pos_all[-1:], prompt_rows[-1:], ras_window, state, temperature, top_k, top_p
        )
        del h_all

        print(
            f"[prefill] prompt_rows={n_prompt} time={prefill_time:.2f}s "
            f"first_tok={int(cur_frame[0, 0].item())} "
            f"vram_peak={torch.cuda.max_memory_allocated(self.device)/1024**2:.1f} MiB",
            flush=True,
        )

        generated = []
        frame_times = []
        pos = n_prompt
        while len(generated) < max_new_frames:
            tok_id = int(cur_frame[0, 0].item())
            if tok_id == self.eos_token_id:
                print(f"[eos] Reached eos_token_id={self.eos_token_id} at frame {len(generated)}", flush=True)
                break
            generated.append(cur_frame[0].cpu())
            ras_window = torch.cat([ras_window[:, 1:], cur_frame[:, :1]], dim=1)
            t_step = time.perf_counter()
            p_t = torch.tensor([pos], dtype=torch.int64, device=self.device)
            h_t = self.forward_backbone(cur_frame, p_t, state)
            cur_frame = self.decode_frame(h_t, p_t, cur_frame, ras_window, state, temperature, top_k, top_p)
            torch.cuda.synchronize(self.device)
            dt_step = time.perf_counter() - t_step
            frame_times.append(dt_step)
            pos += 1
            if monitor:
                snap = monitor.check_safety(f"frame_{len(generated)}")
                if len(generated) == 1 or len(generated) % 5 == 0:
                    print(
                        f"[frame {len(generated):3d}/{max_new_frames}] tok={tok_id} "
                        f"cb0={int(cur_frame[0, 1].item())} dt={dt_step:.2f}s "
                        f"vram_peak={snap.gpu_max_allocated_mib:.1f} MiB "
                        f"ram_avail={snap.ram_available_mib:.0f} MiB",
                        flush=True,
                    )

        # Free backbone/tower caches & resident tensors before loading DAC vocoder
        peak_ar_vram_mib = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
        del state, self.lm_head_cand, self.codebook_embeddings
        self.streamer.close()
        gc.collect()
        torch.cuda.empty_cache()

        if not generated:
            raise RuntimeError("Drama 3 generated 0 audio frames (immediate EOS)")

        frames = torch.stack(generated, dim=0)  # [T, 11]
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        torch.save(frames, output_wav.with_suffix(".frames.pt"))
        codes = frames[:, 1:].T.unsqueeze(0).to(self.device)  # [1, 10, T]

        t_voc = time.perf_counter()
        codec, _, _ = load_drama3_codec(self.model_dir / "codec.pth", device=self.device)
        audio = codec.from_indices(codes)[0, 0].float().cpu().numpy()
        torch.cuda.synchronize(self.device)
        voc_time = time.perf_counter() - t_voc
        peak_total_vram_mib = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)

        sf.write(str(output_wav), audio, int(codec.sample_rate))

        total_time = time.perf_counter() - t0
        return {
            "prompt_rows": n_prompt,
            "generated_frames": len(generated),
            "audio_seconds": len(audio) / int(codec.sample_rate),
            "sample_rate": int(codec.sample_rate),
            "prefill_time_s": prefill_time,
            "mean_frame_time_s": sum(frame_times) / len(frame_times) if frame_times else 0.0,
            "vocoder_time_s": voc_time,
            "total_time_s": total_time,
            "total_ssd_bytes_read_gib": self.streamer.bytes_read / (1024 ** 3),
            "peak_ar_vram_mib": peak_ar_vram_mib,
            "peak_total_vram_mib": peak_total_vram_mib,
            "output_wav": str(output_wav),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("/home/kali/Desktop/Drama3-AirLLM/models/drama-3"))
    parser.add_argument("--text", type=str, default="Hello! This is Fish Audio Drama 3 running locally on an RTX 3050.")
    parser.add_argument("--out", type=Path, default=Path("/home/kali/Desktop/Drama3-AirLLM/experiments/inference_tests/drama3_out.wav"))
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--ram-cache-mb", type=int, default=3200)
    parser.add_argument("--ref-audio", type=Path, default=None)
    parser.add_argument("--ref-text", type=str, default=None)
    args = parser.parse_args()

    monitor = MemoryMonitor(min_available_ram_mib=600.0)
    engine = Drama3Engine(args.model_dir, ram_cache_mb=args.ram_cache_mb)
    stats = engine.generate(
        args.text,
        args.out,
        max_new_frames=args.max_frames,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        monitor=monitor,
    )
    stats["memory_summary"] = monitor.summary()
    print(json.dumps(stats, indent=2))
    Path("/home/kali/Desktop/Drama3-AirLLM/logs/inference_benchmark.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
