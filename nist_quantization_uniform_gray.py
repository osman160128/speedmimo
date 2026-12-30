"""
ARCHIVE (inactive): the previous uniform+Gray key-bit quantization.

Kept for future use as requested. The active quantizer everywhere is now
GDQG in keybits.py (gdqg_key_matrix). This file is self-contained and does
not depend on the removed channel_to_keybits() function.

To use it, replace the key-generation call in test_randomness_transformer.py
with generate_key_bits_uniform_gray(...), passing Bob's DL channel.
"""
import numpy as np


BITS_RE = 2


def gray_encode(b):
    return b ^ (b >> 1)


def quantize_features(h, bits, lo, hi):
    levels = 2 ** bits
    q = np.clip(((h - lo) / (hi - lo) * levels).astype(np.int64),
                0, levels - 1)
    g = gray_encode(q)
    out = np.zeros(h.shape + (bits,), dtype=np.uint8)
    for b in range(bits):
        out[..., b] = (g >> (bits - 1 - b)) & 1
    return out


def channel_to_keybits(h_cplx, bits, lo, hi):
    lead = h_cplx.shape[:-2]
    A, K = h_cplx.shape[-2:]
    br = quantize_features(h_cplx.real, bits, lo, hi).reshape(*lead, A * K * bits)
    bi = quantize_features(h_cplx.imag, bits, lo, hi).reshape(*lead, A * K * bits)
    return np.concatenate([br, bi], axis=-1)


def uniform_gray_key_matrix(pred, bob, bits):
    """Uniform over [lo, hi] + Gray mapping; lo/hi from Bob's clean DL."""
    lo = np.minimum(bob.real.min(axis=(1, 2)),
                    bob.imag.min(axis=(1, 2)))[:, None, None]
    hi = np.maximum(bob.real.max(axis=(1, 2)),
                    bob.imag.max(axis=(1, 2)))[:, None, None]
    return channel_to_keybits(pred, bits, lo, hi)  # (N, A*K*2*bits)


def generate_key_bits_uniform_gray(model, ul, bob, bits, predict_dl, batch=256):
    pred = predict_dl(model, ul, batch=batch)       # (N, L, A, K)
    keys = uniform_gray_key_matrix(pred[:, 0], bob[:, 0], bits)
    return keys.T.reshape(-1)                      # interleave across users
