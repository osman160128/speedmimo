"""
GDQG key-bit quantization for Physical-Layer Key Generation (PKG).

One quantizer is used everywhere (KER, KGR and NIST randomness tests):
equal-probability Gaussian intervals + guard band + Gray mapping.

Each side fits N(mu, sigma^2) to its OWN channel coefficients, maps them
through the Gaussian CDF into 2**bits equal-probability intervals, and marks
features falling in the guard bands as discarded. This balances the bit
stream (mean bit value ~0.5), as in the KGNet paper.

For KER/KGR, guard-band positions discarded by either side are excluded from
the comparison, so Alice and Bob are compared only on mutually valid bits.
"""
import numpy as np
from scipy.special import ndtr

BITS_RE = 2        # bits per real/imag component (2 bits -> 4 levels)
DISCARD = 0.2      # fraction of features dropped by the guard band
DROPPED = 255      # sentinel marking a guard-band (discarded) bit position


def gray_encode(b):
    return b ^ (b >> 1)


def gdqg_key_matrix(x, bits, discard=DISCARD, ref=None, drop_guard=True):
    """GDQG quantization of complex CSI into key bits.

    x:   (N, A, K) complex CSI to quantize
    ref: optional (N, A, K) reference for the Gaussian fit; None = fit on x

    Returns:
      drop_guard=True  -> list of N variable-length uint8 bit arrays
      drop_guard=False -> (N, A*K*2*bits) uint8 array with DROPPED at
                          guard-band positions (used for KER/KGR alignment)
    """
    src = x if ref is None else ref
    n = int(np.prod(x.shape[:-2]))
    n_levels = 2 ** bits
    eps = discard / (2 * (n_levels - 1)) if n_levels > 1 else 0.0
    parts = []

    for is_real in (True, False):
        x_part = x.real if is_real else x.imag
        src_part = src.real if is_real else src.imag
        mu = src_part.mean(axis=(-2, -1), keepdims=True)
        sd = src_part.std(axis=(-2, -1), keepdims=True) + 1e-8

        u_src = ndtr((src_part - mu) / sd)
        valid = np.zeros(u_src.shape, dtype=bool)
        for k in range(n_levels):
            lo = 0.0 if k == 0 else k / n_levels + eps
            hi = 1.0 if k == n_levels - 1 else (k + 1) / n_levels - eps
            valid |= (u_src >= lo) & (u_src < hi)

        u_x = ndtr((x_part - mu) / sd)
        code = np.full(u_x.shape, -1, dtype=np.int64)
        for k in range(n_levels):
            lo = 0.0 if k == 0 else k / n_levels + eps
            hi = 1.0 if k == n_levels - 1 else (k + 1) / n_levels - eps
            code[(u_x >= lo) & (u_x < hi)] = k

        g = gray_encode(np.clip(code, 0, n_levels - 1))
        shifts = np.arange(bits - 1, -1, -1)
        bb = ((g[..., None] >> shifts) & 1).astype(np.uint8)
        bad = np.broadcast_to(~valid[..., None], bb.shape)
        bb = np.where(bad, DROPPED, bb).astype(np.uint8)
        parts.append(bb.reshape(n, -1))

    full = np.concatenate(parts, axis=-1)
    if drop_guard:
        return [k[k != DROPPED] for k in full]
    return full


def eqprob_key_matrix(x, bits=BITS_RE, discard=DISCARD, ref=None,
                      drop_guard=True, interleave_seed=2026):
    """Equal-probability adaptive quantization with symmetric guard bands.

    Unlike gdqg_key_matrix (which assumes Gaussian CSI via ndtr and puts
    guard bands of unequal width on tail vs. middle intervals), this fits
    adaptive quantiles of `ref` (or `x` if None) per user and per real/imag
    component. Every one of the 2**bits code intervals has equal probability
    (1/2**bits - discard/2**bits), so all codes are equiprobable conditioned
    on validity and Gray-coded bits have P(1) = 0.5 by construction.

    A public fixed permutation of bit positions decorrelates neighbouring
    subcarriers before guard-band positions are removed. Alice and Bob apply
    the same permutation, so key agreement is unchanged.
    """
    src = x if ref is None else ref
    n = int(np.prod(x.shape[:-2]))
    n_levels = 2 ** bits
    eps = discard / (2 * n_levels)
    parts = []

    for is_real in (True, False):
        x_part = x.real if is_real else x.imag
        src_part = src.real if is_real else src.imag
        src_flat = src_part.reshape(n, -1)
        x_flat = x_part.reshape(n, -1)

        # Interval k: [Q(k/2**bits + eps), Q((k+1)/2**bits - eps))
        qs_lo = (np.arange(n_levels) + eps) / n_levels
        qs_hi = (np.arange(1, n_levels + 1) - eps) / n_levels
        lower = np.quantile(src_flat, qs_lo, axis=1).T
        upper = np.quantile(src_flat, qs_hi, axis=1).T

        valid = np.zeros(x_flat.shape, dtype=bool)
        code = np.zeros(x_flat.shape, dtype=np.int64)
        for k in range(n_levels):
            m = (x_flat >= lower[:, k:k + 1]) & (x_flat < upper[:, k:k + 1])
            code[m] = k
            valid[m] = True

        g = gray_encode(code)
        shifts = np.arange(bits - 1, -1, -1)
        bb = ((g[..., None] >> shifts) & 1).astype(np.uint8)
        bad = np.broadcast_to(~valid[..., None], bb.shape)
        bb = np.where(bad, DROPPED, bb).astype(np.uint8)
        parts.append(bb.reshape(n, -1))

    full = np.concatenate(parts, axis=-1)
    if interleave_seed is not None:
        perm = np.random.default_rng(interleave_seed).permutation(full.shape[1])
        full = full[:, perm]
    if drop_guard:
        return [k[k != DROPPED] for k in full]
    return full


def key_error_rate(ka, kb):
    """Fraction of mismatching bits, ignoring guard-band positions."""
    if isinstance(ka, np.ndarray) and isinstance(kb, np.ndarray):
        ok = (ka != DROPPED) & (kb != DROPPED)
        return float((ka[ok] != kb[ok]).sum() / max(int(ok.sum()), 1))
    total = sum(len(a) for a in ka)
    mismatches = sum(int((a != b).sum()) for a, b in zip(ka, kb))
    return mismatches / max(total, 1)


def ker_kgr_per_frame(yhat, y, bits=BITS_RE):
    """KER and KGR(%) for every predicted frame, using GDQG quantization.

    yhat, y: (N, L, A, K) complex arrays (Alice's prediction / Bob's CSI).
    """
    ker, kgr = [], []
    for f in range(y.shape[1]):
        ka = gdqg_key_matrix(yhat[:, f], bits, drop_guard=False)
        kb = gdqg_key_matrix(y[:, f], bits, drop_guard=False)
        e = key_error_rate(ka, kb)
        ker.append(e)
        kgr.append((1.0 - e) * 100.0)
    return ker, kgr
