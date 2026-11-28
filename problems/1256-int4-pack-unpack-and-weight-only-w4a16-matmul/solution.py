import numpy as np

def pack_int4(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.uint8) & 0x0F

    if q.shape[-1] % 2:
        q = np.pad(
            q,
            [(0, 0)] * (q.ndim - 1) + [(0, 1)]
        )

    lo = q[..., 0::2]
    hi = q[..., 1::2]

    return (lo | (hi << 4)).astype(np.uint8)


def unpack_int4(packed: np.ndarray, n: int) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)

    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F

    # Interleave low and high nibbles
    unpacked = np.stack([lo, hi], axis=-1)

    # Preserve leading dimensions of packed
    unpacked = unpacked.reshape(
        *packed.shape[:-1],
        packed.shape[-1] * 2
    )

    # Keep original number of elements
    return unpacked[..., :n]


def w4a16_matmul(x, packed_w, scales, in_features: int):
    q = unpack_int4(packed_w, in_features)

    # Dequantize: W = scale * (q - 8)
    W = (q.astype(np.float64) - 8.0) * np.asarray(scales)[:, None]

    return np.asarray(x) @ W.T