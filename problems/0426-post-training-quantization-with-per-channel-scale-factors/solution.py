import numpy as np

def per_channel_quantize(weight: np.ndarray, bits: int = 8) -> tuple:
    """
    Perform symmetric per-channel post-training quantization.

    Args:
        weight: Weight matrix of shape (out_channels, in_features)
        bits: Target bit-width for quantization (default: 8)

    Returns:
        Tuple of (quantized_weights, scale_factors, dequantized_weights)
        - quantized_weights: int array of shape (out_channels, in_features)
        - scale_factors: float array of shape (out_channels,)
        - dequantized_weights: float array of shape (out_channels, in_features)
    """
    maxx_int = (1<<(bits - 1)) - 1
    abs_max = np.max(np.abs(weight), axis=-1, keepdims=True)
    scale = np.where(abs_max == 0, 1.0, abs_max / maxx_int)
    x_scaled = weight / scale
    quantized = np.clip(np.round(x_scaled), -maxx_int, maxx_int).astype(np.int8)
    dequant = quantized * scale
    return quantized, scale.squeeze(-1), dequant
