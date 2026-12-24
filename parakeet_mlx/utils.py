import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from dacite import from_dict
from huggingface_hub import hf_hub_download
from mlx.utils import tree_flatten, tree_unflatten

from parakeet_mlx.parakeet import (
    BaseParakeet,
    ParakeetCTC,
    ParakeetCTCArgs,
    ParakeetRNNT,
    ParakeetRNNTArgs,
    ParakeetTDT,
    ParakeetTDTArgs,
    ParakeetTDTCTC,
    ParakeetTDTCTCArgs,
)


def from_config(config: dict) -> BaseParakeet:
    """Loads model from config (randomized weight)"""
    if (
        config.get("target")
        == "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel"
        and config.get("model_defaults", {}).get("tdt_durations") is not None
    ):
        cfg = from_dict(ParakeetTDTArgs, config)
        model = ParakeetTDT(cfg)
    elif (
        config.get("target")
        == "nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models.EncDecHybridRNNTCTCBPEModel"
        and config.get("model_defaults", {}).get("tdt_durations") is not None
    ):
        cfg = from_dict(ParakeetTDTCTCArgs, config)
        model = ParakeetTDTCTC(cfg)
    elif (
        config.get("target")
        == "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel"
        and config.get("model_defaults", {}).get("tdt_durations") is None
    ):
        cfg = from_dict(ParakeetRNNTArgs, config)
        model = ParakeetRNNT(cfg)
    elif (
        config.get("target")
        == "nemo.collections.asr.models.ctc_bpe_models.EncDecCTCModelBPE"
    ):
        cfg = from_dict(ParakeetCTCArgs, config)
        model = ParakeetCTC(cfg)
    else:
        raise ValueError("Model is not supported yet!")

    model.eval()  # prevents layernorm not computing correctly on inference!

    return model


def from_pretrained(
    hf_id_or_path: str,
    *,
    dtype: mx.Dtype = mx.bfloat16,
    cache_dir: str | Path | None = None,
) -> BaseParakeet:
    """Loads model from Hugging Face or local directory"""
    local = Path(hf_id_or_path)
    if local.is_dir():
        config_path = local / "config.json"
        weight = str(local / "model.safetensors")
    else:
        config_path = hf_hub_download(hf_id_or_path, "config.json", cache_dir=cache_dir)
        weight = hf_hub_download(
            hf_id_or_path, "model.safetensors", cache_dir=cache_dir
        )

    with open(config_path, "r") as f:
        config = json.load(f)

    model = from_config(config)

    quantization = config.get("quantization")
    if quantization is not None:
        # some models only quantize the encoder, so follow what the weights have
        weights: dict = mx.load(weight)  # type: ignore
        nn.quantize(
            model,
            group_size=quantization["group_size"],
            bits=quantization["bits"],
            class_predicate=lambda path, _: f"{path}.scales" in weights,
        )

    model.load_weights(weight)

    # cast dtype (quantized weights are packed integers, leave them as is)
    curr_weights = dict(tree_flatten(model.parameters()))
    curr_weights = [
        (k, v.astype(dtype) if mx.issubdtype(v.dtype, mx.floating) else v)
        for k, v in curr_weights.items()
    ]
    model.update(tree_unflatten(curr_weights))

    return model
