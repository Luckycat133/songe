"""Official fuse/convert CLIs inside songe.memory's owned process group.

A LoRA fused back into a 4-bit base is re-quantized onto a coarse grid; the
rounding noise (KL ~1e-2 on Qwen3.5-0.8B) is ten times the learned change
(~1e-3), so the update would be lost. Below 8 bits, each adapted layer is
fused at full precision and stored at 8 bits (noise ~1e-3, the bf16 floor),
one layer at a time; untouched layers keep the base's own quantization.
"""

import sys

from ..schedule import probe

PRESERVING_BITS = 8
# Gigabytes of fused weights evaluated and written at a time.
SHARD_GB = 1


def report(progress, fraction):
    if progress:
        import json
        import os
        from pathlib import Path

        path = Path(progress)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps({"fraction": round(fraction, 3)}))
        os.replace(temporary, path)


def high_precision_fuse(model_path, adapter_path, save_path, progress=None):
    """True when done here; False leaves the base's precision to mlx_lm.fuse."""
    from pathlib import Path

    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_unflatten
    from mlx_lm.utils import load, save

    model, tokenizer, config = load(
        model_path, adapter_path=adapter_path, return_config=True
    )
    quantization = dict(config.get("quantization") or {})
    bits = quantization.get("bits")
    if not isinstance(bits, int) or bits >= PRESERVING_BITS:
        return False
    group = quantization.get("group_size", 64)
    fused = []
    adapted = [(n, m) for n, m in model.named_modules() if hasattr(m, "fuse")]
    for index, (name, module) in enumerate(adapted):
        # Merging is most of the time; saving is the last tenth.
        report(progress, 0.9 * index / max(1, len(adapted)))
        base = getattr(module, "linear", getattr(module, "embedding", None))
        base_bits = getattr(base, "bits", None)
        if not isinstance(base_bits, int):
            # Unquantized layers in a quantized base (e.g. MoE routers or narrow
            # projections) stay unquantized; quantizing them can fail divisibility
            # or degrade precision-sensitive gates.
            layer = module.fuse(dequantize=True)
        elif base_bits >= PRESERVING_BITS:
            layer = module.fuse(dequantize=False)
        else:
            layer_group = getattr(base, "group_size", group)
            merged = module.fuse(dequantize=True)
            if hasattr(merged, "to_quantized"):
                layer = merged.to_quantized(
                    group_size=layer_group, bits=PRESERVING_BITS, mode="affine"
                )
            elif isinstance(merged, nn.Embedding):
                layer = nn.QuantizedEmbedding.from_embedding(
                    merged, group_size=layer_group, bits=PRESERVING_BITS, mode="affine"
                )
            else:
                layer = nn.QuantizedLinear.from_linear(
                    merged, group_size=layer_group, bits=PRESERVING_BITS, mode="affine"
                )
            quantization[name] = {"group_size": layer_group, "bits": PRESERVING_BITS} | (
                {"mode": "affine"} if "mode" in quantization else {}
            )
        mx.eval(layer.parameters())
        fused.append((name, layer))
    if fused:
        model.update_modules(tree_unflatten(fused))
    config["quantization"] = quantization
    if "quantization_config" in config:
        config["quantization_config"] = quantization
    report(progress, 0.9)
    save(Path(save_path), model_path, model, tokenizer, config, donate_model=False)
    report(progress, 1.0)
    return True


def dense_fuse(model_path, adapter_path, save_path):
    """mlx_lm.fuse --dequantize, a shard at a time.

    mlx_lm's fuse reads the whole base, then keeps the fused model until its
    last 5 GB shard is written (for its own --export-gguf). Read lazily and
    let go as each 1 GB shard is saved, the same files need far less: a 4B
    with a rank-64 adapter, 4.1 GB at peak against 11.0 GB, while the Deep
    Dream that is exporting still holds its own copy of the model."""
    import functools
    from pathlib import Path

    import mlx_lm.utils as utils
    from mlx.utils import tree_unflatten

    model, tokenizer, config = utils.load(
        model_path, adapter_path=adapter_path, return_config=True, lazy=True
    )
    fused = [
        (n, m.fuse(dequantize=True))
        for n, m in model.named_modules()
        if hasattr(m, "fuse")
    ]
    if fused:
        model.update_modules(tree_unflatten(fused))
    model = utils.dequantize_model(model)
    config.pop("quantization", None)
    config.pop("quantization_config", None)
    shards = utils.make_shards
    utils.make_shards = functools.partial(shards, max_file_size_gb=SHARD_GB)
    try:
        utils.save(
            Path(save_path), model_path, model, tokenizer, config, donate_model=True
        )
    finally:
        utils.make_shards = shards


def main():
    hardware = probe()
    if not hardware.available or hardware.pressure == "critical":
        raise RuntimeError("Fusing requires measurable noncritical memory pressure")
    import mlx.core as mx
    from mlx_lm.fuse import main as operation

    # Allocation ceilings are advisory. The parent guard remains authoritative.
    mx.set_memory_limit(int(hardware.free_gb * 1e9))
    argv = sys.argv[1:]
    progress = None
    if "--songe-progress" in argv:
        at = argv.index("--songe-progress")
        progress = argv[at + 1]
        del argv[at : at + 2]
        sys.argv[1:] = argv
    value = {
        flag: argv[argv.index(flag) + 1]
        for flag in ("--model", "--adapter-path", "--save-path")
        if flag in argv
    }
    if "--dequantize" not in argv:
        if len(value) == 3 and high_precision_fuse(
            value["--model"], value["--adapter-path"], value["--save-path"], progress
        ):
            return
    elif len(value) == 3 and len(argv) == 7:  # A GGUF export's dense merge.
        dense_fuse(value["--model"], value["--adapter-path"], value["--save-path"])
        return
    operation()


if __name__ == "__main__":
    from songe.telemetry import diagnostic_main

    diagnostic_main(main)
