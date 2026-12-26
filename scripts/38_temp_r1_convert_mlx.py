"""Plug-in experiment on Temp-R1 (results/prereg_plugin_strong_system.md): the released checkpoint in MLX 4-bit.

Does what `mlx_lm.convert -q --q-bits 4 --q-group-size 64` does, with the same functions of mlx-lm (lazy load,
quantize_model, save), but evaluates the quantised weights one transformer block at a time before saving. The stock
tool evaluates the whole model in one call when it writes the single output shard; with a 32 GB float32 source on a
16 GB machine that is avoided here. The saved weights are the ones the stock tool would write.

Run with the MLX environment (the checkpoint is data: -I, and no code of the snapshot is imported):
  .venv-mlx/bin/python -I scripts/38_temp_r1_convert_mlx.py --src <snapshot dir> --dst cache/temp_r1/mlx_4bit
"""
import argparse
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group_size", type=int, default=64)
    args = ap.parse_args()
    import mlx.core as mx
    from mlx_lm.utils import load, quantize_model, save
    dst = Path(args.dst)
    if dst.exists():
        sys.exit(f"{dst} exists")
    t0 = time.time()
    model, tokenizer, config = load(args.src, return_config=True, lazy=True)
    model, config = quantize_model(model, config, args.group_size, args.bits, mode="affine")
    layers = model.model.layers
    for i, layer in enumerate(layers):
        mx.eval(layer.parameters())
        mx.clear_cache()
        print(f"block {i + 1}/{len(layers)} {time.time() - t0:.0f}s active {mx.get_active_memory() / 2**30:.2f} GB "
              f"peak {mx.get_peak_memory() / 2**30:.2f} GB", flush=True)
    mx.eval(model.parameters())
    mx.clear_cache()
    print(f"all parameters evaluated {time.time() - t0:.0f}s peak {mx.get_peak_memory() / 2**30:.2f} GB", flush=True)
    save(dst, args.src, model, tokenizer, config)
    print(f"saved {dst} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
