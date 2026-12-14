# WeightLens CLI

Check tensor names and shapes before loading a checkpoint. Python 3.10+, standard library only. Reads Safetensors headers or JSON signatures on CPU.

在加载权重前检查参数名、形状和匹配元素数。遇到统一前缀时，先预览移除后的差异，保留原始检查结果。

## Try a broken checkpoint

    python weightlens.py examples/target.json examples/checkpoint.json

The synthetic checkpoint has a DataParallel prefix and a five-class head. The target has three classes. Initially 0/3 keys match. Previewing removal of module. recovers the encoder (2,048 of 2,243 target elements), but both head tensors still differ. The command exits 1 even when a suggested rename would fix all keys.

    python weightlens.py examples/target.json examples/target.json
    python -m unittest -v
    python -m pip install .
    weightlens target.json model.safetensors --json

## Export a signature from your own PyTorch model

    import json
    from pathlib import Path

    shapes = {k: list(v.shape) for k, v in model.state_dict().items()}
    Path("target.json").write_text(json.dumps(shapes), encoding="utf-8")

Use the same export on a tensor-only state dictionary for the checkpoint side. Either argument accepts a single .safetensors file or JSON mapping tensor names to dimension lists. No pickle deserialization or weight rewriting.

## CI contract

| Exit | Meaning |
| --- | --- |
| 0 | Exact key and shape match |
| 1 | Missing, unexpected or differently shaped tensors |
| 2 | Invalid input or usage |

JSON output keeps the original comparison at the top level. An optional prefix_preview.after shows a hypothetical comparison. A suggestion requires a uniform module., model. or _orig_mod. prefix and an increase in matching keys. Mixed namespaces are left alone.

Matching elements count state entries, including buffers. Shared storage can be counted twice. Header checks skip tensor bytes and do not validate offsets, dtypes, file integrity or model behavior. Safetensors headers are capped at 64 MiB. Shard indexes and .pt/.pth files are unsupported.

## Motivation

- [PyTorch Forums: plain versus DataParallel state dictionaries](https://discuss.pytorch.org/t/157574)
- [Stack Overflow: missing weights and changed classifier dimensions](https://stackoverflow.com/questions/77959207/)

The examples are synthetic. The tool compares metadata locally without uploading model files.

## WeightRank · 批量筛选

    python weightrank.py examples/target.json examples/checkpoint.json examples/target.json

After installation use weightrank with the same arguments. Exact matches come first, followed by matching element count, matching key count and path. Exit 1 means no exact candidate. Ranking uses original names only. Inspect individual candidates with weightlens to preview prefix changes.
