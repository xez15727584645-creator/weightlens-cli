# WeightLens 模型权重检查工具

使用 Python 3.10 及以上版本的标准库，在 CPU 上读取 Safetensors 文件头或 JSON 张量签名。

在加载权重前检查参数名、形状和匹配元素数。遇到统一前缀时，先预览移除后的差异，保留原始检查结果。

## 试用不匹配的模型权重

    python weightlens.py examples/target.json examples/checkpoint.json

合成权重带有 DataParallel 前缀，分类头有 5 类，目标模型有 3 类。初始匹配 0/3 个键。预览移除 `module.` 前缀后，编码器恢复匹配，覆盖目标模型 2,243 个元素中的 2,048 个，分类头的两个张量仍有差异。即使建议的重命名可以解决所有差异，命令也会根据原始比较结果返回 1。

    python weightlens.py examples/target.json examples/target.json
    python -m unittest -v
    python -m pip install .
    weightlens target.json model.safetensors --json

## 从自己的 PyTorch 模型导出张量签名

    import json
    from pathlib import Path

    shapes = {k: list(v.shape) for k, v in model.state_dict().items()}
    Path("target.json").write_text(json.dumps(shapes), encoding="utf-8")

对于仅含张量的权重状态字典，可按相同方法导出签名。两个参数均可传入单个 `.safetensors` 文件，或将张量名映射到维度列表的 JSON 文件。工具跳过 pickle 反序列化，仅读取元数据。

## 持续集成中的退出码

| 退出码 | 含义 |
| --- | --- |
| 0 | 所有键名和形状完全匹配 |
| 1 | 张量缺失、多余或形状不匹配 |
| 2 | 输入或命令用法有误 |

JSON 顶层保留原始比较结果，`prefix_preview.after` 展示移除前缀后的预期结果。只有键名统一带有 `module.`、`model.` 或 `_orig_mod.` 前缀，且移除后匹配键数增加时，工具才会提出建议。混合前缀会按原名比较。

匹配元素数按状态字典条目统计，包含缓冲区，共享存储可能重复计数。检查仅读取文件头，无法验证偏移量、数据类型、文件完整性或模型行为。Safetensors 文件头上限为 64 MiB，暂不支持分片索引和 `.pt`、`.pth` 文件。

## 相关问题

- [PyTorch 论坛讨论普通模型与 DataParallel 的状态字典差异](https://discuss.pytorch.org/t/157574)
- [Stack Overflow 关于权重缺失和分类器维度变化的讨论](https://stackoverflow.com/questions/77959207/)

示例采用合成数据。工具在本地比较元数据，模型文件保留在本机。

## WeightRank · 批量筛选

    python weightrank.py examples/target.json examples/checkpoint.json examples/target.json

安装后可用 `weightrank` 传入相同参数。完全匹配的候选排在最前，其余依次按匹配元素数、匹配键数和路径排序。退出码 1 表示没有完全匹配的候选。排序仅使用原始名称。可用 `weightlens` 逐个检查候选并预览前缀变更。
