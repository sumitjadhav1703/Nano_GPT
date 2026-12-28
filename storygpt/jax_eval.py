"""Validation loss of MaxText weights in plain JAX, source by source, on the TPU machine that has no torch.

`forward` rewrites MaxText's Qwen3 decoder from its source (models/qwen3.py, layers/attentions.py, attention_op.py,
embeddings.py, normalizations.py, read on 24 December 2026). It reads weights in MaxText's scanned layout, with the
layer axis at `param_scan_axis` 1, and restarts positions at each packed document, as MaxText's packing does.
tests/test_v3_maxtext.py checks it against StoryGPT. `shape` is a dict as in cloud/maxtext_run.py SHAPES.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .tokenizer import END, PAD


def forward(params, shape, tokens, segments):
    """Logits of MaxText's scanned Qwen3 decoder for packed rows; `segments` numbers the documents of each row."""
    params = jax.tree.map(jnp.asarray, params)["params"]
    layers, heads, kv_heads = shape["layers"], shape["heads"], shape["kv_heads"]
    eps, theta, h = shape.get("norm_eps", 1e-6), shape.get("rope_theta", 100000.0), shape["width"] // heads
    groups = heads // kv_heads

    def norm(x, scale):  # normalizations.RMSNorm
        x = x.astype(jnp.float32)
        return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + eps) * scale

    def rope(x, position):  # embeddings.RotaryEmbedding with rope_min_timescale 1
        timescale = theta ** (2 * jnp.arange(h // 2) / h)
        angle = position[:, :, None, None] / timescale
        x1, x2 = jnp.split(x, 2, -1)
        return jnp.concatenate([x1 * jnp.cos(angle) - x2 * jnp.sin(angle), x2 * jnp.cos(angle) + x1 * jnp.sin(angle)], -1)

    batch, length = tokens.shape
    # Packed MaxText rows count positions from 0 in every document.
    starts = jnp.concatenate([jnp.ones((batch, 1), bool), segments[:, 1:] != segments[:, :-1]], 1)
    index = jnp.broadcast_to(jnp.arange(length), (batch, length))
    positions = index - jax.lax.cummax(jnp.where(starts, index, 0), axis=1)
    causal = jnp.tril(jnp.ones((length, length), bool))
    mask = (segments[:, :, None] == segments[:, None, :]) & causal  # attention_op.generate_attention_mask

    x = params["token_embedder"]["embedding"][tokens]
    for i in range(layers):
        layer = jax.tree.map(lambda w: jax.lax.index_in_dim(w, i, axis=1 if w.ndim > 1 else 0, keepdims=False),
                             params["decoder"]["layers"])
        attention = layer["self_attention"]
        y = norm(x, layer["pre_self_attention_layer_norm"]["scale"])
        q = jnp.einsum("btd,dnh->btnh", y, attention["query"]["kernel"])
        k = jnp.einsum("btd,dkh->btkh", y, attention["key"]["kernel"])
        v = jnp.einsum("btd,dkh->btkh", y, attention["value"]["kernel"])
        q = rope(norm(q, attention["query_norm"]["scale"]), positions) * h ** -0.5  # query_pre_attn_scalar
        k = rope(norm(k, attention["key_norm"]["scale"]), positions)
        q = q.reshape(batch, length, kv_heads, groups, h)  # query head n uses key head n // groups
        scores = jnp.einsum("btkgh,bskh->bkgts", q, k)
        scores = jnp.where(mask[:, None, None], scores, -1e30)
        y = jnp.einsum("bkgts,bskh->btkgh", jax.nn.softmax(scores, -1), v).reshape(batch, length, heads, h)
        x = x + jnp.einsum("btnh,nhd->btd", y, attention["out"]["kernel"])
        y = norm(x, layer["post_self_attention_layer_norm"]["scale"])
        mlp = layer["mlp"]
        y = jax.nn.silu(y @ mlp["wi_0"]["kernel"]) * (y @ mlp["wi_1"]["kernel"])
        x = x + y @ mlp["wo"]["kernel"]
    x = norm(x, params["decoder"]["decoder_norm"]["scale"])
    # Tied: logits_via_embedding without normalize_embedding_logits. Untied: the logits_dense head.
    if "logits_dense" in params["decoder"]:
        return x @ params["decoder"]["logits_dense"]["kernel"]
    return x @ params["token_embedder"]["embedding"].T


def summed(params, shape, rows):
    """Summed cross entropy and target count of corpus rows, as storygpt.model.summed_loss with documents."""
    inputs, targets = rows[:, :-1], rows[:, 1:]
    ends = (inputs == END).astype(jnp.int32)
    logits = forward(params, shape, inputs, jnp.cumsum(ends, 1) - ends).astype(jnp.float32)
    losses = -jnp.take_along_axis(jax.nn.log_softmax(logits), targets[..., None], -1)[..., 0]
    counted = targets != PAD
    return jnp.where(counted, losses, 0).sum(), counted.sum()


def source_losses(params, shape, sources, batch=8):
    """Nats per token of each source's rows ({name: uint16 rows}) and their mean, like storygpt.train.evaluate."""
    params = jax.device_put(params)
    step = jax.jit(lambda weights, rows: summed(weights, shape, rows))
    result = {}
    for name, rows in sources.items():
        loss, count = 0.0, 0
        for start in range(0, len(rows), batch):
            part = np.zeros((batch, rows.shape[1]), np.int32)  # all-PAD rows keep one compiled shape
            part[:len(rows[start:start + batch])] = rows[start:start + batch]
            part_loss, part_count = step(params, part)
            loss, count = loss + float(part_loss), count + int(part_count)
        result[name] = loss / count
    result["mean_loss"] = sum(result[name] for name in sources) / len(sources)
    return result


def model_params(tree):
    """The {"params": {"decoder": ..., "token_embedder": ...}} weights inside a restored MaxText train state, found
    through "params" keys only: the optimizer moments hold trees of the same shape."""
    node = tree
    while isinstance(node, dict) and "params" in node:
        if isinstance(node["params"], dict) and "token_embedder" in node["params"]:
            return node
        node = node["params"]
    raise ValueError("No token_embedder weights under the params keys of this checkpoint")


def restore(step_folder):
    """Restore a MaxText checkpoint step folder (checkpoints/<step>, holding items/) as numpy weights."""
    import orbax.checkpoint as ocp
    path = Path(step_folder) / "items"
    checkpointer = ocp.PyTreeCheckpointer()
    metadata = checkpointer.metadata(path)
    tree = getattr(metadata, "tree", metadata)
    arguments = jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), tree)
    return model_params(checkpointer.restore(path, restore_args=arguments))


def main():
    """python -m storygpt.jax_eval STEP_FOLDER CORPUS_FOLDER SHAPE_JSON prints the per-source losses of the corpus
    validation files as one JSON line."""
    import json
    import sys
    step, corpus, shape = sys.argv[1:]
    jax.config.update("jax_default_matmul_precision", "highest")
    folder = Path(corpus)
    manifest = json.loads((folder / "manifest.json").read_text())
    sources = {name.removeprefix("val-").removesuffix(".bin"):
               np.memmap(folder / name, dtype="<u2", mode="r").reshape(-1, manifest["row"])
               for name in sorted(manifest["validation"])}
    print(json.dumps(source_losses(restore(step), json.loads(shape), sources)))


if __name__ == "__main__":
    main()
