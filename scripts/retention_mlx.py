"""Optional one-token MLX backend. The verifier never imports MLX."""
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path


def fingerprint(path: Path) -> str:
    buf = sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            buf.update(part)
    return buf.hexdigest()


def local(model_dir, manifest):
    """Create a scorer restricted to a local, known checkpoint."""
    if not model_dir.is_dir() or model_dir.is_symlink():
        raise ValueError("expected a local model directory")
    packages = {p: version(p) for p in manifest["packages"]}
    if packages != manifest["packages"]:
        raise ValueError(f"dependency mismatch: {packages}")
    found = {x.name for x in model_dir.glob("*.safetensors")}
    if found != {f for f in manifest["files"] if f.endswith(".safetensors")}:
        raise ValueError("unexpected model shards")
    for filename, expected in manifest["files"].items():
        if fingerprint(model_dir / filename) != expected:
            raise ValueError("checkpoint mismatch: " + filename)
    index = model_dir / "model.safetensors.index.json"
    if not index.is_file() or fingerprint(index) != manifest["index"]:
        raise ValueError("checkpoint index mismatch")

    import mlx.core as mx
    from mlx_lm import load

    model, tokenizer = load(str(model_dir.resolve()),
                            tokenizer_config={"local_files_only": True, "trust_remote_code": False})

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def score(request):
        messages = [
            {"role": "system", "content": request["system"]},
            {"role": "user", "content": request["text"]},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
        if not prompt.endswith("<think>\n\n</think>\n\n"):
            raise ValueError("unexpected reasoning prefix")
        labels = [encode(c) for c in request["labels"]]
        allowed = [a[0] for a in labels if len(a) == 1]
        if len(set(allowed)) != len(labels):
            raise ValueError("expected distinct, single-token labels")
        tokens = encode(prompt)
        logits = model(mx.array([tokens]))[0, -1]
        scores = logits[mx.array(allowed)].astype(mx.float32)
        best = mx.argmax(logits)
        mx.eval(scores, best)
        return {
            "scores": scores.tolist(), "inMenu": int(best.item()) in allowed,
            "tokens": len(tokens), "rendered": sha256(prompt.encode()).hexdigest(),
        }

    return score
