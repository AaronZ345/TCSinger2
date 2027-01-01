import ast
import os


def prompt_paths(row, kind):
    declared = row.get("prompt_type")
    if kind == "speech":
        keys = ["speech_prompt_mel", "speech_mel_path"]
        if declared == "speech":
            keys.append("prompt_mel")
    elif kind == "singing" and declared != "speech":
        keys = ["prompt_mel"]
    else:
        raise ValueError(f"Invalid audio prompt: {kind}")
    for key in keys:
        value = row.get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        value = value.strip()
        paths = ast.literal_eval(value) if value.startswith("[") else [value]
        if not isinstance(paths, list) or not all(isinstance(p, str) and p.strip() for p in paths):
            raise ValueError(f"Invalid {key}")
        if not paths:
            continue
        target = row.get("mel_path")
        if isinstance(target, str) and target and any(os.path.realpath(p) == os.path.realpath(target) for p in paths):
            raise ValueError("Target cannot be used as its own prompt")
        return paths
    raise ValueError(f"Missing {kind} prompt")


def style_caption(row, kind):
    if kind != "text":
        return ""
    text = row.get("text_prompt")
    if isinstance(text, str) and text.strip():
        return text.strip()
    fields = []
    for key, label in (("singer", "A Singer"), ("language", "in Language"),
                       ("emotion", "with Emotion"), ("singing_method", "Singing Method"),
                       ("technique", "using Technique")):
        value = row.get(key)
        if isinstance(value, str) and value.strip() and value != "no":
            fields.append(f"{label}: {value}")
    return ", ".join(fields)
