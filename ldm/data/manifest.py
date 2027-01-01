import ast
import os
from pathlib import Path

import pandas as pd


def performer(row):
    for key in ('singer_id', 'spk_id'):
        if pd.notna(row.get(key)) and str(row[key]).strip():
            return key, str(row[key]).strip()
    fields = str(row.get("item_name", "")).split("#")
    if len(fields) >= 4 and all(fields[:2]):
        return 'name', tuple(fields[:2])
    return None


def validate_references(frame, labels):
    if "mel_path" not in frame:
        return
    owners = {}
    for path, label in zip(frame["mel_path"], labels):
        if isinstance(path, str) and path:
            key = os.path.realpath(path)
            owners.setdefault(key, set()).add(label)
    for col in ("prompt_mel", "speech_prompt_mel", "speech_mel_path"):
        if col not in frame:
            continue
        for value, label in zip(frame[col], labels):
            if not isinstance(value, str) or not value.strip():
                continue
            paths = ast.literal_eval(value) if value.lstrip().startswith("[") else [value]
            if any(owners.get(os.path.realpath(path), {label}) != {label} for path in paths):
                raise ValueError(f"Cross-split {col}")


def load_manifest(directory, split):
    paths = sorted({path.resolve() for root in str(directory).split(',') if root.strip()
                    for path in Path(root.strip()).rglob('*.tsv')})
    if not paths:
        raise FileNotFoundError(directory)
    frame = pd.concat([pd.read_csv(path, sep='\t') for path in paths],
                      ignore_index=True)
    split = {'val': 'valid', 'validation': 'valid'}.get(split, split)
    if split not in ('train', 'valid', 'test'):
        raise ValueError(split)
    ids = frame.apply(performer, axis=1)
    if ids.notna().any() and (not ids.notna().all() or len({key for key, _ in ids}) != 1):
        raise ValueError("Incomplete performer identifiers")
    group = ids if ids.notna().all() else None
    if 'split' in frame:
        labels = frame['split'].astype(str).str.strip().str.lower().replace({'val': 'valid', 'validation': 'valid'})
        if not labels.isin(['train', 'valid', 'test']).all():
            raise ValueError("Invalid split label")
        if group is not None and labels.groupby(group).nunique().gt(1).any():
            raise ValueError("Shared performer across splits")
        for key in ('item_name', 'audio_path', 'mel_path'):
            if key in frame and labels.groupby(frame[key]).nunique().gt(1).any():
                raise ValueError(f"Shared {key} across splits")
        validate_references(frame, labels)
        return frame.loc[labels == split].reset_index(drop=True)
    if split == 'test':
        return frame
    if group is None:
        group = frame["item_name" if "item_name" in frame else "name"]
    if group.isna().any() or group.nunique() < 2:
        raise ValueError("Separate training and validation groups are required")
    counts = group.value_counts(sort=False)
    cutoff = min(300, max(1, len(frame) // 10))
    boundary = (counts.cumsum().iloc[:-1] - cutoff).abs().argmin() + 1
    valid = group.isin(counts.index[:boundary])
    if any(col in frame for col in ('prompt_mel', 'speech_prompt_mel', 'speech_mel_path')):
        validate_references(frame, valid)
    if split == 'train':
        train = frame.loc[~valid]
        if ids.isna().all() and len(frame) > 300:
            train = pd.concat([train.loc[train.index >= 300], train.loc[train.index < 300]])
        return train.reset_index(drop=True)
    for key in ('audio_path', 'mel_path'):
        if key in frame and frame.loc[valid, key].isin(frame.loc[~valid, key]).any():
            raise ValueError(f"Shared {key} across splits")
    return frame.loc[valid].reset_index(drop=True)
