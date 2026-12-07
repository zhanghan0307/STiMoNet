"""Input validation and configuration helpers."""
import json
from pathlib import Path
import numpy as np
import pandas as pd


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def read_indexed(path):
    path = Path(path)
    df = pd.read_csv(path, sep='\t' if path.suffix.lower() == '.tsv' else ',', index_col=0)
    df.index = df.index.astype(str).str.strip()
    df.columns = df.columns.astype(str).str.strip()
    if df.index.has_duplicates or df.columns.has_duplicates or df.empty:
        raise ValueError(f'Invalid or duplicate identifiers: {path}')
    return df


def numeric(df, name):
    a = df.apply(pd.to_numeric, errors='raise').to_numpy(dtype=np.float32)
    if not np.isfinite(a).all():
        raise ValueError(f'Non-finite values in {name}')
    return a


def aligned_square(path, ids, allow_positional=False):
    df = read_indexed(path)
    if set(df.index) == set(ids) and set(df.columns) == set(ids):
        return numeric(df.loc[ids, ids], str(path))
    if allow_positional and df.shape == (len(ids), len(ids)) and list(df.index) == list(map(str, range(len(ids)))) and list(df.columns) == list(map(str, range(len(ids)))):
        print(f'WARNING: using explicitly authorised positional cache: {path}')
        return numeric(df, str(path))
    raise ValueError(f'Matrix IDs do not match expression IDs: {path}. Convert positional matrices using the verified original spot order.')


def coordinates(path, ids):
    df = read_indexed(path)
    if set(ids) - set(df.index):
        raise ValueError('Coordinate table lacks expression spot IDs')
    if not {'x','y'}.issubset(df.columns):
        raise ValueError('Coordinate file must contain spot_id as first column and x,y columns')
    return numeric(df.loc[ids, ['x','y']], str(path))
