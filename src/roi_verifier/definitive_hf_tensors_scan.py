#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
definitive_hf_safetensors_scan.py

Download one or more Hugging Face model snapshots (only .safetensors + metadata),
stream tensors without loading a framework, compute per-tensor stats and spectral
proxies in JAX, summarize width/depth, and export CSV/JSON reports.

Usage:
  python definitive_hf_safetensors_scan.py \
      --repos meta-llama/Llama-3.1-8B google/bert-base-uncased \
      --out_dir runs/scan_001 \
      --include "*.safetensors" "config.json" "*.json" \
      --max_tensors_per_file 999999 \
      --power_iters 12 \
      --num_workers 4
"""

from __future__ import annotations
import argparse, json, os, re, sys, math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import jax
import jax.numpy as jnp
from huggingface_hub import snapshot_download
from safetensors.numpy import load_file as st_load_file


# -------------------------
# Configuration
# -------------------------

@dataclass
class ScanConfig:
    repos: List[str]
    out_dir: str = "runs/scan"
    revision: Optional[str] = None
    include: Tuple[str, ...] = ("*.safetensors", "config.json", "*.json")
    exclude: Tuple[str, ...] = ()
    local_dir_use_symlinks: bool = False
    power_iters: int = 12
    max_tensors_per_file: int = 1_000_000  # safety valve
    mat_min_side: int = 2                  # min dimension to attempt spectral proxy
    num_workers: int = 0                   # 0 = single process
    # Optional hazard proxy knobs (lightweight, no guarantees—treat as a placeholder)
    hazard_eps: float = 1e-2
    hazard_sigma_proxy: float = 1.0
    seed: int = 0


# -------------------------
# Download
# -------------------------

def fetch_safetensors_snapshot(repo_id: str, cfg: ScanConfig) -> Path:
    """Download a model snapshot (only selected patterns) and return local path."""
    path = snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        revision=cfg.revision,
        allow_patterns=list(cfg.include),
        ignore_patterns=list(cfg.exclude),
        local_dir=cfg.out_dir,  # use out_dir as root; HF Hub appends repo hash
        local_dir_use_symlinks=cfg.local_dir_use_symlinks,
    )
    return Path(path)


# -------------------------
# Streaming tensor loader
# -------------------------

def iter_safetensor_tensors(st_path: Path, max_tensors: int) -> Iterator[Tuple[str, np.ndarray]]:
    """
    Yield (tensor_name, np.ndarray) from one .safetensors file.
    Uses safetensors.numpy.load_file which memory-maps / streams per key.
    """
    try:
        tensors: Dict[str, np.ndarray] = st_load_file(str(st_path))
    except Exception as e:
        print(f"[WARN] Failed to open {st_path}: {e}", file=sys.stderr)
        return
    count = 0
    for k, arr in tensors.items():
        yield k, arr  # arr is np.ndarray (no framework deps)
        count += 1
        if count >= max_tensors:
            break


# -------------------------
# Statistics & Proxies
# -------------------------

def _power_iter_top_sv(x: jnp.ndarray, iters: int) -> float:
    """
    Cheap top singular value estimate via power iteration on X^T X.
    Works for 2D matrices; returns float.
    """
    m, n = x.shape
    # start with random unit vector in R^n
    key = jax.random.PRNGKey(0)
    v = jax.random.normal(key, (n,))
    v = v / (jnp.linalg.norm(v) + 1e-12)

    def body(_, vcur):
        # v <- normalize( (X^T X) v )
        vnext = x.T @ (x @ vcur)
        vnext = vnext / (jnp.linalg.norm(vnext) + 1e-12)
        return vnext

    v = jax.lax.fori_loop(0, iters, lambda _, vv: body(_, vv), v)
    top_sv = jnp.linalg.norm(x @ v)
    return float(top_sv)


def tensor_stats(name: str,
                 arr_np: np.ndarray,
                 cfg: ScanConfig) -> Dict[str, object]:
    """
    Compute light statistics and, if 2D matrix-like, a spectral proxy.
    """
    x = jnp.asarray(arr_np)
    shape = tuple(int(s) for s in x.shape)
    size = int(np.prod(shape)) if shape else 1

    out: Dict[str, object] = {
        "param_name": name,
        "ndim": int(x.ndim),
        "shape": str(shape),
        "size": int(size),
        "mean": float(jnp.mean(x)) if size > 0 else 0.0,
        "std": float(jnp.std(x)) if size > 0 else 0.0,
        "l2_norm": float(jnp.linalg.norm(x.reshape(-1))) if size > 0 else 0.0,
        "max_abs": float(jnp.max(jnp.abs(x))) if size > 0 else 0.0,
        "sv_max_est": None,
    }

    if x.ndim == 2 and min(shape) >= cfg.mat_min_side:
        try:
            sv = _power_iter_top_sv(x, cfg.power_iters)
            out["sv_max_est"] = float(sv)
        except Exception as e:
            out["sv_max_est"] = None
            out["sv_error"] = str(e)

    return out


# -------------------------
# Heuristics: width/depth from names
# -------------------------

_LAYER_PATTERNS = [
    ("attn", re.compile(r"(attn|attention|self_attn|self\.attention)", re.I)),
    ("mlp",  re.compile(r"(mlp|ff|feedforward|intermediate)", re.I)),
    ("proj", re.compile(r"(proj|projection|out_proj|dense)", re.I)),
    ("qkv",  re.compile(r"(q_proj|k_proj|v_proj|qkv)", re.I)),
]

def infer_block_index(name: str) -> Optional[int]:
    """
    Heuristic: try to parse a block/layer index from parameter names.
    Handles common patterns like 'layers.12.attn...', 'encoder.layer.5...' etc.
    """
    # Try dot-separated digits
    m = re.search(r"(?:layers|layer|block|encoder\.layer)\.(\d+)", name)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            pass
    # Fallback: any number surrounded by dots
    m = re.search(r"\.(\d+)\.", name)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            pass
    return None


def infer_role(name: str) -> str:
    for label, pat in _LAYER_PATTERNS:
        if pat.search(name):
            return label
    return "other"


def summarize_model(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """
    Aggregate per-tensor rows into model-level summary:
    - approximate depth = number of distinct block indices seen
    - width proxies = max/median of second dim of 2D weights per role
    """
    # Depth proxy
    blocks = set()
    for r in rows:
        idx = infer_block_index(str(r["param_name"]))
        if idx is not None:
            blocks.add(idx)
    depth = (max(blocks) + 1) if blocks else None

    # Width proxies
    def width_of(shape_str: str) -> Optional[int]:
        try:
            shape = eval(shape_str)  # shapes were stored as str(tuple)
            if isinstance(shape, tuple) and len(shape) == 2:
                # common convention: (out_features, in_features)
                return int(shape[0])
        except Exception:
            pass
        return None

    widths_by_role: Dict[str, List[int]] = {}
    for r in rows:
        w = width_of(str(r["shape"]))
        if w is None:
            continue
        role = infer_role(str(r["param_name"]))
        widths_by_role.setdefault(role, []).append(w)

    def agg(wlist: List[int]) -> Dict[str, Optional[float]]:
        if not wlist:
            return {"min": None, "median": None, "max": None}
        arr = np.array(wlist)
        return {
            "min": int(arr.min()),
            "median": float(np.median(arr)),
            "max": int(arr.max()),
        }

    width_summary = {role: agg(ws) for role, ws in widths_by_role.items()}

    # Simple hazard proxy (placeholder): sum over (sv_max_est-1)+ as a crude “expansion mass”
    svs = [float(r["sv_max_est"]) for r in rows if r.get("sv_max_est") is not None]
    hazard_mass = float(np.sum(np.clip(np.array(svs) - 1.0, 0.0, None))) if svs else 0.0

    return {
        "approx_depth_blocks": depth,
        "width_summary": width_summary,
        "sv_count": len(svs),
        "sv_top": float(np.max(svs)) if svs else None,
        "sv_median": float(np.median(svs)) if svs else None,
        "hazard_mass_proxy": hazard_mass,
        "n_params_counted": sum(int(r["size"]) for r in rows if isinstance(r.get("size"), int)),
        "n_tensors": len(rows),
    }


# -------------------------
# Orchestration
# -------------------------

def scan_repo(repo_id: str, cfg: ScanConfig) -> Dict[str, object]:
    """Download, scan all .safetensors, write per-tensor CSV and model summary JSON."""
    root = Path(cfg.out_dir)
    root.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Downloading {repo_id} ...")
    snap_path = fetch_safetensors_snapshot(repo_id, cfg)
    # Find .safetensors under this snapshot
    safes = sorted(p for p in Path(snap_path).rglob("*.safetensors"))

    if not safes:
        print(f"[WARN] No .safetensors found for {repo_id} in {snap_path}", file=sys.stderr)
        return {"repo_id": repo_id, "error": "no_safetensors"}

    repo_sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", repo_id)
    out_dir = root / "reports" / repo_sanitized
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    for st_file in tqdm(safes, desc=f"Scanning {repo_id}", unit="file"):
        for name, arr_np in iter_safetensor_tensors(st_file, cfg.max_tensors_per_file):
            r = tensor_stats(name, arr_np, cfg)
            r.update({
                "repo_id": repo_id,
                "file": str(st_file.relative_to(snap_path)),
            })
            rows.append(r)

    # Write per-tensor CSV
    df = pd.DataFrame(rows)
    csv_path = out_dir / "per_tensor_stats.csv"
    df.to_csv(csv_path, index=False)

    # Summarize
    summary = summarize_model(rows)
    summary.update({
        "repo_id": repo_id,
        "snapshot_path": str(snap_path),
        "n_files": len(safes),
    })
    with open(out_dir / "model_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[OK] Wrote: {csv_path}")
    print(f"[OK] Wrote: {out_dir / 'model_summary.json'}")
    return summary


# -------------------------
# CLI
# -------------------------

def parse_args() -> ScanConfig:
    p = argparse.ArgumentParser(description="Automated JAX safetensors scanner via huggingface_hub")
    p.add_argument("--repos", nargs="+", required=True, help="One or more HF model repo ids")
    p.add_argument("--out_dir", type=str, default="runs/scan_001")
    p.add_argument("--revision", type=str, default=None)
    p.add_argument("--include", nargs="*", default=["*.safetensors", "config.json", "*.json"])
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--local_dir_use_symlinks", action="store_true")
    p.add_argument("--power_iters", type=int, default=12)
    p.add_argument("--max_tensors_per_file", type=int, default=1_000_000)
    p.add_argument("--mat_min_side", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--hazard_eps", type=float, default=1e-2)
    p.add_argument("--hazard_sigma_proxy", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    return ScanConfig(
        repos=args.repos,
        out_dir=args.out_dir,
        revision=args.revision,
        include=tuple(args.include),
        exclude=tuple(args.exclude),
        local_dir_use_symlinks=bool(args.local_dir_use_symlinks),
        power_iters=int(args.power_iters),
        max_tensors_per_file=int(args.max_tensors_per_file),
        mat_min_side=int(args.mat_min_side),
        num_workers=int(args.num_workers),
        hazard_eps=float(args.hazard_eps),
        hazard_sigma_proxy=float(args.hazard_sigma_proxy),
        seed=int(args.seed),
    )


def main():
    cfg = parse_args()
    (Path(cfg.out_dir) / "reports").mkdir(parents=True, exist_ok=True)

    summaries: List[Dict[str, object]] = []
    for repo in cfg.repos:
        try:
            s = scan_repo(repo, cfg)
            summaries.append(s)
        except Exception as e:
            print(f"[ERROR] {repo}: {e}", file=sys.stderr)
            summaries.append({"repo_id": repo, "error": str(e)})

    # Write a combined table of model-level summaries
    df = pd.DataFrame(summaries)
    df.to_csv(Path(cfg.out_dir) / "model_summaries.csv", index=False)
    print(f"[OK] Wrote: {Path(cfg.out_dir) / 'model_summaries.csv'}")


if __name__ == "__main__":
    main()
