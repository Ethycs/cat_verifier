# jax_jet_roi.py
# Coarse→fine ROI hazard probing for MLP-like safetensors models (JAX)
# Requires: jax, numpy, safetensors

import re
import math
import json
from dataclasses import dataclass
from typing import List, Dict, Tuple, Callable

import numpy as np
import jax
import jax.numpy as jnp
from safetensors.numpy import load_file as load_safetensors

# -----------------------------
# Utilities: model construction
# -----------------------------

@dataclass
class Layer:
    W: jnp.ndarray  # (out, in)
    b: jnp.ndarray  # (out,)

@dataclass
class MLP:
    layers: List[Layer]
    activation: str = "gelu"  # "gelu" | "relu" | "tanh" | "silu"

def _act(name: str) -> Callable[[jnp.ndarray], jnp.ndarray]:
    if name == "relu":
        return lambda x: jnp.maximum(x, 0.0)
    if name == "tanh":
        return jnp.tanh
    if name == "silu":
        return lambda x: x * jax.nn.sigmoid(x)
    # default gelu (exact)
    return lambda x: jax.nn.gelu(x, approximate=False)

def build_mlp_from_safetensors(path: str, activation: str = "gelu") -> MLP:
    """
    Heuristic: expect keys like 'layers.<idx>.weight' / 'layers.<idx>.bias'
    If not present, fall back to pairs ('W<idx>', 'b<idx>') or
    scan for (weight,bias) pairs by shape compatibility.
    """
    tensors = load_safetensors(path)  # numpy arrays
    keys = list(tensors.keys())

    # Preferred: layers.i.weight / layers.i.bias
    pat = re.compile(r"layers\.(\d+)\.(weight|bias)")
    found: Dict[int, Dict[str, np.ndarray]] = {}
    for k in keys:
        m = pat.fullmatch(k)
        if m:
            idx = int(m.group(1))
            kind = m.group(2)
            found.setdefault(idx, {})[kind] = tensors[k]

    if not found:
        # Fallback: W0,b0,W1,b1,... (common in simple exports)
        W_pat = re.compile(r"W(\d+)")
        b_pat = re.compile(r"b(\d+)")
        tmp = {}
        for k in keys:
            if W_pat.fullmatch(k):
                tmp.setdefault(int(W_pat.fullmatch(k).group(1)), {})["weight"] = tensors[k]
            if b_pat.fullmatch(k):
                tmp.setdefault(int(b_pat.fullmatch(k).group(1)), {})["bias"] = tensors[k]
        found = tmp

    # Assemble layers sorted by index
    if not found:
        raise ValueError("Could not locate weight/bias pairs in the safetensors file.")

    layers: List[Layer] = []
    for idx in sorted(found.keys()):
        pair = found[idx]
        if "weight" not in pair or "bias" not in pair:
            raise ValueError(f"Layer {idx} missing weight or bias.")
        W = jnp.asarray(pair["weight"])
        b = jnp.asarray(pair["bias"])
        # normalize orientation to (out, in)
        if W.ndim == 2 and W.shape[0] < W.shape[1]:
            # common export is (in, out) — detect via bias alignment
            if b.shape[0] == W.shape[1]:
                W = W.T
        layers.append(Layer(W=W, b=b))
    return MLP(layers=layers, activation=activation)

# -----------------------------
# Forward & jets
# -----------------------------

def forward_mlp(params: MLP, x: jnp.ndarray) -> jnp.ndarray:
    """Forward pass for a single example or batch (x: (..., d))."""
    act = _act(params.activation)
    h = x
    L = len(params.layers)
    for i, layer in enumerate(params.layers):
        h = jnp.dot(h, layer.W.T) + layer.b
        if i < L - 1:
            h = act(h)
    return h  # shape (..., out)

def scalar_output(params: MLP, x: jnp.ndarray) -> jnp.ndarray:
    """Reduce to a scalar margin / logit if output dim > 1 (take max-logit margin)."""
    y = forward_mlp(params, x)
    if y.ndim == 1:
        return y[0] if y.shape[0] == 1 else jnp.max(y) - jnp.mean(y)
    # batched
    if y.shape[-1] == 1:
        return y[..., 0]
    return jnp.max(y, axis=-1) - jnp.mean(y, axis=-1)

# Grad, HVP (Hessian-vector product) via JAX primitives
grad_f = jax.jit(jax.grad(lambda p, x: scalar_output(p, x)))
def hvp(params: MLP, x: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
    """Hessian-vector product ∇²f(x) @ v without forming Hessian."""
    def f_x(x_):
        return scalar_output(params, x_)
    _, hv = jax.jvp(jax.grad(f_x), (x,), (v,))
    return hv

# -----------------------------
# Coarse saliency (ROI selector)
# -----------------------------

@jax.jit
def saliency_norm(params: MLP, x: jnp.ndarray) -> jnp.ndarray:
    g = grad_f(params, x)
    return jnp.linalg.norm(g)

def select_rois(params: MLP, X: jnp.ndarray, roi_frac: float = 0.02) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    X: (N, d) candidate points along a path/slice.
    Returns: indices of ROI points, saliency values.
    """
    sal = jax.vmap(lambda xi: saliency_norm(params, xi))(X)
    k = max(1, int(math.ceil(roi_frac * X.shape[0])))
    idx = jnp.argsort(-sal)[:k]
    return idx, sal

# -----------------------------
# Refined probes inside ROIs
# -----------------------------

def catastrophe_score(params: MLP, x: jnp.ndarray, iters: int = 10) -> Dict[str, jnp.ndarray]:
    """
    A simple, local proxy:
      - ||∇f|| (small near criticality)
      - Rayleigh quotient along power-iterated direction to estimate min curvature
      - Combined 'near-degenerate' score: low grad & low |curvature|
    """
    g = grad_f(params, x)
    gnorm = jnp.linalg.norm(g) + 1e-12

    # Power iteration to approximate extremal curvature direction
    key = jax.random.PRNGKey(0)  # deterministic; change if you want randomness
    v = jax.random.normal(key, shape=x.shape)
    v = v / (jnp.linalg.norm(v) + 1e-12)

    def body(v_):
        # Use a shift toward smallest curvature by orthogonalizing w.r.t. grad direction (optional)
        vv = hvp(params, x, v_)
        # Normalize
        return vv / (jnp.linalg.norm(vv) + 1e-12)

    for _ in range(iters):
        v = body(v)

    # Rayleigh quotient (curvature along v)
    curv_v = jnp.dot(v, hvp(params, x, v))
    # “near-degenerate” proxy: small grad & small |curvature|
    score = 1.0 / (1e-6 + gnorm) + 1.0 / (1e-3 + jnp.abs(curv_v))
    return {"grad_norm": gnorm, "curv_v": curv_v, "score": score}

v_catastrophe = jax.jit(jax.vmap(catastrophe_score, in_axes=(None, 0, None)))

# -----------------------------
# Optional: adversarial hotspots
# -----------------------------

def pgd_attack(
    params: MLP,
    x0: jnp.ndarray,
    eps: float = 0.01,
    step: float = 0.002,
    steps: int = 10
) -> jnp.ndarray:
    """
    Simple untargeted PGD on the scalar output to increase |∇f|-saliency (hotspots).
    Clips to L∞ ball around x0.
    """
    x = x0.copy()
    for _ in range(steps):
        g = grad_f(params, x)
        x = x + step * jnp.sign(g)
        x = jnp.clip(x, x0 - eps, x0 + eps)
    return x

# -----------------------------
# Coarse→fine pipeline
# -----------------------------

def roi_pipeline(
    params: MLP,
    X: jnp.ndarray,
    roi_frac: float = 0.02,
    refine_iters: int = 10,
    do_pgd: bool = False
) -> Dict[str, np.ndarray]:
    """
    X: (N, d) candidate grid/path points.
    Returns arrays for downstream aggregation/plots.
    """
    idx, sal = select_rois(params, X, roi_frac=roi_frac)
    X_roi = X[idx]

    if do_pgd:
        X_roi = jax.vmap(lambda xi: pgd_attack(params, xi))(X_roi)

    stats = v_catastrophe(params, X_roi, refine_iters)
    # Pack numpy for easy saving
    out = {
        "roi_idx": np.array(idx),
        "saliency": np.array(sal[idx]),
        "grad_norm": np.array(jax.vmap(lambda d: d["grad_norm"])(stats)),
        "curv_v": np.array(jax.vmap(lambda d: d["curv_v"])(stats)),
        "score": np.array(jax.vmap(lambda d: d["score"])(stats)),
        "X_roi": np.array(X_roi),
    }
    return out

# -----------------------------
# Example main
# -----------------------------

def main():
    import argparse, pathlib

    ap = argparse.ArgumentParser()
    ap.add_argument("--safetensors", type=str, required=True, help="Path to model .safetensors")
    ap.add_argument("--activation", type=str, default="gelu", choices=["gelu","relu","tanh","silu"])
    ap.add_argument("--dim", type=int, default=64, help="input dimension (must match first layer)")
    ap.add_argument("--N", type=int, default=4096, help="number of candidate points")
    ap.add_argument("--roi_frac", type=float, default=0.02)
    ap.add_argument("--refine_iters", type=int, default=10)
    ap.add_argument("--do_pgd", action="store_true")
    ap.add_argument("--out", type=str, default="roi_stats.json")
    args = ap.parse_args()

    params = build_mlp_from_safetensors(args.safetensors, activation=args.activation)

    # Build a simple candidate set X (replace with your dataset/slices/trajectories)
    key = jax.random.PRNGKey(0)
    X = jax.random.normal(key, shape=(args.N, args.dim)) * 0.5

    out = roi_pipeline(
        params=params,
        X=X,
        roi_frac=args.roi_frac,
        refine_iters=args.refine_iters,
        do_pgd=args.do_pgd
    )

    # Save
    p = pathlib.Path(args.out)
    with p.open("w") as f:
        json.dump({k: v.tolist() for k, v in out.items()}, f)
    print(f"Wrote {p} with {len(out['roi_idx'])} ROI points")

if __name__ == "__main__":
    main()
