# hazard_probe_jax.py
# Minimal-yet-practical: ROI adversarial mining + Hessian curvature probes + width/depth stats.
# JAX + safetensors; logs NPZ/CSV so you can plot Λ-hat vs width/depth.

import argparse, json, math, csv, os
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from safetensors.numpy import load_file as st_load

# -------------------------
# 0) Utility: GELU / activs
# -------------------------
def gelu(x):  # quick, stable
    return 0.5 * x * (1.0 + jnp.tanh(jnp.sqrt(2.0 / jnp.pi) * (x + 0.044715 * x**3)))

# --------------------------------------------
# 1) Load .safetensors → {name: jnp.ndarray}
# --------------------------------------------
def load_safetensors_as_jax(path: str):
    arrs = st_load(path)  # numpy arrays
    return {k: jnp.array(v) for k, v in arrs.items()}

# ----------------------------------------------------------
# 2) Fallback forward() if you don't have a model wrapper
#    Heuristic: chain all 2D weights (rank-2) in lexical order,
#    use matching rank-1 bias if name contains same prefix.
# ----------------------------------------------------------
def build_generic_forward(params: dict, activ=gelu):
    # Collect (name, W) for rank-2 tensors, sort by name
    Ws = [(k, v) for k, v in params.items() if v.ndim == 2]
    if not Ws:
        raise ValueError("No rank-2 weight matrices found. Provide a custom forward().")
    Ws.sort(key=lambda kv: kv[0])

    # Try to match biases: look for a rank-1 tensor sharing prefix prefix + 'b' or 'bias'
    def find_bias_for(W_name):
        candidates = []
        base = W_name.rsplit("/", 1)[0] if "/" in W_name else W_name
        for k, v in params.items():
            if v.ndim == 1 and (k.startswith(base) or base in k) and ("b" in k or "bias" in k):
                candidates.append((k, v))
        # pick shortest name match if multiple
        if candidates:
            candidates.sort(key=lambda kv: len(kv[0]))
            return candidates[0][1]
        return None

    layers = []
    for k, W in Ws:
        b = find_bias_for(k)
        layers.append((k, W, b))

    def forward(p, x, train=False):
        h = x
        for i, (_, W, b) in enumerate(layers):
            h = h @ W
            if b is not None:
                # ensure leading dims match
                bt = b if b.shape[0] == h.shape[-1] else jnp.resize(b, (h.shape[-1],))
                h = h + bt
            # activation except last linear
            if i < len(layers) - 1:
                h = activ(h)
        return h  # logits or regression output
    return forward

# -------------------------------------------------------
# 3) Decision margin & loss (binary/ multiclass support)
# -------------------------------------------------------
def margin_from_logits(logits: jnp.ndarray, y: jnp.ndarray):
    # y: int labels (class index). Margin = logit[y] - max_other
    correct = logits[jnp.arange(logits.shape[0]), y]
    max_other = jnp.max(jnp.where(
        jnp.eye(logits.shape[-1])[y].astype(bool),
        -jnp.inf, logits), axis=-1)
    return correct - max_other

def xent_loss_from_logits(logits, y):
    y_onehot = jax.nn.one_hot(y, logits.shape[-1])
    return -jnp.mean(jnp.sum(y_onehot * jax.nn.log_softmax(logits, axis=-1), axis=-1))

# -----------------------------------------------
# 4) HVP & min-eig (Lanczos on tridiagonal sketch)
# -----------------------------------------------
def hvp_forward(forward_fn, params, x, y):
    """Return a function v -> (H_x loss) v using Pearlmutter's trick."""
    def loss_fn(z):
        logits = forward_fn(params, z)
        return xent_loss_from_logits(logits, y)
    grad_fn = jax.grad(loss_fn)
    def hvp(v):
        return jax.jvp(grad_fn, (x,), (v,))[1]
    return hvp

def min_eig_lanczos(hvp_fn, dim, iters=20, key=jax.random.PRNGKey(0)):
    # Run Lanczos in primal input space (dim = input dimension)
    v = jax.random.normal(key, (dim,))
    v = v / (jnp.linalg.norm(v) + 1e-12)
    alphas, betas = [], []
    w_prev = jnp.zeros_like(v)

    def body(carry, _):
        v, w_prev, alphas, betas = carry
        w = hvp_fn(v)
        a = jnp.dot(v, w)
        alphas = alphas + [a]
        w = w - a * v - (betas[-1] * w_prev if betas else 0.0)
        b = jnp.linalg.norm(w) + 1e-12
        betas = betas + [b]
        v_next = w / b
        return (v_next, v, alphas, betas), None

    (v_final, w_prev, alphas, betas), _ = jax.lax.scan(body, (v, w_prev, alphas, betas), None, length=iters)
    T_diag = jnp.stack(jnp.array(alphas))
    T_off  = jnp.stack(jnp.array(betas[:-1])) if len(betas) > 1 else jnp.array([])
    # tiny dense reconstruction of tridiagonal
    m = T_diag.shape[0]
    T = jnp.diag(T_diag)
    if T_off.size > 0:
        T = T + jnp.diag(T_off, 1) + jnp.diag(T_off, -1)
    eigs = jnp.linalg.eigvalsh(T)
    return eigs[0]  # min eigenvalue

# ----------------------------------------------------
# 5) Adversarial ROI miner (PGD on input, cheap pass)
# ----------------------------------------------------
def pgd_adversary(forward_fn, params, x, y, eps=0.03, step=0.007, steps=10, key=jax.random.PRNGKey(0)):
    def loss_x(z):
        return xent_loss_from_logits(forward_fn(params, z), y)
    x_adv = x
    for i in range(steps):
        g = jax.grad(loss_x)(x_adv)
        x_adv = x_adv + step * jnp.sign(g)
        # project to eps-ball around x
        x_adv = jnp.clip(x_adv, x - eps, x + eps)
    return x_adv

def roi_mask_from_adversarial(forward_fn, params, X, y, eps=0.03, step=0.007, steps=10, topk=0.2):
    # craft adversarials, find points with smallest margins (most vulnerable)
    adv = pgd_adversary(forward_fn, params, X, y, eps=eps, step=step, steps=steps)
    logits = forward_fn(params, adv)
    m = margin_from_logits(logits, y)  # (B,)
    k = max(1, int(topk * X.shape[0]))
    idx = jnp.argsort(m)[:k]  # lowest margins
    mask = jnp.zeros(X.shape[0], dtype=bool).at[idx].set(True)
    return mask, adv

# ---------------------------------------------------
# 6) Hazard score at a point (grad norm + λ_min ≈ 0)
# ---------------------------------------------------
def hazard_at_points(forward_fn, params, X, y, lanczos_iters=20, key=jax.random.PRNGKey(0)):
    # grad norm
    def loss_x(z):
        return xent_loss_from_logits(forward_fn(params, z), y)
    g = jax.vmap(jax.grad(loss_x))(X)  # (B, d)
    gnorm = jnp.linalg.norm(g, axis=-1) + 1e-12

    # min eigen (input-Hessian) via Lanczos per point (batched small K recommended)
    def point_min_eig(xi):
        hvp = hvp_forward(forward_fn, params, xi, y[y_idx])  # y per-example
        return min_eig_lanczos(hvp, dim=xi.shape[0], iters=lanczos_iters, key=key)

    # For speed, estimate λ_min along gradient direction (Rayleigh) as proxy:
    def rayleigh_min(xi):
        hvp = hvp_forward(forward_fn, params, xi, y[y_idx])
        v = jax.grad(loss_x)(xi)
        v = v / (jnp.linalg.norm(v) + 1e-12)
        return jnp.dot(v, hvp(v))

    # Efficient approximate per-example λ_min via Rayleigh:
    lam_min_approx = []
    for y_idx in range(X.shape[0]):
        lam_min_approx.append(rayleigh_min(X[y_idx]))
    lam_min_approx = jnp.array(lam_min_approx)

    # Combine: low grad + near-zero curvature → high hazard
    score = 1.0 / (1e-6 + gnorm) + 1.0 / (1e-3 + jnp.abs(lam_min_approx))
    return {"grad_norm": gnorm, "lam_min": lam_min_approx, "score": score}

# -----------------------------------------------------
# 7) Width/Depth proxies from parameter shapes (quick)
# -----------------------------------------------------
def width_depth_stats(params: dict):
    # Depth = number of distinct rank-2 weights; Width proxy = median out_dim across them
    mats = [v for v in params.values() if isinstance(v, jnp.ndarray) and v.ndim == 2]
    depth = len(mats)
    if depth == 0:
        return {"depth": 0, "width_med": 0, "width_max": 0, "n_params": sum(int(v.size) for v in params.values())}
    outs = jnp.array([m.shape[1] for m in mats])
    width_med = float(jnp.median(outs))
    width_max = int(jnp.max(outs))
    n_params = int(sum(int(v.size) for v in params.values()))
    return {"depth": depth, "width_med": width_med, "width_max": width_max, "n_params": n_params}

# --------------------------------------------
# 8) Driver: run ROI → hazard → log artifacts
# --------------------------------------------
def run_probe(args):
    params = load_safetensors_as_jax(args.weights)

    # Build forward
    if args.forward_spec and Path(args.forward_spec).exists():
        # Placeholder: you can load a JSON spec to map names → layers here if you want
        # For now we still use generic fallback to keep this file self-contained.
        forward = build_generic_forward(params, activ=gelu)
    else:
        forward = build_generic_forward(params, activ=gelu)

    # Data: either load npz with (X, y) or make synthetic
    if args.data and Path(args.data).exists():
        data = np.load(args.data)
        X = jnp.array(data["X"])
        y = jnp.array(data["y"]).astype(jnp.int32)
    else:
        # Synthetic: 2-class toy in R^d; enough to exercise the probes
        key = jax.random.PRNGKey(0)
        d = args.input_dim
        n = args.batch
        X = jax.random.normal(key, (n, d))
        y = (jnp.sum(X[:, : max(1, d//4)], axis=1) > 0).astype(jnp.int32)  # a crude label

    # ROI mining via adversarial
    mask, X_adv = roi_mask_from_adversarial(
        forward, params, X, y,
        eps=args.eps, step=args.step, steps=args.steps, topk=args.topk
    )
    X_roi = X_adv[mask]
    y_roi = y[mask]

    # Hazard metrics on ROIs
    hz = hazard_at_points(forward, params, X_roi, y_roi, lanczos_iters=args.lanczos)
    stats = width_depth_stats(params)

    # Aggregate quick Λ-hat proxy over the batch/path:
    # Use small-tube kernel surrogate: λ_i ∝ exp(-δ^2 / (2 σ^2)); here use
    # δ ~ grad_norm and σ proxy ~ |lam_min|^{-1/2}. This is a *proxy*, not the exact jet metric.
    delta = hz["grad_norm"]
    sigma_inv = jnp.sqrt(jnp.clip(jnp.abs(hz["lam_min"]), 1e-6))
    lam_local = jnp.exp(- (delta**2) * (sigma_inv**2) / 2.0)
    Lambda_hat = float(jnp.sum(lam_local))  # up to scale; compare across runs

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Save NPZ
    np.savez(outdir / "hazard_run.npz",
             grad_norm=np.array(hz["grad_norm"]),
             lam_min=np.array(hz["lam_min"]),
             score=np.array(hz["score"]),
             mask=np.array(np.array(mask)),
             Lambda_hat=np.array(Lambda_hat),
             **{f"stat_{k}": v for k, v in stats.items()})

    # Save CSV summary
    with open(outdir / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerow(["Lambda_hat_proxy", f"{Lambda_hat:.6f}"])
        for k, v in stats.items():
            w.writerow([k, v])
        w.writerow(["n_roi", int(X_roi.shape[0])])
        w.writerow(["batch", int(X.shape[0])])
        w.writerow(["eps", args.eps])
        w.writerow(["pgd_steps", args.steps])
        w.writerow(["lanczos_iters", args.lanczos])

    print(f"[OK] Saved metrics to {outdir}. Λ̂≈{Lambda_hat:.6f}. Depth={stats['depth']} Width_med={stats['width_med']}")

# ----------------
# 9) CLI
# ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="Path to .safetensors (<4GB per file).")
    ap.add_argument("--data", type=str, default="", help="Optional NPZ with X (N,d) and y (N,) ints.")
    ap.add_argument("--input_dim", type=int, default=256, help="Used only for synthetic data.")
    ap.add_argument("--batch", type=int, default=2048, help="Synthetic batch size if no data given.")
    ap.add_argument("--eps", type=float, default=0.03)
    ap.add_argument("--step", type=float, default=0.007)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--topk", type=float, default=0.2, help="ROI fraction (0–1).")
    ap.add_argument("--lanczos", type=int, default=20)
    ap.add_argument("--forward_spec", type=str, default="", help="(Optional) path to custom mapping/spec.")
    ap.add_argument("--outdir", type=str, default="hazard_out")
    args = ap.parse_args()
    run_probe(args)

if __name__ == "__main__":
    main()
