"""
evaluate_synthetic_compression.py   ASCII‑only
----------------------------------------------
Compares the original synthetic temporal graph and its NetCondense
output.

Reports
  • n, T, |V_flat|, |E|
  • absolute reduction and %‑shrink in |V_flat| and |E|
  • top‑10 |lambda| eigen‑values and relative error
  • SI cascade reach error (one‑step IC, beta = 0.1)
  • sparse‑matrix build time
"""

from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigs
from time import time

ORIG_FILE = Path("Data/synthetic_temporal_edges.txt")
COND_FILE = Path("Data/synthetic_temporal_edges.txt_edgeList_final")

TOP_K   = 10
EIG_TOL = 1e-3
BETA    = 0.10
SEED_K  = 5

# -----------------------------------------------------------------
def read_edge_file(fpath: Path):
    """Return (CSR, n, T).  Accepts 4‑ or 5‑column edge list."""
    t, u, v, w = [], [], [], []
    with fpath.open() as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 4:
                continue
            ti, ui, vi, wi = map(float, parts[:4])
            t.append(int(ti)); u.append(int(ui)); v.append(int(vi)); w.append(wi)

    t = np.asarray(t); u = np.asarray(u); v = np.asarray(v); w = np.asarray(w)
    n = int(max(u.max(), v.max()))
    T = int(t.max())
    rows = (t - 1) * n + (u - 1)
    cols = (t - 1) * n + (v - 1)
    A = coo_matrix((w, (rows, cols)), shape=(n * T, n * T)).tocsr()
    return A, n, T

def top_eigs(A, k=TOP_K):
    vals = eigs(A, k=k, which='LM', return_eigenvectors=False, tol=EIG_TOL)
    return np.sort(np.abs(vals))[::-1].real

def one_step_IC(A, n, T):
    flat_seed = np.arange(SEED_K)          # first 5 nodes of layer‑1
    infected  = np.zeros(A.shape[0], dtype=bool)
    infected[flat_seed] = True
    nbrs  = A[flat_seed].nonzero()[1]
    probs = np.random.rand(len(nbrs)) < BETA
    infected[nbrs[probs]] = True
    return infected.sum()

def summarise(fpath, label):
    t0 = time()
    A, n, T = read_edge_file(fpath)
    build = time() - t0
    eig10 = top_eigs(A)
    reach = one_step_IC(A, n, T) / (n * T)
    return dict(label=label, n=n, T=T, V=n*T, E=A.nnz,
                eigs=eig10, reach=reach, build=build)

# -----------------------------------------------------------------
def main():
    np.random.seed(42)
    orig = summarise(ORIG_FILE, "Original")
    cond = summarise(COND_FILE, "Condensed")

    # Size table
    print("\nSize comparison")
    print("Label       n   T   |V_flat|     |E|")
    for d in (orig, cond):
        print(f"{d['label']:<10} {d['n']:3d} {d['T']:3d} "
              f"{d['V']:,}  {d['E']:,}")

    # Reduction metrics
    dV = orig['V'] - cond['V']
    dE = orig['E'] - cond['E']
    print("\nCompression achieved")
    print(f"Flat node reduction : {dV:,}  ({dV/orig['V']:.2%})")
    print(f"Edge   reduction    : {dE:,}  ({dE/orig['E']:.2%})")

    # Build time
    print("\nMatrix build time (s)")
    print(f"Original : {orig['build']:.2f}")
    print(f"Condensed: {cond['build']:.2f}")

    # Eigen comparison
    print("\nTop 10 |lambda|")
    print("k  lambda_orig   lambda_cond")
    for k in range(TOP_K):
        print(f"{k+1:2d} {orig['eigs'][k]:11.4f} {cond['eigs'][k]:14.4f}")

    rel_eig = np.linalg.norm(cond['eigs'] - orig['eigs']) \
              / np.linalg.norm(orig['eigs'])
    print(f"\nRelative eig error: {rel_eig:.4%}")

    # SI reach
    reach_err = abs(cond['reach'] - orig['reach']) / orig['reach']
    print("\nSI cascade reach")
    print(f"Original infected fraction : {orig['reach']:.4%}")
    print(f"Condensed infected fraction: {cond['reach']:.4%}")
    print(f"Relative reach error       : {reach_err:.4%}")

if __name__ == "__main__":
    main()
