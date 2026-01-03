"""
synthetic_temporalGraphBuilder.py
---------------------------------
Creates a *toy* temporal flow network for quick NetCondense tests.

• Generates N artificial “stations” uniformly in the unit square.
• Builds a static geometric graph: edge if Euclidean distance ≤ R.
• For each of T snapshots, draws a Poisson(λ) out‑flow at every station
  and splits that flow to neighbours ∝ 1 / distance.
• Writes

      synthetic_temporal_edges.txt   (t  id_u  id_v  w  w)
      synthetic_station_id_map.csv   (station_code,id)

No pickle, no GraphML – light‑weight and MATLAB‑ready.
"""
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path
from tqdm import trange
import random

# ------------------ PARAMETERS ---------------------------------
N_STATIONS   = 100          # number of synthetic stations
T_SNAPSHOTS  = 10000          # number of time layers
RADIUS       = 0.25        # geometric‑graph connection threshold
POISSON_LAMB = 100.0       # mean flow per station per snapshot
OUT_DIR      = Path("Data")
OUT_EDGES    = OUT_DIR / "synthetic_temporal_edges.txt"
OUT_MAP      = OUT_DIR / "synthetic_station_id_map.csv"
# ---------------------------------------------------------------

random.seed(42)
np.random.seed(42)
OUT_DIR.mkdir(exist_ok=True, parents=True)

# 1) generate station positions and integer IDs
coords    = np.random.rand(N_STATIONS, 2)          # (x,y) ∈ [0,1]²
stations  = [f"S{i:03d}" for i in range(1, N_STATIONS + 1)]
node2id   = {code: i + 1 for i, code in enumerate(stations)}
pd.Series(node2id).to_csv(OUT_MAP, header=["id"])
print(" saved", OUT_MAP)

# 2) build static geometric graph
G_static = nx.Graph()
for i, u in enumerate(stations):
    for j in range(i + 1, N_STATIONS):
        v = stations[j]
        d = np.linalg.norm(coords[i] - coords[j])
        if d <= RADIUS:
            G_static.add_edge(u, v, dist=d, w=1.0 / d)

print("Static graph:", G_static.number_of_nodes(), "nodes /",
      G_static.number_of_edges(), "edges")

# 3) create temporal edge list
with open(OUT_EDGES, "w") as fh:
    for t in trange(1, T_SNAPSHOTS + 1, desc="Snapshots"):
        # draw outbound passengers per station
        out_flow = np.random.poisson(POISSON_LAMB, size=N_STATIONS)

        # pre‑compute Σ(1/d) for each node
        deg_inv = {}
        for u in G_static.nodes():
            deg_inv[u] = sum(data['w'] for _, _, data in G_static.edges(u, data=True))

        # distribute flows
        for idx, u in enumerate(stations):
            total = out_flow[idx]
            if total == 0 or deg_inv[u] == 0:
                continue
            for v, data in G_static[u].items():
                share = data['w'] / deg_inv[u]
                w = total * share
                fh.write(f"{t} {node2id[u]} {node2id[v]} {w:.6f} {w:.6f}\n")

print(" saved", OUT_EDGES)
