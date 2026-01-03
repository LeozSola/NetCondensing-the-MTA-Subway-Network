"""
flatten_temporal_graph.py
---------------------------------------------
* Reads  temporal_graph.pkl   (dict[t] -> nx.DiGraph)
* Builds the flattened edge list:
      src_id  dst_id  weight
  where  node_id = stationIndex + layerIndex * |V|
* Saves as  Data/G_flat.txt
---------------------------------------------
Requires:  pandas, networkx, tqdm, pickle, numpy
"""

import pickle, pathlib
from tqdm import tqdm

# ------------ USER CONFIG ------------------
TEMPORAL_PKL = "Data/temporal_graph.pkl"     # produced earlier
OUT_FLAT     = pathlib.Path("Data/G_flat.txt")
# --------------------------------------------

# 1) Load temporal graph
print("Loading temporal_graph ")
with open(TEMPORAL_PKL, "rb") as fh:
    temporal = pickle.load(fh)

timestamps = sorted(temporal.keys())

# collect every station that appears in any snapshot
node_set = set()
for G in temporal.values():
    node_set.update(G.nodes())
nodes = sorted(node_set)

n, T = len(nodes), len(timestamps)
node_id = {u: i for i, u in enumerate(nodes)}

def fid(u, t_idx):
    """Flattened integer id for (station u, layer t_idx)."""
    return node_id[u] + t_idx * n

print(f"Stations |V| = {n:,}")
print(f"Snapshots      = {T:,}")
print(f"Flattened |V|  = {n*T:,}")
print("Writing edge list ")

with open(OUT_FLAT, "w") as fh:
    for t_idx in tqdm(range(T - 1), desc="Layers"):
        G_now = temporal[timestamps[t_idx]]

        # passenger-flow edges for this layer
        for u, v, data in G_now.edges(data=True):
            w = data.get("flow", 0.0)
            if w > 0:
                fh.write(f"{fid(u, t_idx)} {fid(v, t_idx + 1)} {w}\n")

        # identity edges (carry state forward)
        for u in nodes:
            fh.write(f"{fid(u, t_idx)} {fid(u, t_idx + 1)} 1\n")

print(f"\nEdge list saved to {OUT_FLAT.resolve()}")
