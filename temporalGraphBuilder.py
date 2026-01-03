import pandas as pd
import numpy  as np
import networkx as nx
from tqdm import tqdm
from pathlib import Path

# ---------- FILES --------------------------------------------------
NODE_TIME_FILE   = "Data/aggregated_station_data.csv"
EDGE_FILE        = "Data/station_edgesPruned.csv"
OUT_PKL          = "Data/temporal_graph.pkl"       # optional
OUT_EDGE_TXT     = "Data/temporal_edges.txt"       # for getScores.m
OUT_ID_MAP       = "Data/temporal_station_id_map.csv"       # station ↔ id lookup
SAVE_GRAPHML     = False
SNAPSHOT_DIR     = Path("Data/snapshots")
# -------------------------------------------------------------------

def load_nodes():
    df = pd.read_csv(NODE_TIME_FILE, parse_dates=['DATETIME'])
    df.sort_values(['Unit', 'DATETIME'], inplace=True)
    return df

def load_edges():
    e = pd.read_csv(EDGE_FILE)
    e['w'] = 1.0 / e['distance_km']          # inverse‑distance weight
    return e

def build_base_graph(edge_df):
    G = nx.Graph()
    for _, r in edge_df.iterrows():
        G.add_edge(r.Unit_A, r.Unit_B, w=r.w)
    return G

def make_temporal_graph(node_df, base_G):
    """Return dict{timestamp : DiGraph (flows)}."""
    temporal_graph = {}

    node_df['prev']      = node_df.groupby('Unit')['Entries'].shift(1)
    node_df['delta']     = node_df['Entries'] - node_df['prev']
    node_df['delta_pos'] = node_df['delta'].clip(lower=0).fillna(0)

    for ts, frame in tqdm(node_df.groupby('DATETIME'), desc="Snapshots"):
        Gt = nx.DiGraph()
        for u in frame['Unit']:
            Gt.add_node(u)

        deg_w = {u: sum(d['w'] for _, _, d in base_G.edges(u, data=True))
                 for u in frame['Unit']}

        for _, row in frame.iterrows():
            u, out_flow = row['Unit'], row['delta_pos']
            if out_flow == 0 or deg_w[u] == 0:
                continue
            for v, attr in base_G[u].items():
                share = attr['w'] / deg_w[u]
                Gt.add_edge(u, v, weight=out_flow * share)

        temporal_graph[ts] = Gt

        if SAVE_GRAPHML:
            SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
            nx.write_graphml(Gt, SNAPSHOT_DIR / f"{ts:%Y%m%d_%H%M}.graphml")

    return temporal_graph

def write_temporal_edge_list(tnet, node2id, out_txt):
    """
    5‑column edge list for getTemporalGraph.m:
        time  id_u  id_v  w  w
    """
    print("Writing temporal_edges.txt …")
    with open(out_txt, "w") as fh:
        for t_idx, ts in enumerate(sorted(tnet.keys()), start=1):
            G = tnet[ts]
            for u, v, data in G.edges(data=True):
                w = float(data['weight'])
                if np.isnan(w):
                    continue            # skip NaNs entirely
                fh.write(
                    f"{t_idx} {node2id[u]} {node2id[v]} {w:.6f} {w:.6f}\n"
                )
    print("Saved", out_txt)

def main():
    # 1) load data
    nodes_df = load_nodes()
    edges_df = load_edges()
    base_G   = build_base_graph(edges_df)

    # 2) build temporal graph
    tnet = make_temporal_graph(nodes_df, base_G)

    # optional pickle
    pd.to_pickle(tnet, OUT_PKL)
    print(f"Pickled {len(tnet)} snapshots to {OUT_PKL}")

    # 3) integer‑ID mapping
    all_stations = sorted(base_G.nodes())  # every station ever referenced
    node2id = {u: i + 1 for i, u in enumerate(all_stations)}  # 1‑based
    pd.Series(node2id).to_csv(OUT_ID_MAP, header=["id"])
    print("Saved station to id map to", OUT_ID_MAP)

    # 4) write numeric edge list
    write_temporal_edge_list(tnet, node2id, OUT_EDGE_TXT)

if __name__ == "__main__":
    main()
