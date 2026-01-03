import pandas as pd
import numpy as np
from math import radians, sin, cos, asin, sqrt
from itertools import combinations
import networkx as nx

# ---------- CONFIG ----------
NODE_FILE   = 'Data/Remote-Booth-Station_with_coords.csv'
EDGE_FILE   = 'Data/station_edges.csv'
MAX_DIST_KM = 0.75                # initial short-edge threshold
# -----------------------------

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2-lat1, lon2-lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 2*R*asin(sqrt(a))

# 1) load & clean nodes
df = (pd.read_csv(NODE_FILE)
        .dropna(subset=['GTFS Latitude','GTFS Longitude']))
df['GTFS Latitude']  = pd.to_numeric(df['GTFS Latitude'],  errors='coerce')
df['GTFS Longitude'] = pd.to_numeric(df['GTFS Longitude'], errors='coerce')
df = df.dropna(subset=['GTFS Latitude','GTFS Longitude'])

# 2) build plain lookup: Unit -> (lat, lon, line_set)
lookup = {
    row['Unit']: (
        row['GTFS Latitude'],
        row['GTFS Longitude'],
        set(row['Line Name'].strip())
    )
    for _, row in df.iterrows()
}
units = list(lookup.keys())

# 3) helper to test “share a line”
def share_line(u_lines, v_lines):
    return bool(u_lines & v_lines)

# 4) phase-1 edges: <= MAX_DIST_KM and share line
edges = []
for u, v in combinations(units, 2):
    u_lat,u_lon,u_lines = lookup[u]
    v_lat,v_lon,v_lines = lookup[v]
    if not share_line(u_lines, v_lines):
        continue
    dist = haversine(u_lat,u_lon,v_lat,v_lon)
    if dist <= MAX_DIST_KM:
        edges.append((u,v,round(dist,3)))

# 5) build graph & ensure connectivity
G = nx.Graph()
G.add_nodes_from(units)
G.add_weighted_edges_from(edges)

def closest_pair_between(comp_a, comp_b, require_line=True):
    best = (None, None, np.inf)
    for u in comp_a:
        u_lat,u_lon,u_lines = lookup[u]
        for v in comp_b:
            v_lat,v_lon,v_lines = lookup[v]
            if require_line and not share_line(u_lines, v_lines):
                continue
            d = haversine(u_lat,u_lon,v_lat,v_lon)
            if d < best[2]:
                best = (u, v, d)
    return best  # may return np.inf if none with shared line

# while graph has >1 component, stitch them
while len(list(nx.connected_components(G))) > 1:
    comps = list(nx.connected_components(G))
    # evaluate all pairs of components, prefer same-line links
    best_link = (None, None, np.inf, True)  # (u,v,distance, used_shared_line)
    for i in range(len(comps)):
        for j in range(i+1, len(comps)):
            u,v,d = closest_pair_between(comps[i], comps[j], require_line=True)
            used_shared = True
            if d == np.inf:                 # no shared-line pair; fall back to ANY
                u,v,d = closest_pair_between(comps[i], comps[j], require_line=False)
                used_shared = False
            if d < best_link[2]:
                best_link = (u, v, d, used_shared)
    u, v, d, _ = best_link
    G.add_edge(u, v, weight=round(d,3))
    edges.append((u, v, round(d,3)))

# 6) save final edge list
pd.DataFrame(edges, columns=['Unit_A','Unit_B','distance_km']).to_csv(EDGE_FILE, index=False)
print(f"Graph is now fully connected with {len(edges)} edges. Saved to {EDGE_FILE}")
