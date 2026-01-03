import pandas as pd
import matplotlib.pyplot as plt

NODE_FILE = 'Data/Remote-Booth-Station_with_coords.csv'
EDGE_FILE = 'Data/station_edgesPruned.csv'

# ---------- Load & deduplicate nodes ---------------------------------
nodes = (
    pd.read_csv(NODE_FILE)
      .dropna(subset=['GTFS Latitude', 'GTFS Longitude'])
)

# many rows share the same Unit; keep the first (coords don’t change)
nodes_unique = (
    nodes.sort_values('Unit')
         .drop_duplicates(subset='Unit', keep='first')
         .set_index('Unit')
)

coord = nodes_unique[['GTFS Latitude', 'GTFS Longitude']].to_dict('index')
# ---------------------------------------------------------------------

# ---------- Load edges -----------------------------------------------
edges = pd.read_csv(EDGE_FILE)
# ---------------------------------------------------------------------

# ---------- Plot -----------------------------------------------------
plt.figure(figsize=(8, 10))

# draw edges
for _, row in edges.iterrows():
    u, v = row['Unit_A'], row['Unit_B']
    if u in coord and v in coord:
        lat_u, lon_u = coord[u]['GTFS Latitude'], coord[u]['GTFS Longitude']
        lat_v, lon_v = coord[v]['GTFS Latitude'], coord[v]['GTFS Longitude']
        plt.plot([lon_u, lon_v], [lat_u, lat_v],
                 color='gray', linewidth=0.6, zorder=1)

# draw nodes
plt.scatter(nodes_unique['GTFS Longitude'],
            nodes_unique['GTFS Latitude'],
            s=12, color='orange', edgecolor='k', linewidth=0.3, zorder=2)

plt.title('NYC Subway Stations with One-Hop Line-Compatible Edges')
plt.xlabel('Longitude'); plt.ylabel('Latitude')
plt.tight_layout()
plt.show()
