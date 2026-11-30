"""
pipeline_topology_generator.py
================================================================================
Generates and models a realistic Water Transmission and Distribution Pipeline
Network Topology connecting 7 Emirates and 100 Distribution Zones (DMAs).
Exports:
1. EPANET .inp format file
2. Hydraulic Network Adjacency Matrix (CSV)
3. Graph Laplacian Matrix for Network-Constrained Hierarchical Bayes
================================================================================
"""

import os
import json
import numpy as np
import pandas as pd
import networkx as nx

def build_uae_water_pipeline_topology(seed: int = 42):
    """
    Constructs a two-tier hydraulic network graph:
    1. Macro-Transmission Backbone: Interconnecting coastal mega-desalination
       plants and strategic reservoirs across the 7 Emirates.
    2. Micro-Distribution Loop: Connecting 100 District Metered Areas (Zones).
    """
    np.random.seed(seed)
    G = nx.Graph()
    
    # 1. Macro Coastal Desalination Nodes (Primary Water Sources)
    desal_plants = {
        'SRC_Shuweihat': {'lat': 24.16, 'lon': 52.56, 'type': 'desal_plant', 'emirate': 'Emirate_1', 'base_head': 80.0},
        'SRC_Taweelah':  {'lat': 24.76, 'lon': 54.69, 'type': 'desal_plant', 'emirate': 'Emirate_1', 'base_head': 85.0},
        'SRC_JebelAli':  {'lat': 25.02, 'lon': 55.12, 'type': 'desal_plant', 'emirate': 'Emirate_2', 'base_head': 90.0},
        'SRC_Hassyan':   {'lat': 24.93, 'lon': 55.01, 'type': 'desal_plant', 'emirate': 'Emirate_2', 'base_head': 85.0},
        'SRC_Layyah':    {'lat': 25.36, 'lon': 55.37, 'type': 'desal_plant', 'emirate': 'Emirate_3', 'base_head': 75.0},
        'SRC_AjmanDesal':{'lat': 25.42, 'lon': 55.45, 'type': 'desal_plant', 'emirate': 'Emirate_4', 'base_head': 70.0},
        'SRC_UAQDesal':  {'lat': 25.58, 'lon': 55.56, 'type': 'desal_plant', 'emirate': 'Emirate_5', 'base_head': 70.0},
        'SRC_Ghalilah':  {'lat': 25.99, 'lon': 56.08, 'type': 'desal_plant', 'emirate': 'Emirate_6', 'base_head': 75.0},
        'SRC_Fujairah':  {'lat': 25.30, 'lon': 56.36, 'type': 'desal_plant', 'emirate': 'Emirate_7', 'base_head': 95.0},
    }
    
    for node_id, attrs in desal_plants.items():
        G.add_node(node_id, **attrs)
        
    # Strategic Inland Storage Reservoirs (e.g. Liwa ASR, Hatta, Al Ain)
    reservoirs = {
        'RES_Liwa_ASR': {'lat': 23.13, 'lon': 53.78, 'type': 'storage_reservoir', 'emirate': 'Emirate_1', 'base_head': 110.0},
        'RES_AlAin':    {'lat': 24.21, 'lon': 55.74, 'type': 'storage_reservoir', 'emirate': 'Emirate_1', 'base_head': 120.0},
        'RES_Hatta':    {'lat': 24.81, 'lon': 56.13, 'type': 'storage_reservoir', 'emirate': 'Emirate_2', 'base_head': 130.0},
    }
    for node_id, attrs in reservoirs.items():
        G.add_node(node_id, **attrs)
        
    # 2. Add 100 Distribution Zone Nodes (DMAs)
    zones_per_emirate = [25, 22, 16, 9, 8, 10, 10]
    zone_nodes = []
    
    for e_idx, n_z in enumerate(zones_per_emirate):
        e_name = f"Emirate_{e_idx+1}"
        for z_idx in range(n_z):
            z_id = f"Zone_{e_idx+1}_{z_idx+1:02d}"
            # Disperse around desalination node of respective Emirate
            desal_ref = [k for k, v in desal_plants.items() if v['emirate'] == e_name][0]
            ref_lat = desal_plants[desal_ref]['lat']
            ref_lon = desal_plants[desal_ref]['lon']
            
            lat = ref_lat + np.random.normal(0, 0.15)
            lon = ref_lon + np.random.normal(0, 0.15)
            
            G.add_node(z_id, lat=lat, lon=lon, type='distribution_zone', emirate=e_name, base_head=50.0 + np.random.uniform(0, 20.0))
            zone_nodes.append(z_id)
            
    # 3. Build Transmission Corridors (Trunk Pipelines: Diameter 1200 mm - 1600 mm)
    # Coastal transmission spine connecting all desalination plants
    desal_keys = list(desal_plants.keys())
    for i in range(len(desal_keys) - 1):
        u, v = desal_keys[i], desal_keys[i+1]
        dist_km = np.sqrt((G.nodes[u]['lat'] - G.nodes[v]['lat'])**2 + (G.nodes[u]['lon'] - G.nodes[v]['lon'])**2) * 111.0
        G.add_edge(u, v, pipe_type='transmission_trunk', diameter_mm=1400.0, length_km=dist_km, roughness_hw=130.0)
        
    # Strategic inland transmission (Shuweihat -> Liwa, Taweelah -> Al Ain, Fujairah -> Dubai/Northern)
    G.add_edge('SRC_Shuweihat', 'RES_Liwa_ASR', pipe_type='transmission_trunk', diameter_mm=1600.0, length_km=145.0, roughness_hw=140.0)
    G.add_edge('SRC_Taweelah', 'RES_AlAin', pipe_type='transmission_trunk', diameter_mm=1200.0, length_km=130.0, roughness_hw=135.0)
    G.add_edge('SRC_Fujairah', 'RES_Hatta', pipe_type='transmission_trunk', diameter_mm=1200.0, length_km=65.0, roughness_hw=135.0)
    G.add_edge('RES_Hatta', 'SRC_JebelAli', pipe_type='transmission_trunk', diameter_mm=1200.0, length_km=105.0, roughness_hw=135.0)
    
    # 4. Connect Distribution Zones (Sub-transmission & Distribution Mains: 300 mm - 800 mm)
    # For each Emirate, connect zones to local sources and create loop topology between adjacent zones
    for e_idx in range(7):
        e_name = f"Emirate_{e_idx+1}"
        e_zones = [n for n in zone_nodes if G.nodes[n]['emirate'] == e_name]
        e_desals = [n for n in desal_plants if desal_plants[n]['emirate'] == e_name]
        
        # Connect primary zones to local desal plant
        for z in e_zones[:max(2, len(e_zones)//4)]:
            for d in e_desals:
                dist_km = np.sqrt((G.nodes[z]['lat'] - G.nodes[d]['lat'])**2 + (G.nodes[z]['lon'] - G.nodes[d]['lon'])**2) * 111.0
                G.add_edge(d, z, pipe_type='sub_transmission', diameter_mm=800.0, length_km=dist_km, roughness_hw=120.0)
                
        # Connect zones locally via nearest neighbors (dual-fed loop network)
        coords = np.array([[G.nodes[z]['lat'], G.nodes[z]['lon']] for z in e_zones])
        from scipy.spatial.distance import cdist
        dists = cdist(coords, coords)
        
        for i in range(len(e_zones)):
            # 2 nearest neighbors within the emirate to form loop
            nearest = np.argsort(dists[i])[1:3]
            for j in nearest:
                u, v = e_zones[i], e_zones[j]
                if not G.has_edge(u, v):
                    dist_km = dists[i, j] * 111.0
                    G.add_edge(u, v, pipe_type='distribution_main', diameter_mm=400.0, length_km=max(0.5, dist_km), roughness_hw=110.0)
                    
    # Inter-Emirate boundary zone connections (simulating cross-border municipal supply)
    G.add_edge('Zone_1_25', 'Zone_2_01', pipe_type='inter_emirate_feeder', diameter_mm=600.0, length_km=12.0, roughness_hw=120.0)
    G.add_edge('Zone_2_22', 'Zone_3_01', pipe_type='inter_emirate_feeder', diameter_mm=600.0, length_km=8.5, roughness_hw=120.0)
    G.add_edge('Zone_3_16', 'Zone_4_01', pipe_type='inter_emirate_feeder', diameter_mm=500.0, length_km=6.0, roughness_hw=120.0)
    
    return G

def export_epanet_inp(G: nx.Graph, filepath: str = "/content/pipeline_network_topology.inp"):
    """
    Exports the NetworkX pipeline topology into industry-standard EPANET .inp format.
    """
    with open(filepath, 'w') as f:
        f.write("[TITLE]\n")
        f.write("UAE 7-Emirates 100-Zone Water Transmission and Distribution Network Topology\n\n")
        
        f.write("[JUNCTIONS]\n")
        f.write(";ID               Elevation  Demand     Pattern\n")
        for node, d in G.nodes(data=True):
            if d.get('type') != 'desal_plant':
                elev = d.get('base_head', 50.0) - 20.0
                f.write(f" {node:<16} {elev:<10.2f} 100.0      1\n")
                
        f.write("\n[RESERVOIRS]\n")
        f.write(";ID               Head       Pattern\n")
        for node, d in G.nodes(data=True):
            if d.get('type') == 'desal_plant':
                head = d.get('base_head', 90.0)
                f.write(f" {node:<16} {head:<10.2f}\n")
                
        f.write("\n[PIPES]\n")
        f.write(";ID       Node1            Node2            Length      Diameter  Roughness Status\n")
        for idx, (u, v, d) in enumerate(G.edges(data=True)):
            pipe_id = f"P_{idx+1:04d}"
            length_m = d.get('length_km', 5.0) * 1000.0
            diam_mm = d.get('diameter_mm', 400.0)
            c_hw = d.get('roughness_hw', 120.0)
            f.write(f" {pipe_id:<8} {u:<16} {v:<16} {length_m:<11.1f} {diam_mm:<9.1f} {c_hw:<9.1f} Open\n")
            
        f.write("\n[COORDINATES]\n")
        f.write(";Node             X-Coord         Y-Coord\n")
        for node, d in G.nodes(data=True):
            # lon as X, lat as Y
            f.write(f" {node:<16} {d.get('lon', 55.0):<15.5f} {d.get('lat', 25.0):<15.5f}\n")
            
        f.write("\n[END]\n")
    print(f"[+] Exported EPANET network file to: {filepath}")

def export_hydraulic_matrices(G: nx.Graph, zone_only: bool = True, output_dir: str = "/content"):
    """
    Computes and exports:
    1. Weighted Hydraulic Adjacency Matrix (W_hydraulic)
    2. Graph Laplacian Matrix (L = D - W) for Bayesian Spatial Prior
    """
    if zone_only:
        nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'distribution_zone']
        nodes = sorted(nodes)
        subG = G.subgraph(nodes).copy()
    else:
        nodes = sorted(list(G.nodes()))
        subG = G
        
    N = len(nodes)
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    
    # Hydraulic conductivity weight: w_ij = D^2.63 / L^0.54 (Hazen-Williams proportional capacity)
    W = np.zeros((N, N), dtype=float)
    
    # Distance / shortest path on full graph for zone-to-zone hydraulic connectivity
    # Using reciprocal of hydraulic resistance as weight
    for u, v, d in G.edges(data=True):
        if u in node_to_idx and v in node_to_idx:
            i, j = node_to_idx[u], node_to_idx[v]
            diam = d.get('diameter_mm', 400.0) / 1000.0 # in meters
            length = max(0.1, d.get('length_km', 1.0))  # in km
            cond = (diam**2.63) / (length**0.54)
            W[i, j] = cond
            W[j, i] = cond
            
    # Degree matrix and Graph Laplacian
    degrees = np.sum(W, axis=1)
    L = np.diag(degrees) - W
    
    adj_df = pd.DataFrame(W, index=nodes, columns=nodes)
    lap_df = pd.DataFrame(L, index=nodes, columns=nodes)
    
    adj_path = os.path.join(output_dir, "pipeline_hydraulic_adjacency.csv")
    lap_path = os.path.join(output_dir, "pipeline_graph_laplacian.csv")
    
    adj_df.to_csv(adj_path)
    lap_df.to_csv(lap_path)
    
    print(f"[+] Exported Hydraulic Adjacency Matrix ({N}x{N}) to: {adj_path}")
    print(f"[+] Exported Hydraulic Graph Laplacian ({N}x{N}) to: {lap_path}")
    return nodes, W, L

if __name__ == '__main__':
    print("=" * 80)
    print("GENERATING UAE WATER PIPELINE NETWORK TOPOLOGY")
    print("=" * 80)
    
    G = build_uae_water_pipeline_topology()
    print(f"Total Network Nodes : {G.number_of_nodes()} (9 Desal Plants, 3 Reservoirs, 100 Zones)")
    print(f"Total Pipeline Edges: {G.number_of_edges()} (Trunk Corridors, Inter-Emirate Feeders, Local Loops)")
    
    export_epanet_inp(G, "/content/pipeline_network_topology.inp")
    export_hydraulic_matrices(G, zone_only=True, output_dir="/content")
    print("=" * 80)
