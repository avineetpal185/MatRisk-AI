import os
import pandas as pd
import torch
from torch_geometric.data import Data
from pymatgen.core import Composition
from pymatgen.core.periodic_table import Element


# ==========================================
# ELEMENT FEATURES
# ==========================================

import math


def safe_value(value, default=0.0):

    if value is None:
        return default

    try:
        value = float(value)

        if math.isfinite(value):
            return value

        return default

    except (TypeError, ValueError):
        return default


def get_element_features(element):

    return [
        safe_value(element.Z),
        safe_value(element.atomic_mass),
        safe_value(element.X),
        safe_value(element.row),
        safe_value(element.group),
    ]

# ==========================================
# CREATE GRAPH FROM FORMULA
# ==========================================

def formula_to_graph(formula):

    composition = Composition(formula)

    elements = list(composition.elements)

    # -----------------------------
    # Create node features
    # -----------------------------

    node_features = []

    for element in elements:

        features = get_element_features(element)

        node_features.append(features)

    x = torch.tensor(
        node_features,
        dtype=torch.float
    )

    # -----------------------------
    # Create edges
    # -----------------------------

    edge_list = []

    num_elements = len(elements)

    for i in range(num_elements):

        for j in range(num_elements):

            if i != j:

                edge_list.append([i, j])

    # If only one element exists
    if len(edge_list) == 0:

        edge_index = torch.empty(
            (2, 0),
            dtype=torch.long
        )

    else:

        edge_index = torch.tensor(
            edge_list,
            dtype=torch.long
        ).t().contiguous()

    # -----------------------------
    # Create PyG Data object
    # -----------------------------

    graph = Data(
        x=x,
        edge_index=edge_index
    )

    return graph


# ==========================================
# TEST GRAPH CREATION
# ==========================================

if __name__ == "__main__":

    print("Testing Crystal Graph Builder...")

    test_formula = "Ta3Au3H2"

    graph = formula_to_graph(test_formula)

    print("\nFormula:", test_formula)

    print("Node feature shape:", graph.x.shape)

    print("Edge index shape:", graph.edge_index.shape)

    print("\nNode features:")
    print(graph.x)

    print("\nEdges:")
    print(graph.edge_index)

    print("\nCrystal Graph Builder working successfully!")