"""Graph visualization utilities."""
from pathlib import Path
import matplotlib.pyplot as plt
import networkx as nx


def plot_graph_with_labels(graph: nx.Graph, labels, output_path="outputs/figures/graph.png"):
    pos = nx.spring_layout(graph, seed=42)
    plt.figure(figsize=(6, 5))
    nx.draw_networkx(graph, pos=pos, node_color=labels, cmap="tab10", with_labels=False, node_size=120)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path

# Run command:
# No direct run command needed.
