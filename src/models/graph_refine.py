import torch


def refine_graph(adj, embeddings, threshold=0.5):
    """
    reconstruct adjacency based on similarity
    """

    sim = torch.mm(embeddings, embeddings.T)
    sim = (sim - sim.min()) / (sim.max() - sim.min() + 1e-8)

    new_adj = adj * (sim > threshold).float()
    return new_adj