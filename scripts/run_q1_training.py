import torch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.loss.q1_losses import total_q1_loss
from src.models.q1_teacher import dynamic_teacher
from src.models.graph_refine import refine_graph


# =========================
# Dummy model wrapper (replace with your real model)
# =========================
class DummyModel(torch.nn.Module):
    def __init__(self, n_nodes, n_classes):
        super().__init__()
        self.linear = torch.nn.Linear(n_nodes, n_classes)

    def forward(self, x, adj):
        emb = torch.relu(self.linear(x))
        logits = self.linear(x)
        return emb, logits


# =========================
# TRAIN LOOP
# =========================
def train_q1(model, data, spectral, ppdsc, optimizer, epochs=100):

    x = data.x
    adj = data.adj

    for epoch in range(epochs):

        optimizer.zero_grad()

        embeddings, logits = model(x, adj)

        teacher = dynamic_teacher(
            spectral,
            ppdsc,
            epoch,
            epochs
        )

        adj_refined = refine_graph(adj, embeddings)

        loss, logs = total_q1_loss(
            student_logits=logits,
            embeddings=embeddings,
            teacher_probs=teacher,
            pseudo_labels=spectral.argmax(dim=1),
            adj=adj_refined
        )

        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f"[Epoch {epoch}] loss={loss.item():.4f}")


# =========================
# MAIN ENTRY POINT (FIX اصلی مشکل تو)
# =========================
def main():

    print("🚀 Starting Q1 training...")

    # fake data placeholder (replace with real loader)
    class Data:
        x = torch.randn(100, 16)
        adj = torch.eye(100)

    data = Data()

    spectral = torch.randn(100, 3)
    ppdsc = torch.randn(100, 3)

    model = DummyModel(16, 3)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    train_q1(
        model=model,
        data=data,
        spectral=spectral,
        ppdsc=ppdsc,
        optimizer=optimizer,
        epochs=50
    )


if __name__ == "__main__":
    main()