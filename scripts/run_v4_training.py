import sys
from pathlib import Path

# =========================
# FIX PATH (important)
# =========================
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from src.models.v4_teacher_fusion import build_final_teacher
from src.loss.v4_losses import total_loss


# =========================
# SAFE GRAPH-FRIENDLY MODEL
# =========================
class V4Model(torch.nn.Module):
    def __init__(self, in_dim=16, hidden=32, out_dim=3):
        super().__init__()
        self.encoder = torch.nn.Linear(in_dim, hidden)
        self.classifier = torch.nn.Linear(hidden, out_dim)

    def forward(self, x, adj):
        # adj is ignored in this lightweight version (safe fallback)
        h = torch.relu(self.encoder(x))
        logits = self.classifier(h)
        return h, logits


# =========================
# TRAIN FUNCTION
# =========================
def train_v4(
    model,
    data,
    spectral_probs,
    ppdsc_probs,
    optimizer,
    epochs=100,
    alpha=0.6
):

    model.train()

    adj = data.adj
    x = data.x

    for epoch in range(epochs):

        optimizer.zero_grad()

        # forward
        embeddings, logits = model(x, adj)

        # teacher fusion
        teacher = build_final_teacher(
            spectral_probs,
            ppdsc_probs,
            alpha=alpha
        )

        # loss
        loss, logs = total_loss(
            student_logits=logits,
            teacher_probs=teacher,
            adj=adj,
            embeddings=embeddings
        )

        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(
                f"[Epoch {epoch}] "
                f"Loss={loss.item():.4f} | "
                f"KD={logs['kd']:.4f} | "
                f"Entropy={logs['entropy']:.4f} | "
                f"Modularity={logs['modularity']:.4f}"
            )

    return model


# =========================
# MAIN
# =========================
def main():

    print("🚀 Starting V4 training...")

    # dummy data (replace later with real loader)
    class Data:
        x = torch.randn(100, 16)
        adj = torch.eye(100)

    data = Data()

    spectral_probs = torch.randn(100, 3)
    ppdsc_probs = torch.randn(100, 3)

    model = V4Model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    train_v4(
        model=model,
        data=data,
        spectral_probs=spectral_probs,
        ppdsc_probs=ppdsc_probs,
        optimizer=optimizer,
        epochs=50,
        alpha=0.6
    )


if __name__ == "__main__":
    main()