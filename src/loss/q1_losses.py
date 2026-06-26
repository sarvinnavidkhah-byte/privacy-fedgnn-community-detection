import torch
import torch.nn.functional as F


# =========================
# 1. Contrastive Loss
# =========================
def contrastive_loss(z, labels, temperature=0.5):
    """
    z: embeddings [N, d]
    labels: pseudo labels (spectral or clustering)
    """

    z = F.normalize(z, dim=1)
    sim = torch.mm(z, z.T) / temperature

    labels = labels.view(-1, 1)
    mask_pos = torch.eq(labels, labels.T).float()

    exp_sim = torch.exp(sim)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

    loss = -(mask_pos * log_prob).sum() / (mask_pos.sum() + 1e-8)
    return loss


# =========================
# 2. KL Distillation
# =========================
def kd_loss(student_logits, teacher_probs):
    student_log = F.log_softmax(student_logits, dim=1)
    return F.kl_div(student_log, teacher_probs, reduction="batchmean")


# =========================
# 3. Entropy Sharpening
# =========================
def entropy_loss(probs):
    return -torch.mean(torch.sum(probs * torch.log(probs + 1e-8), dim=1))


# =========================
# 4. Graph Smoothness
# =========================
def graph_smoothness(z, adj):
    diff = z.unsqueeze(1) - z.unsqueeze(0)
    smooth = (adj.unsqueeze(-1) * diff.pow(2)).mean()
    return smooth


# =========================
# TOTAL LOSS (Q1)
# =========================
def total_q1_loss(student_logits,
                  embeddings,
                  teacher_probs,
                  pseudo_labels,
                  adj,
                  lambda_kd=0.5,
                  lambda_contrast=0.3,
                  lambda_entropy=0.1,
                  lambda_smooth=0.05):

    probs = F.softmax(student_logits, dim=1)

    loss_kd = kd_loss(student_logits, teacher_probs)
    loss_con = contrastive_loss(embeddings, pseudo_labels)
    loss_ent = entropy_loss(probs)
    loss_smooth = graph_smoothness(embeddings, adj)

    total = (
        lambda_kd * loss_kd +
        lambda_contrast * loss_con +
        lambda_entropy * loss_ent +
        lambda_smooth * loss_smooth
    )

    return total, {
        "kd": loss_kd.item(),
        "contrast": loss_con.item(),
        "entropy": loss_ent.item(),
        "smooth": loss_smooth.item()
    }