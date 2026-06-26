import torch
import torch.nn.functional as F


def kl_div_loss(student_logits, teacher_probs):
    student_log_probs = F.log_softmax(student_logits, dim=1)
    return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")


def entropy_loss(probs):
    return -torch.mean(torch.sum(probs * torch.log(probs + 1e-8), dim=1))


def modularity_regularization(adj, embeddings):
    """
    ساده‌شده modularity proxy
    """
    sim = torch.mm(embeddings, embeddings.T)
    return -(adj * sim).mean()


def total_loss(student_logits,
               teacher_probs,
               adj,
               embeddings,
               lambda_kd=0.5,
               lambda_ent=0.1,
               lambda_mod=0.05):

    probs = F.softmax(student_logits, dim=1)

    loss_kd = kl_div_loss(student_logits, teacher_probs)
    loss_ent = entropy_loss(probs)
    loss_mod = modularity_regularization(adj, embeddings)

    loss = (
        lambda_kd * loss_kd +
        lambda_ent * loss_ent +
        lambda_mod * loss_mod
    )

    return loss, {
        "kd": loss_kd.item(),
        "entropy": loss_ent.item(),
        "modularity": loss_mod.item()
    }