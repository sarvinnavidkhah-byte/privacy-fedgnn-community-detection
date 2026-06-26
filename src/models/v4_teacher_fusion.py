import torch
import torch.nn.functional as F


def soft_teacher_fusion(spectral_probs, ppdsc_probs, alpha=0.5):
    """
    Fusion of two teacher signals:
    spectral + ppdsc
    """
    return alpha * spectral_probs + (1 - alpha) * ppdsc_probs


def sharpen_distribution(probs, temperature=0.5):
    """
    optional: sharpen teacher distribution
    """
    probs = probs ** (1.0 / temperature)
    return probs / probs.sum(dim=1, keepdim=True)


def build_final_teacher(spectral, ppdsc, alpha=0.6, temp=0.7):
    teacher = soft_teacher_fusion(spectral, ppdsc, alpha)
    teacher = F.softmax(teacher, dim=1)
    teacher = sharpen_distribution(teacher, temp)
    return teacher