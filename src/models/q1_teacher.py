import torch
import torch.nn.functional as F


def dynamic_teacher(spectral, ppdsc, epoch, max_epoch):
    """
    α decay: from spectral → ppdsc refinement
    """

    alpha = 0.8 * (1 - epoch / max_epoch) + 0.2

    teacher = alpha * spectral + (1 - alpha) * ppdsc
    teacher = F.softmax(teacher, dim=1)

    return teacher