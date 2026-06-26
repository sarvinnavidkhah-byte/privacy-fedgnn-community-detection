from typing import Dict, List
import torch


def clone_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in state_dict.items()
    }


def compute_state_update(
    local_state: Dict[str, torch.Tensor],
    global_state: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    return {
        key: local_state[key].detach().cpu() - global_state[key].detach().cpu()
        for key in global_state.keys()
    }


def aggregate_updates(
    updates: List[Dict[str, torch.Tensor]],
    weights: List[float],
) -> Dict[str, torch.Tensor]:
    """
    Weighted average of client model updates.
    """
    if len(updates) == 0:
        raise ValueError("updates cannot be empty.")

    if len(updates) != len(weights):
        raise ValueError("updates and weights must have same length.")

    total_weight = float(sum(weights))

    if total_weight <= 0:
        raise ValueError("total weight must be positive.")

    aggregated = {}

    for key in updates[0].keys():
        aggregated[key] = torch.zeros_like(updates[0][key].detach().cpu())

    for update, weight in zip(updates, weights):
        scale = float(weight) / total_weight

        for key in aggregated.keys():
            aggregated[key] += update[key].detach().cpu() * scale

    return aggregated


def apply_update_to_state(
    global_state: Dict[str, torch.Tensor],
    update: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    return {
        key: global_state[key].detach().cpu() + update[key].detach().cpu()
        for key in global_state.keys()
    }


# Run command:
# python scripts\run_fedgnn_ldp_karate.py
