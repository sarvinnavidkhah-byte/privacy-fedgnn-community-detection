"""Federated server."""
from src.federated.fedavg import average_state_dicts
from src.federated.attention_aggregation import softmax_negative_losses


class FederatedServer:
    def __init__(self, global_model):
        self.global_model = global_model

    def state_dict(self):
        return self.global_model.state_dict()

    def aggregate(self, client_states: list[dict], losses: list[float] | None = None, use_attention: bool = False):
        weights = softmax_negative_losses(losses) if use_attention and losses is not None else None
        new_state = average_state_dicts(client_states, weights)
        self.global_model.load_state_dict(new_state)
        return weights

# Run command:
# No direct run command needed.
