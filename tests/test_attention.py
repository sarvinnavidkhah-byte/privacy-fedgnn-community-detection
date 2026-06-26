from src.federated.attention_aggregation import attention_weights_from_losses


def test_attention_weights_sum_to_one():
    weights = attention_weights_from_losses(
        losses=[1.0, 2.0, 3.0],
        client_sizes=[10, 10, 10],
    )

    assert abs(sum(weights) - 1.0) < 1e-6
    assert len(weights) == 3


def test_lower_loss_gets_higher_weight():
    weights = attention_weights_from_losses(
        losses=[1.0, 3.0],
        client_sizes=[10, 10],
    )

    assert weights[0] > weights[1]


# Run command:
# python -m pytest tests\test_attention.py -v
