"""Simulated secure aggregation.

This is not real cryptography. It only mirrors the interface of secure aggregation
for experimental reporting.
"""


def secure_sum_sim(updates: list[dict]) -> dict:
    if not updates:
        return {}
    result = {k: v.clone() for k, v in updates[0].items()}
    for update in updates[1:]:
        for k, v in update.items():
            result[k] += v
    return result

# Run command:
# No direct run command needed.
