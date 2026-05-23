"""Pipeline-parallel single-token forward pass.

Each rank holds a contiguous slab of transformer layers.
Activations flow rank 0 → 1 → ... → N-1 → (logits back to rank 0).
"""
