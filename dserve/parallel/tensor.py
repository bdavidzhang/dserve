"""Tensor-parallel forward (Phase 2).

Each layer's weight matrices are sharded across ranks; all_reduce after
attention and MLP. Only viable on JACCL (Thunderbolt mesh).
"""
