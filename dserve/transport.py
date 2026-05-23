"""Thin send/recv wrappers over mlx.distributed.

Hides backend-specific peculiarities (ring's adjacent-only send/recv vs jaccl's
arbitrary send/recv) behind one API so the parallel forward code stays clean.
"""
