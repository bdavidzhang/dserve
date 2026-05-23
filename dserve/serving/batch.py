"""Continuous batcher.

Holds in-flight Sequences; each tick gathers active sequences into one forward
step and distributes resulting tokens back to per-request queues.
"""
