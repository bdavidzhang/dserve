"""FastAPI app — OpenAI-compatible /v1/chat/completions, /v1/models, /healthz.

Coordinator-only. Other ranks never expose this; they run the pipeline forward
loop and wait for activations.
"""
