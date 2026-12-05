"""Explicit per-process numerical options, recorded in the run configuration."""
import torch

def configure_performance(model,cfg):
    options=cfg.get('performance',{})
    precision=options.get('float32_matmul_precision','highest')
    if precision not in ('highest','high'):raise ValueError('Unsupported matmul precision')
    torch.set_float32_matmul_precision(precision)
    for module in model.modules():
        if hasattr(module,'vectorized_embeddings'):
            module.vectorized_embeddings=bool(options.get('vectorized_embeddings',False))
    if hasattr(model,'cpu_layout_decode'):
        model.cpu_layout_decode=bool(options.get('cpu_layout_decode',True))
