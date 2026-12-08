"""Explicit per-process numerical options, recorded in the run configuration."""
import torch

_COMPILE_MODES=('default','reduce-overhead','max-autotune','max-autotune-no-cudagraphs')

def configure_performance(model,cfg):
    options=cfg.get('performance',{})
    precision=options.get('float32_matmul_precision','highest')
    if precision not in ('highest','high'):raise ValueError('Unsupported matmul precision')
    torch.set_float32_matmul_precision(precision)
    allow_tf32=bool(options.get('allow_tf32',precision=='high'))
    torch.backends.cuda.matmul.allow_tf32=allow_tf32
    torch.backends.cudnn.allow_tf32=allow_tf32
    for module in model.modules():
        if hasattr(module,'vectorized_embeddings'):
            module.vectorized_embeddings=bool(options.get('vectorized_embeddings',False))
    if hasattr(model,'cpu_layout_decode'):
        model.cpu_layout_decode=bool(options.get('cpu_layout_decode',True))
    if hasattr(model,'enable_compiled_encoder'):
        compile_encoder=bool(options.get('compile_encoder',False))
        compile_mode=options.get('compile_mode','default')
        if compile_mode not in _COMPILE_MODES:raise ValueError(f'Unsupported compile_mode: {compile_mode}')
        compile_dynamic=bool(options.get('compile_dynamic',True))
        model.enable_compiled_encoder(compile_encoder,mode=compile_mode,dynamic=compile_dynamic)
