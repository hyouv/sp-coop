"""Explicit per-process numerical options, recorded in the run configuration."""
import torch

_COMPILE_MODES=('default','reduce-overhead','max-autotune','max-autotune-no-cudagraphs')

def resolve_devices(device,cfg=None,explicit_devices=None):
    if explicit_devices is not None:
        if isinstance(explicit_devices,str):
            devs=[d.strip() for d in explicit_devices.split(',') if d.strip()]
        else:
            devs=[str(d).strip() for d in explicit_devices if str(d).strip()]
        if not devs:raise ValueError('Empty devices list')
        return devs
    options=(cfg or {}).get('performance',{})
    if str(device).startswith('cuda') and options.get('multi_gpu',False) and torch.cuda.is_available() and torch.cuda.device_count()>=2:
        return [f'cuda:{i}' for i in range(torch.cuda.device_count())]
    return [str(device)]

def configure_performance(model,cfg):
    options=cfg.get('performance',{})
    precision=options.get('float32_matmul_precision','highest')
    if precision not in ('highest','high'):raise ValueError('Unsupported matmul precision')
    torch.set_float32_matmul_precision(precision)
    allow_tf32=bool(options.get('allow_tf32',precision=='high'))
    torch.backends.cuda.matmul.allow_tf32=allow_tf32
    torch.backends.cudnn.allow_tf32=allow_tf32
    if 'mha_fastpath' in options:
        torch.backends.mha.set_fastpath_enabled(bool(options['mha_fastpath']))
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
