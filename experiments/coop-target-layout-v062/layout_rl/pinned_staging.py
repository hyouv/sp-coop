"""Reusable pinned staging leases, recycled only after their H2D event completes."""
from queue import SimpleQueue,Empty
import torch

class PinnedStaging:
    def __init__(self):self.free=SimpleQueue();self.pending=[]
    def pin(self,obj):
        try:lease=self.free.get_nowait()
        except Empty:lease={}
        def visit(value,path=()):
            if isinstance(value,torch.Tensor):
                key=(path,value.dtype)
                if key not in lease or lease[key].numel()<value.numel():
                    lease[key]=torch.empty(value.numel(),dtype=value.dtype,pin_memory=True)
                target=lease[key][:value.numel()].view(value.shape)
                target.copy_(value);return target
            if isinstance(value,dict):return {k:visit(v,path+(k,)) for k,v in value.items()}
            if isinstance(value,(list,tuple)):
                values=[visit(v,path+(i,)) for i,v in enumerate(value)]
                return tuple(values) if isinstance(value,tuple) else values
            return value
        return visit(obj),lease
    def track(self,event,lease):self.pending.append((event,lease))
    def reclaim(self):
        pending=[]
        for event,lease in self.pending:
            if event.query():self.free.put(lease)
            else:pending.append((event,lease))
        self.pending=pending
