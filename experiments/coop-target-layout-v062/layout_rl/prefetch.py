"""Bounded RAM-only room decoding; only small descriptors use Windows pipes."""
from concurrent.futures import ProcessPoolExecutor
import gzip
from multiprocessing import get_context, shared_memory
import pickle
import struct
import numpy as np
import torch

def worker_init():
    torch.set_num_threads(1)

def numpy_payload(path, name, capacity):
    with gzip.open(path,'rb') as f:payload=pickle.load(f)
    def plain(x):
        if isinstance(x,torch.Tensor):return x.numpy()
        if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
        if isinstance(x,list):return [plain(v) for v in x]
        return x
    blob=pickle.dumps(plain(payload),protocol=5)
    if len(blob)>capacity:raise MemoryError(f'Room needs {len(blob)} bytes; reserved {capacity}; no data truncated')
    memory=shared_memory.SharedMemory(name=name)
    try:memory.buf[:len(blob)]=blob
    finally:memory.close()
    return len(blob)

def decoded_rows(buffer):
    payload=pickle.loads(buffer)
    def tensors(x):
        if isinstance(x,np.ndarray):return torch.from_numpy(x)
        if isinstance(x,dict):return {k:tensors(v) for k,v in x.items()}
        return x
    rows=[tensors(r) for r in payload['rows']]
    for i,row in enumerate(rows):row.update({k:torch.from_numpy(v[i]) for k,v in payload['common'].items()})
    return rows

class RoomPrefetch:
    def __init__(self,paths,blocks,*,start_block=0,workers=16,prefetch_blocks=4,max_bytes=3*2**30):
        self.paths=paths;self.blocks=blocks;self.next=start_block;self.depth=prefetch_blocks;self.pending={}
        self.max_bytes=max_bytes;self.reserved_bytes=0;self.peak_reserved_bytes=0;self.memories={}
        self.capacities=[]
        for path in paths:
            with open(path,'rb') as f:f.seek(-4,2);size=struct.unpack('<I',f.read(4))[0]
            # The NumPy pickle removes Torch wrappers; retain headroom and an
            # explicit size guard rather than ever truncating a room.
            self.capacities.append(size+1024*1024)
        if any(sum(self.capacities[i] for i in block)>max_bytes for block in blocks):
            raise MemoryError('One complete room block exceeds the RAM staging budget')
        self.pool=ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn'),initializer=worker_init)
        try:self._fill()
        except BaseException:self.close();raise
    def _fill(self):
        for block in range(self.next,min(len(self.blocks),self.next+self.depth)):
            if block in self.pending:continue
            needed=sum(self.capacities[i] for i in self.blocks[block])
            if self.reserved_bytes+needed>self.max_bytes:break
            tasks=[];self.pending[block]=tasks
            for i in self.blocks[block]:
                capacity=self.capacities[i];memory=shared_memory.SharedMemory(create=True,size=capacity)
                self.memories[memory.name]=memory;self.reserved_bytes+=capacity
                tasks.append((self.pool.submit(numpy_payload,self.paths[i],memory.name,capacity),memory))
            self.peak_reserved_bytes=max(self.peak_reserved_bytes,self.reserved_bytes)
    def _release(self,memory):
        self.reserved_bytes-=memory.size;self.memories.pop(memory.name)
        memory.close();memory.unlink()
    def take(self,block):
        if block!=self.next:raise ValueError('Prefetch order must match the deterministic training order')
        tasks=self.pending.pop(block);rows=[]
        for future,memory in tasks:
            rows.extend(decoded_rows(memory.buf[:future.result()]))
            self._release(memory)
        self.next+=1;self._fill()
        return rows
    def close(self):
        try:self.pool.shutdown(wait=True,cancel_futures=True)
        finally:
            for memory in list(self.memories.values()):self._release(memory)
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
