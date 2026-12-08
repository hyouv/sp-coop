"""Lossless pageable-RAM observations, decoded only for a training microbatch."""
import zlib
import numpy as np
import torch

from .inventory_codec import CONT_DIM

FIELDS = ('cat_ids', 'cont_feats', 'valid_mask')
BYTES_PER_TOKEN = 12 * 2 + CONT_DIM * 4 + 1


def pack_rollout_observation(cat, cont, valid):
    # int16 is the existing rollout categorical storage dtype; floats stay FP32.
    arrays = (cat.to(torch.int16).contiguous().numpy(),
              cont.to(torch.float32).contiguous().numpy(),
              valid.to(torch.bool).contiguous().numpy())
    n = len(arrays[0])
    if n % 5 or tuple(a.shape for a in arrays) != ((n, 12), (n, CONT_DIM), (n,)):
        raise ValueError('Invalid five-view rollout observation shape')
    return n, zlib.compress(b''.join(a.tobytes() for a in arrays), level=1)


def unpack_rollout_observation(packed):
    n, compressed = packed
    raw = bytearray(zlib.decompress(compressed))
    if not isinstance(n, int) or n <= 0 or n % 5 or len(raw) != n * BYTES_PER_TOKEN:
        raise ValueError('Corrupt rollout observation shape or length')
    # Each NumPy view owns a reference to this writable bytearray. No persistent
    # decompressed copy is cached in the trajectory, and no features are rounded.
    cont_offset = n * 24
    valid_offset = cont_offset + n * CONT_DIM * 4
    arrays = (np.frombuffer(raw, np.int16, count=n*12).reshape(n, 12),
              np.frombuffer(raw, np.float32, count=n*CONT_DIM, offset=cont_offset).reshape(n, CONT_DIM),
              np.frombuffer(raw, np.bool_, count=n, offset=valid_offset))
    return tuple(torch.from_numpy(a) for a in arrays)


def row_observation(row):
    if 'raw_observation' in row:return row['raw_observation']
    if 'packed_observation' in row:
        return unpack_rollout_observation(row['packed_observation'])
    return tuple(row[k] for k in FIELDS)


class RolloutArena:
    """Chunked pageable RAM; row views own their storage until PPO releases them.

    Variable inventory lengths are preserved. No views refer to reusable IPC or
    pinned staging buffers. Old compressed trajectories remain readable.
    """
    def __init__(self,chunk_bytes=64*1024*1024):
        self.chunk_tokens=max(1,chunk_bytes//BYTES_PER_TOKEN)
        self.chunks=[];self.offset=0;self.capacity=0;self.bytes_used=0

    def append(self,cat,cont,valid):
        n=len(cat)
        if n<=0 or n%5 or tuple(x.shape for x in (cat,cont,valid))!=((n,12),(n,CONT_DIM),(n,)):
            raise ValueError('Invalid five-view rollout observation shape')
        if self.offset+n>self.capacity:
            self.capacity=max(n,self.chunk_tokens);self.offset=0
            self.chunks.append((torch.empty((self.capacity,12),dtype=torch.int16),
                torch.empty((self.capacity,CONT_DIM),dtype=torch.float32),torch.empty(self.capacity,dtype=torch.bool)))
        views=tuple(x[self.offset:self.offset+n] for x in self.chunks[-1])
        for dst,src in zip(views,(cat,cont,valid)):dst.copy_(torch.as_tensor(src))
        self.offset+=n;self.bytes_used+=n*BYTES_PER_TOKEN
        return views
