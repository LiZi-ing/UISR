"""Authorized explicit lexicographic rule; not original CUDA tie behavior."""
import torch
from .network import StreamingPSRN

def sanitize(loss):
    result=loss.clone()
    result[torch.isnan(result)]=float('inf')
    result[torch.isinf(result)]=float('inf')
    return result

@torch.no_grad()
def lexicographic_topk(loss,global_indices,k):
    """Ascending (native sanitized MSE, global index), no epsilon/precision change.

    Caller supplies unique original global IDs. Stable index ordering followed by
    stable value ordering implements the two-key ordering exactly, including Inf.
    """
    if loss.ndim!=1 or global_indices.shape!=loss.shape:raise ValueError('1D matching vectors required')
    if not 0<=k<=len(loss):raise ValueError('invalid k')
    if global_indices.dtype!=torch.long:raise TypeError('global IDs must be int64')
    clean=sanitize(loss)
    by_index=torch.argsort(global_indices,stable=True)
    by_loss=torch.argsort(clean[by_index],stable=True)[:k]
    selected=by_index[by_loss]
    return clean[selected],global_indices[selected]

class GlobalTopK:
    def __init__(self,k,device,dtype=torch.float32):
        if k<=0:raise ValueError('k must be positive')
        self.k=k;self.values=torch.empty(0,device=device,dtype=dtype)
        self.indices=torch.empty(0,device=device,dtype=torch.long);self.covered=0
    def update(self,loss,global_indices):
        self.values,self.indices=lexicographic_topk(torch.cat((self.values,loss)),torch.cat((self.indices,global_indices)),min(self.k,len(self.values)+len(loss)))
        self.covered+=len(loss)

class DeterministicStreamingPSRN(StreamingPSRN):
    @torch.no_grad()
    def competing_topk(self,x,y,k,chunk_size=1_000_000):
        if chunk_size<=0:raise ValueError('chunk_size must be positive')
        competition=GlobalTopK(k,x.device,x.dtype)
        for lo,loss in self.loss_blocks(x,y,chunk_size):
            competition.update(loss,torch.arange(lo,lo+len(loss),device=x.device,dtype=torch.long))
        return competition.values,competition.indices,competition.covered
