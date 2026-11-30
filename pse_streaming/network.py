"""Experimental final-layer streaming. Not connected to GP; tie parity unproved."""
import bisect
import torch
from torch import nn
from model.models import PSRN, SymbolLayer, DRLayer

class LazySymbolLayer(SymbolLayer):
    def init_offset(self, device):
        # Source get_offset_tensor enumerates row i, columns i..n-1.
        self.row_starts = [i*self.in_dim-i*(i-1)//2 for i in range(self.in_dim+1)]
    def get_op_and_offset(self,index):
        ends=self.get_out_dim_cum_ls();op=bisect.bisect_right(ends,index)
        local=index-(ends[op-1] if op else 0);func=self.list[op]
        if func.is_unary: offset=[local,self.in_dim]
        elif func.is_directed: offset=list(divmod(local,self.in_dim))
        else:
            row=bisect.bisect_right(self.row_starts,local)-1
            offset=[row,row+local-self.row_starts[row]]
        return func.operator,offset
    def forward(self,x):
        raise RuntimeError('Final full output disabled; call StreamingPSRN.loss_blocks')
    def blocks(self,chunk_size):
        start=0
        for func,end in zip(self.list,self.get_out_dim_cum_ls()):
            for lo in range(start,end,chunk_size):yield func,start,lo,min(lo+chunk_size,end)
            start=end
    def indices(self,func,local,device):
        q=torch.tensor(local,dtype=torch.long,device=device) if isinstance(local,list) else local
        if func.is_directed:return q//self.in_dim,q%self.in_dim
        starts=torch.tensor(self.row_starts,device=device,dtype=torch.long)
        i=torch.searchsorted(starts,q,right=True)-1
        return i,i+q-starts[i]
    def block(self,x,func,base,lo,hi):
        if func.is_unary:return func(x[:,lo-base:hi-base])
        q=torch.arange(lo-base,hi-base,device=x.device,dtype=torch.long)
        i,j=self.indices(func,q,x.device);a=x[:,i];b=x[:,j]
        name=func.__class__.__name__
        if name=='Add':return a+b
        if name=='Mul':return a*b
        if name in ('Sub','SemiSub'):return a-b
        if name in ('Div','SemiDiv'):return a/b
        # Native Pow is a directed Cartesian product, with the same row-major
        # base/exponent indices as model.functions.Pow. This is the numerical
        # primitive only; material exponent admissibility is a separate gate.
        if name=='Pow':return torch.pow(a,b)
        raise NotImplementedError(name)

class StreamingPSRN(PSRN):
    def __init__(self,n_variables,operators,n_symbol_layers,dr_mask,device='cuda'):
        nn.Module.__init__(self)
        self.device=device;self.n_variables=n_variables;self.operators=operators
        self.n_symbol_layers=n_symbol_layers;self.use_dr_mask=dr_mask is not None
        self.list=nn.ModuleList()
        for i in range(n_symbol_layers):
            if self.use_dr_mask and i==n_symbol_layers-1:
                self.list.append(DRLayer(self.list[-1].out_dim,dr_mask.to(device),device))
            n=n_variables if i==0 else self.list[-1].out_dim
            cls=LazySymbolLayer if i==n_symbol_layers-1 else SymbolLayer
            self.list.append(cls(n,operators,device))
        self.out_dim=self.list[-1].out_dim;self.current_expr_ls=[]
    @torch.no_grad()
    def prefix(self,x):
        rows=[]
        for row in x:
            h=row.reshape(1,-1)
            for layer in self.list[:-1]:h=layer(h)
            rows.append(h)
        return rows
    @torch.no_grad()
    def loss_blocks(self,x,y,chunk_size=1_000_000):
        if x.requires_grad or y.requires_grad:raise ValueError('Inference-only interface')
        rows=self.prefix(x);last=self.list[-1]
        for func,base,lo,hi in last.blocks(chunk_size):
            total=torch.zeros((1,hi-lo),device=x.device)
            for i,h in enumerate(rows):
                out=last.block(h,func,base,lo,hi)
                diff=out-y[i];square=diff**2;total+=square
            mean=(total/len(rows)).reshape(-1)
            mean[torch.isnan(mean)]=float('inf');mean[torch.isinf(mean)]=float('inf')
            yield lo,mean
    @torch.no_grad()
    def competing_topk(self,x,y,k,chunk_size=1_000_000):
        # All candidates participate. Exact values for distinct losses; tied index
        # parity with the full-length CUDA torch.topk is explicitly NOT guaranteed.
        values=torch.empty(0,device=x.device);indices=torch.empty(0,device=x.device,dtype=torch.long)
        covered=0
        for lo,loss in self.loss_blocks(x,y,chunk_size):
            ids=torch.arange(lo,lo+len(loss),device=x.device)
            candidates=torch.cat((values,loss));candidate_ids=torch.cat((indices,ids))
            values,selected=torch.topk(candidates,min(k,len(candidates)),largest=False,sorted=True)
            indices=candidate_ids[selected];covered+=len(loss)
        return values,indices,covered
