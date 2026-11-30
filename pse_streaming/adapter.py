"""Opt-in PSE evaluator; original modules and historical prototypes untouched."""
import importlib.util
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
import torch
from .topk import DeterministicStreamingPSRN, GlobalTopK

# Private module globals make the constructor substitution local to this adapter.
# No edits/patches to model.regressor, model.models or GP modules.
_name='model._pse_streaming_upstream'
if _name not in sys.modules:
    spec=importlib.util.spec_from_file_location(_name,Path(__file__).resolve().parents[1]/'model/regressor.py')
    private=importlib.util.module_from_spec(spec)
    sys.modules[_name]=private
    try:spec.loader.exec_module(private)
    except BaseException:
        del sys.modules[_name]
        raise
    private.PSRN=DeterministicStreamingPSRN
else:
    private=sys.modules[_name]


@contextmanager
def _material_chunk_indices(net, layer, func, base, start, stop, device):
    """Reuse only deterministic indices across rows of this exact chunk.

    Lifetime is one chunk on one network/layer/DR configuration. No candidate
    values, losses or cross-GP state are retained. block() still constructs its
    original arange and performs the original arithmetic in original row order.
    """
    original = layer.indices
    had_override = 'indices' in vars(layer)
    cached = {}
    identity = (id(net), id(layer), net.n_variables, net.n_symbol_layers,
                tuple(net.operators), layer.in_dim, base, start, stop, str(device),
                tuple((id(m), m.dr_mask.data_ptr(), m.dr_mask._version)
                      for m in net.list if hasattr(m, 'dr_mask')))

    def indices(operator, local, target_device):
        key = (identity, type(operator), operator.is_directed,
               str(target_device), local.dtype, local.numel())
        if operator is not func or str(target_device) != str(device) or local.numel() != stop-start:
            raise RuntimeError('Material index-cache chunk identity mismatch')
        if key not in cached:
            cached[key] = original(operator, local, target_device)
        return cached[key]

    layer.indices = indices
    try:
        yield
    finally:
        if had_override:
            layer.indices = original
        else:
            del layer.indices
        cached.clear()


class StreamingRegressor(private.PSRN_Regressor):
    """Original fit/fit_one/GP/Pareto/Feedback, opt-in streaming evaluation."""
    def __init__(self,*args,chunk_size=1_000_000,**kwargs):
        if chunk_size<=0:raise ValueError('chunk_size must be positive')
        self.chunk_size=chunk_size
        self.last_evaluation=None
        super().__init__(*args,**kwargs)

    @torch.no_grad()
    def get_best_expr_and_MSE_topk(self,X,Y,n_top):
        self.fitted_expr_c_set=set()
        values,ids,coverage=evaluate(self.net,X,Y,n_top,self.chunk_size)
        self.last_evaluation=coverage
        expressions=[self.net.get_expr(round(i)) for i in ids.tolist()]
        return expressions,values.tolist()

@torch.no_grad()
def evaluate(net,X,Y,k,chunk_size=1_000_000,intervals=None):
    """Full coverage by default. intervals is ONLY for explicitly bounded audits.

    Returns metadata to prevent bounded evaluations being mistaken for full runs.
    Native row order, float32 accumulation and sanitization are retained.
    """
    if X.dtype!=torch.float32 or Y.dtype!=torch.float32:raise TypeError('Native float32 inputs required')
    if X.requires_grad or Y.requires_grad:raise ValueError('Inference inputs required')
    if len(X)==0 or chunk_size<=0 or not 0<k<=net.out_dim:raise ValueError('Invalid evaluation dimensions')
    if X.ndim!=2 or X.shape[1]!=net.n_variables or Y.shape!=(len(X),1):raise ValueError('Native input shape mismatch')
    full=intervals is None
    requested=[(0,net.out_dim)] if full else list(intervals)
    previous=0
    for lo,hi in requested:
        if not (previous<=lo<hi<=net.out_dim):raise ValueError('Intervals must be ordered, disjoint and in bounds')
        previous=hi
    rows=net.prefix(X);last=net.list[-1];selector=GlobalTopK(k,X.device,X.dtype)
    material_cache = (tuple(net.operators) ==
        ('Add','Sub','Mul','Div','Pow2','Sqrt','Log','Exp'))
    visited=[];operator_counts={f.__class__.__name__:0 for f in last.list}
    for func,base,lo,hi in last.blocks(chunk_size):
        for a,b in requested:
            start=max(a,lo);stop=min(b,hi)
            if start>=stop:continue
            total=torch.zeros((1,stop-start),device=X.device)
            context = (_material_chunk_indices(net,last,func,base,start,stop,X.device)
                       if material_cache and not func.is_unary else nullcontext())
            with context:
                for i,h in enumerate(rows):
                    out=last.block(h,func,base,start,stop);diff=out-Y[i];square=diff**2;total+=square
                    del out,diff,square
            mean=(total/len(rows)).reshape(-1)
            mean[torch.isnan(mean)]=float('inf');mean[torch.isinf(mean)]=float('inf')
            selector.update(mean,torch.arange(start,stop,device=X.device,dtype=torch.long))
            visited.append((start,stop));operator_counts[func.__class__.__name__]+=stop-start
            del mean,total
    expected=sum(b-a for a,b in requested)
    if selector.covered!=expected:raise RuntimeError('Coverage count mismatch')
    cursor=0
    if full:
        for a,b in visited:
            if a!=cursor:raise RuntimeError('Missing or duplicate global candidates')
            cursor=b
        if cursor!=net.out_dim:raise RuntimeError('Incomplete final coverage')
    if selector.covered<k:raise ValueError('Bounded audit contains fewer candidates than k')
    metadata={'total_channels':net.out_dim,'processed_channels':selector.covered,'full_coverage':full,'intervals':visited,'operator_counts':operator_counts,'tie_rule':'native sanitized MSE ascending, original global index ascending'}
    return selector.values,selector.indices,metadata
