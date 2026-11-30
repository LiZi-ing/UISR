"""Observational timings over native callable boundaries, without RNG calls."""
import time,functools
import torch
class StageMonitor:
 def __init__(self):self.samples=[];self.patches=[]
 def timed(self,owner,name,stage,device_check=False):
  original=getattr(owner,name);self.patches.append((owner,name,original))
  @functools.wraps(original)
  def wrapped(*args,**kwargs):
   devices=None
   if device_check:
    net,x,y=args[:3];devices=dict(input=str(x.device),target=str(y.device),model_native_device=str(net.device),registered_tensor_devices=sorted({str(t.device) for m in net.modules() for t in vars(m).values() if isinstance(t,torch.Tensor)}))
    assert str(x.device)==str(y.device)=='cuda:0' and all(d=='cuda:0' for d in devices['registered_tensor_devices'])
    torch.cuda.synchronize()
   start=time.perf_counter();ok=False
   try:value=original(*args,**kwargs);ok=True;return value
   finally:
    if device_check:torch.cuda.synchronize()
    self.samples.append(dict(stage=stage,wall_seconds=time.perf_counter()-start,completed=ok,actual_devices=devices))
  setattr(owner,name,wrapped)
 def restore(self):
  for owner,name,original in reversed(self.patches):setattr(owner,name,original)
  self.patches=[]
