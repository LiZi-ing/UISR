"""Opt-in FIXED_BUDGET_V1, cooperative deadlines and whole-cycle commits.

No search/selection mathematics here. Incomplete native work is unwound and
never admitted. CUDA kernels / individual native calls are not forcibly killed;
remaining overrun is measured rather than claimed to be a hard real-time cap.
"""
import copy, hashlib, json, threading, time
from contextlib import contextmanager
LOCK=threading.Lock()
POLICY='FIXED_BUDGET_V1'
class BudgetStop(BaseException):pass

def pool_digest(pool):
    value={k:pool[k] for k in ('candidates','frontier','Train_SHA256','GP_resource_identity','run_id')}
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def verify_pool_certificate(pool,certificate):
    if not certificate or certificate.get('policy')!=POLICY:raise ValueError('Explicit complete-pool certificate required')
    if pool.get('stop_reason') not in ('CONVERGED','BUDGET_EXHAUSTED'):raise ValueError('Invalid fixed-budget search termination')
    rows=pool.get('convergence',[])
    if not pool.get('candidates') or not rows:raise ValueError('No complete nonempty candidate pool')
    if certificate.get('complete_cycles')!=len(rows) or rows[-1]['generation']!=certificate['complete_cycles']:raise ValueError('Whole-cycle commit mismatch')
    if not certificate.get('full_PSNR_completed') or not certificate.get('partial_topk_discarded'):raise ValueError('No full PSRN competition proof')
    if not 0<=certificate['commit_seconds']<=certificate['budget_seconds']:raise ValueError('Late pool cannot be admitted')
    if certificate.get('pool_digest')!=pool_digest(pool):raise ValueError('Committed pool identity mismatch')

class Controller:
    def __init__(self,seconds,clock=time.perf_counter,synchronize=None):
        if not isinstance(seconds,(int,float)) or seconds<=0:raise ValueError('Positive search budget required')
        self.seconds=float(seconds);self.clock=clock;self.synchronize=synchronize or (lambda:None)
        self.start=clock();self.active=True;self.stop_point=None;self.committed=None;self.full_evaluations=0;self.search_seconds=None
    def elapsed(self):return self.clock()-self.start
    def check(self,point,sync=False):
        if not self.active:return
        if sync:self.synchronize()
        if self.elapsed()>=self.seconds:self.stop_point=point;raise BudgetStop(point)
    def commit(self,model):
        self.check('BEFORE_WHOLE_CYCLE_COMMIT',True)
        generation=model.convergence.generation
        if self.committed and generation==self.committed['cycle']:return
        if not generation or not self.full_evaluations:return
        state={k:copy.deepcopy(getattr(model,k)) for k in ('pareto_frontier','candidate_table','candidate_trace')}
        tracker={k:copy.deepcopy(getattr(model.convergence,k)) for k in ('generation','stagnation','seen','pending','rows','stages')}
        committed_at=self.elapsed()
        if committed_at>=self.seconds:self.stop_point='DURING_WHOLE_CYCLE_COMMIT';raise BudgetStop(self.stop_point)
        self.committed=dict(state=state,tracker=tracker,cycle=generation,seconds=committed_at,full_evaluations=self.full_evaluations)
    def restore(self,model):
        if self.committed:
            for k,v in self.committed['state'].items():setattr(model,k,copy.deepcopy(v))
            for k,v in self.committed['tracker'].items():setattr(model.convergence,k,copy.deepcopy(v))
        else:
            model.pareto_frontier=[];model.candidate_table={};model.candidate_trace=[]
            model.convergence.rows=[];model.convergence.generation=0
    def certificate(self,pool):
        if not self.committed:return None
        return dict(policy=POLICY,pool_digest=pool_digest(pool),complete_cycles=self.committed['cycle'],commit_seconds=self.committed['seconds'],budget_seconds=self.seconds,full_PSNR_completed=self.committed['full_evaluations']>0,partial_topk_discarded=True)

def run(model,*args,seconds=180,clock=time.perf_counter,synchronize=None,**kwargs):
    """Existing ProductionUISRRegressor.fit with explicit budget/admission policy.

    Prepared data/resource loading and model construction are preparation, not
    search. Both modes time from this fit entry, including all native stage/GP/
    PSRN initialization, ordinary online bookkeeping and computation. Final BIC
    fitting is separately timed. One model per search; no automatic resume.
    """
    if not LOCK.acquire(blocking=False):raise RuntimeError('Budget observer is process-local and single-worker only')
    import torch
    from . import production
    from .dm2_pareto import DM2ParetoRegressor
    from .convergence import ConvergentUISRRegressor, _SearchConverged
    from pse_streaming import adapter
    from pse_streaming.network import LazySymbolLayer
    from model.token_generator.GP.model.ga.agent import Agent
    from deap import algorithms
    sync=synchronize or (torch.cuda.synchronize if torch.cuda.is_available() else lambda:None)
    sync();ctl=Controller(seconds,clock,sync);patches=[];callback=model.cycle_callback
    def patch(owner,name,value):patches.append((owner,name,getattr(owner,name)));setattr(owner,name,value)
    native_fit=DM2ParetoRegressor.fit;native_stage=ConvergentUISRRegressor.fit_one;native_select=production.select_frontier
    native_eval=adapter.evaluate;native_blocks=LazySymbolLayer.blocks;native_fitness=Agent.fitness;native_variation=algorithms.varAnd
    def fit_boundary(m,*a,**k):
        try:return native_fit(m,*a,**k)
        except BudgetStop:
            ctl.restore(m)
            return False,m.pareto_frontier
        finally:
            sync();ctl.search_seconds=ctl.elapsed();ctl.active=False
    def stage(m,operators,inputs,variables,time_limit):
        ctl.check('BEFORE_STAGE',True)
        return native_stage(m,operators,inputs,variables,min(time_limit,max(0.,seconds-ctl.elapsed())))
    def blocks(layer,*a,**k):
        for item in native_blocks(layer,*a,**k):
            ctl.check('PSRN_COMPLETE_CHANNEL_CHUNK_BOUNDARY',True)
            yield item
        ctl.check('PSRN_FINAL_COVERAGE_BOUNDARY',True)
    def evaluate(*a,**k):
        ctl.check('BEFORE_PSRN',True);value=native_eval(*a,**k);ctl.check('AFTER_FULL_PSRN',True)
        if value[2].get('full_coverage') is not True:raise ValueError('Fixed-budget commits require full PSRN channel coverage')
        ctl.full_evaluations+=1;return value
    def fitness(*a,**k):
        ctl.check('BEFORE_GP_FITNESS');value=native_fitness(*a,**k);ctl.check('AFTER_GP_FITNESS');return value
    def variation(*a,**k):
        ctl.check('BEFORE_FEEDBACK_VARIATION');value=native_variation(*a,**k);ctl.check('AFTER_FEEDBACK_VARIATION');return value
    def candidate(*a,**k):
        ctl.check('BEFORE_CANDIDATE');value=native_candidate(*a,**k);ctl.check('AFTER_CANDIDATE');return value
    native_candidate=model.pareto_update_and_check
    def completed(m):
        import sys
        pending=sys.exc_info()[1]
        if pending is not None and not isinstance(pending,_SearchConverged):return
        if ctl.active:ctl.commit(m)
        if callback:callback(m)
        ctl.check('AFTER_COMMIT_IO')
    def select(snapshot,training,run_id,**options):
        pool=json.loads(snapshot) if isinstance(snapshot,str) else snapshot
        cert=ctl.certificate(pool)
        model.fixed_budget_certificate=cert
        if cert is None:return dict(status='NOT_RUN',reason='NO_COMPLETE_COMMITTED_POOL',candidates=[],selected=None)
        return native_select(snapshot,training,run_id,admission_policy=POLICY,pool_certificate=cert,**options)
    try:
        patch(DM2ParetoRegressor,'fit',fit_boundary);patch(ConvergentUISRRegressor,'fit_one',stage)
        patch(LazySymbolLayer,'blocks',blocks);patch(adapter,'evaluate',evaluate);patch(Agent,'fitness',fitness);patch(algorithms,'varAnd',variation)
        patch(production,'select_frontier',select);patch(model,'pareto_update_and_check',candidate);model.cycle_callback=completed
        result=model.fit(*args,**kwargs)
        final=model.final_selection or {}
        model.fixed_budget_result=dict(policy=POLICY,search_stop_reason=model.search_stop_reason,convergence_achieved=model.search_stop_reason=='CONVERGED',selection_status=final.get('status','NOT_RUN'),selection_admission_policy=POLICY,selection_protocol=model.selection_protocol,budget_seconds=seconds,search_seconds=ctl.search_seconds,overrun_seconds=max(0.,ctl.search_seconds-seconds),postprocessing_seconds=ctl.elapsed()-ctl.search_seconds,total_fit_seconds=ctl.elapsed(),stop_point=ctl.stop_point,complete_cycles=len(model.convergence.rows),pool_certificate=model.fixed_budget_certificate)
        return result
    finally:
        model.cycle_callback=callback
        for owner,name,value in reversed(patches):setattr(owner,name,value)
        LOCK.release()
