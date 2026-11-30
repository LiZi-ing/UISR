import hashlib,json
import numpy as np
from pse_streaming.adapter import StreamingRegressor,private
from ..uncertainty.dm2 import DM2
from ..selection.parameter_registry import ParameterRegistry

class _EligibilityView:
    """Delegate native syntax/finite screening without running 2D pruning on the live frontier."""
    def __init__(self,parent):self.parent=parent;self.pareto_frontier=[]
    def __getattr__(self,key):return getattr(self.parent,key)
    def pareto_check(self,sample):return False

def dominates(a,b):return all(x<=y for x,y in zip(a,b)) and any(x<y for x,y in zip(a,b))

class DM2ParetoRegressor(StreamingRegressor):
    def __init__(self,*args,posterior=None,lambda_rel,material_config=None,**kwargs):
        self.material_config=material_config
        if material_config is None:
            if getattr(posterior,'is_material_posterior',False):
                raise ValueError('High-precision material posterior requires explicit profile4.2 configuration')
            self.bound_posterior=posterior
            self.dm2=DM2(posterior.mean,posterior.covariance,lambda_rel,jitter=0.)
        else:
            from ..posterior.material_cache import inject_material_posterior
            self.bound_posterior=inject_material_posterior(material_config,lambda_rel,supplied=posterior)
            self.dm2=self.bound_posterior
        self.candidate_table={};self.candidate_trace=[]
        super().__init__(*args,**kwargs)
    def fit(self,X,Y,*args,**kwargs):
        self.require_material_search_approval()
        self.bound_posterior.verify_fit_data(X,Y)
        self.candidate_table={};self.candidate_trace=[]
        return super().fit(X,Y,*args,**kwargs)
    def require_material_search_approval(self):
        config=getattr(self,'material_config',None)
        if config is not None and (config.get('status')!='APPROVED'
                                   or config.get('execution_allowed') is not True
                                   or not config.get('search_budget_seconds')
                                   or not config.get('stopping_rule')):
            raise ValueError('Material scientific protocol/search authorization is not approved')
        if config is not None:
            rule=config['stopping_rule']
            if ((rule.get('minimum_completed_cycles'),rule.get('patience_cycles'))!=self.convergence_limits
                    or rule.get('require_completed_feedback') is not True
                    or config.get('budget_policy')!='FIXED_BUDGET_V1'
                    or config.get('bic_admission')!='COMPLETE_COMMITTED_POOL'
                    or type(config['search_budget_seconds']) not in (int,float)
                    or not np.isfinite(config['search_budget_seconds']) or config['search_budget_seconds']<=0):
                raise ValueError('Material budget/stopping parameters are not the approved engine contract')
    def _candidate_id(self,expression):
        return hashlib.sha256((self.bound_posterior.resource_id+'\n'+expression).encode()).hexdigest()
    def pareto_update_and_check(self,samples):
        for sample in samples:
            raw, reward, mse, complexity=sample
            record={'input_id':self._candidate_id('raw:'+str(raw)),'raw_expression':str(raw),'resource_id':self.bound_posterior.resource_id,'Train_SHA256':self.bound_posterior.binding['Train_SHA256'],'query_id':self.bound_posterior.query_id,'input_MSE':float(mse),'input_Complexity':float(complexity),'input_Reward':float(reward)}
            try:
                view=_EligibilityView(self)
                private.PSRN_Regressor.pareto_update_and_check(view,[sample])
                if not view.pareto_frontier:
                    record.update(status='REJECTED_NATIVE');self.candidate_trace.append(record);continue
                accepted=view.pareto_frontier[0];expr=str(accepted[0]);cid=self._candidate_id(expr)
                record.update(candidate_id=cid,expression=expr)
                if cid in self.candidate_table:
                    record.update(status='DUPLICATE',policy='first evaluated canonical expression retained, native duplicate behavior');self.candidate_trace.append(record);continue
                if not np.isfinite(complexity) or not np.isfinite(mse):raise ValueError('Nonfinite objective')
                if getattr(self,'material_config',None) is None:
                    evaluator=ParameterRegistry(expr,self.variables,[])
                    prediction=evaluator.evaluate(self.bound_posterior.query,[])
                    dm=self.dm2.score(prediction)
                    if not np.isfinite(dm) or dm<0:raise ValueError('Invalid DM2; no substituted value')
                    residual=self.dm2.H@(prediction-self.bound_posterior.mean)
                    prediction_record=prediction.tolist();residual_record=residual.tolist()
                else:
                    prediction_record=self.dm2.predict_candidate(expr)
                    dm=self.dm2.score(prediction_record)
                    if not self.dm2.ctx.isfinite(dm) or dm<0:raise ValueError('Invalid material DM2')
                    residual=self.dm2.H*(self.dm2.ctx.matrix(prediction_record)-self.dm2.mean)
                    residual_record=list(residual)
                row={'candidate_id':cid,'expression':expr,'MSE':float(mse),'Complexity':float(complexity),'DM2':dm,'reward_unchanged':float(reward),'tuple':accepted,'objectives':[float(mse),float(complexity),dm],'resource_id':self.bound_posterior.resource_id,'query_id':self.bound_posterior.query_id,'prediction':prediction_record,'contrast_residual':residual_record}
                pool=self.pareto_frontier+[accepted];self.candidate_table[cid]=row
                def objectives(t):return self.candidate_table[self._candidate_id(str(t[0]))]['objectives']
                self.pareto_frontier=[t for i,t in enumerate(pool) if not any(i!=j and dominates(objectives(u),objectives(t)) for j,u in enumerate(pool))]
                record.update(row,status='EVALUATED',retained=accepted in self.pareto_frontier);self.candidate_trace.append(record)
                if accepted in self.pareto_frontier and self.pareto_check(accepted):return True
            except Exception as error:
                record.update(status='ERROR',error_type=type(error).__name__,error=str(error));self.candidate_trace.append(record);raise
        return False
