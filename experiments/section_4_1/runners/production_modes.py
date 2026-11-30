"""Opt-in Section4.1 modes, sharing the single existing production engine."""
from uisr.integration.production import ProductionUISRRegressor
from pse_streaming.adapter import private

class P0ProductionRegressor(ProductionUISRRegressor):
    def pareto_update_and_check(self,samples):
        # The original native two-objective screening/dominance implementation.
        result=private.PSRN_Regressor.pareto_update_and_check(self,samples)
        for accepted in self.pareto_frontier:
            expr,reward,mse,complexity=accepted;cid=self._candidate_id(str(expr))
            if cid not in self.candidate_table:
                row=dict(candidate_id=cid,expression=str(expr),MSE=float(mse),Complexity=float(complexity),DM2=None,reward_unchanged=float(reward),tuple=accepted,objectives=[float(mse),float(complexity)],resource_id=self.bound_posterior.resource_id,query_id=self.bound_posterior.query_id,status='EVALUATED',retained=True)
                self.candidate_table[cid]=row;self.candidate_trace.append(row)
                self.convergence.inserted(str(expr))
        return result

def production_class(mode):
    if mode=='P0':return P0ProductionRegressor
    if mode=='P1':return ProductionUISRRegressor
    raise ValueError('Expected P0 or P1')
