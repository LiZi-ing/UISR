"""Native search -> final-frontier convergence -> safe AST/BIC final output."""
import copy
import hashlib
import json
import time

import numpy as np

from .convergence import (ConvergenceTracker, ConvergentUISRRegressor,
                          _SearchConverged, structure_key)
from .dm2_pareto import DM2ParetoRegressor
from ..selection.production_bic import (select_frontier, DEFAULT_SELECTION_PROTOCOL,
                                       SELECTION_A, SELECTION_B_PROTOCOLS)
from ..selection.safe_ast_evaluator import evaluate_ast
import ast


class FinalFrontierTracker(ConvergenceTracker):
    def __init__(self, frontier_provider, minimum=5, patience=3):
        super().__init__(minimum, patience)
        self.frontier_provider = frontier_provider

    def inserted(self, expression):
        # A transient insertion is not yet a new completed-cycle final structure.
        self.pending.add(structure_key(expression))

    def completed(self, pareto_size, elapsed_seconds):
        final_keys = {structure_key(t[0]) for t in self.frontier_provider()}
        transient = len(self.pending - final_keys)
        self.pending = final_keys - self.seen
        self.seen.update(self.pending)
        ready = super().completed(pareto_size, elapsed_seconds)
        self.rows[-1]['transient_structures_not_counted'] = transient
        return ready


class ProductionUISRRegressor(ConvergentUISRRegressor):
    def __init__(self, *args, selection_training, run_id, cycle_callback=None,
                 selection_protocol=DEFAULT_SELECTION_PROTOCOL, min_search_generations=5,
                 stagnation_patience=3, **kwargs):
        # Preserve the underlying native GP/PSRN/configuration; only stopping and
        # post-search selection are adapted by this opt-in class.
        super().__init__(*args, stopping_enabled=True, min_search_generations=min_search_generations,
                         stagnation_patience=stagnation_patience, **kwargs)
        self.selection_training = selection_training
        if self.material_config is not None:
            if (selection_training.Train_SHA256 != self.bound_posterior.binding['Train_SHA256']
                    or selection_training.GP_resource_identity != self.bound_posterior.resource_id
                    or selection_training.noise.mode != 'known_heteroscedastic'
                    or not np.array_equal(selection_training.noise.standard_deviations(len(selection_training.data.y)),
                                          self.bound_posterior.resource['training']['u_mu'])
                    or self.material_config.get('selection_protocol') != selection_protocol):
                raise ValueError('Material BIC Train/cache identity mismatch')
            self.bound_posterior.verify_fit_data(selection_training.data.X, selection_training.data.y)
        if selection_protocol not in (SELECTION_A, *SELECTION_B_PROTOCOLS):
            raise ValueError('Unknown explicit selection protocol')
        self.selection_protocol = selection_protocol
        self.production_run_id = run_id
        self.cycle_callback = cycle_callback
        self.final_selection = None
        self.algorithm_status = 'NOT_RUN'

    def _install_cycle_boundary(self):
        owner = self.token_generator
        if self._reward_owner is owner:
            return
        super()._install_cycle_boundary()
        boundary = owner.reward

        def notify(*args, **kwargs):
            try:
                return boundary(*args, **kwargs)
            finally:
                # An exception in actual Feedback does not create a completed row.
                if self.cycle_callback and self.convergence.rows:
                    self.cycle_callback(self)
        owner.reward = notify

    def fit(self, *args, **kwargs):
        self.require_material_search_approval()
        if self.material_config is not None and not getattr(self, '_material_budget_active', False):
            return self.fit_fixed_budget(*args, seconds=self.material_config['search_budget_seconds'], **kwargs)
        self.convergence = FinalFrontierTracker(lambda: self.pareto_frontier, *self.convergence_limits)
        self._reward_owner = None
        self.frozen_frontier_json = None
        self.final_selection = None
        self.algorithm_status = 'RUNNING'
        self._search_started = time.monotonic()
        try:
            result = DM2ParetoRegressor.fit(self, *args, **kwargs)
            self.search_stop_reason = 'NATIVE_TARGET_REACHED' if result[0] else 'BUDGET_EXHAUSTED'
        except _SearchConverged:
            self.search_stop_reason = 'CONVERGED'
            self.convergence.stages[-1]['stop_reason'] = 'CONVERGED'
            result = (False, self.pareto_frontier)
        except BaseException:
            self.search_stop_reason = self.algorithm_status = 'ERROR'
            raise
        if self.convergence.rows:
            self.convergence.rows[-1]['actual_stop_reason'] = self.search_stop_reason
        rows = [copy.deepcopy(self.candidate_table[self._candidate_id(str(t[0]))])
                for t in self.pareto_frontier]
        snapshot = dict(stop_reason=self.search_stop_reason, frontier=self.pareto_frontier,
                        candidates=rows, Train_SHA256=self.bound_posterior.binding['Train_SHA256'],
                        GP_resource_identity=self.bound_posterior.resource_id,
                        run_id=self.production_run_id, convergence=self.convergence.rows)
        self.frozen_frontier_json = self.serialize_frontier(snapshot)
        self.frozen_frontier_SHA256 = hashlib.sha256(self.frozen_frontier_json.encode()).hexdigest()
        if self.cycle_callback:
            self.cycle_callback(self)  # Durable actual frontier checkpoint before any BIC work.
        self.final_selection = select_frontier(self.frozen_frontier_json, self.selection_training,
                                              self.production_run_id, protocol=self.selection_protocol)
        self.algorithm_status = ('CONVERGED_BIC_PASS' if self.search_stop_reason == 'CONVERGED'
                                 and self.final_selection['status'] == 'PASS' else
                                 'BIC_FAILED' if self.search_stop_reason == 'CONVERGED' else self.search_stop_reason)
        if self.cycle_callback:
            self.cycle_callback(self)
        return result

    def predict(self, X):
        if not self.final_selection or self.final_selection['status'] != 'PASS':
            raise ValueError('No BIC-selected converged equation; MSE fallback is forbidden')
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != 2:
            raise ValueError('Expected original-coordinate x0/x1 input columns')
        selected = self.final_selection['selected']['selected_branch']
        tree = ast.parse(selected['expression'], mode='eval')
        return np.broadcast_to(evaluate_ast(tree, {'x0': X[:,0], 'x1': X[:,1]}), (len(X),)).copy()

    def fit_fixed_budget(self, *args, seconds=180, **kwargs):
        """Explicit candidate FIXED_BUDGET_V1; default fit remains unchanged."""
        self.require_material_search_approval()
        if self.material_config is not None and seconds != self.material_config['search_budget_seconds']:
            raise ValueError('Material search budget differs from its explicit approved configuration')
        from .fixed_budget import run
        if self.material_config is None:
            return run(self, *args, seconds=seconds, **kwargs)
        self._material_budget_active = True
        try:
            return run(self, *args, seconds=seconds, **kwargs)
        finally:
            self._material_budget_active = False

    def serialize_frontier(self, snapshot):
        if getattr(self, 'material_config', None) is None:
            return json.dumps(snapshot, sort_keys=True, default=lambda x: x.item())
        from ..posterior.material_cache import encode_material_numeric
        return json.dumps(encode_material_numeric(snapshot, self.dm2.ctx.dps),
                          sort_keys=True, allow_nan=False)

    def final_equation(self):
        fixed = getattr(self, 'fixed_budget_result', {})
        if self.algorithm_status != 'CONVERGED_BIC_PASS' and not (
                fixed.get('policy') == 'FIXED_BUDGET_V1' and
                fixed.get('selection_status') == 'PASS'):
            raise ValueError('Formal convergence and eligible BIC result required')
        return copy.deepcopy(self.final_selection['selected'])
