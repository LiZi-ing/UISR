"""Task-local convergence at completed native outer-search boundaries only."""
import ast
import copy
import hashlib
import json
import time

from .dm2_pareto import DM2ParetoRegressor


def structure_key(expression):
    """Canonical parsed structure, ignoring coefficient values, not their roles.

    This is a counting identity, NOT a BIC parameter registry or a claim of
    universal algebraic equivalence. Integer powers retain their exponents.
    Associative Add/Mul operands are flattened and sorted; variables keep IDs.
    """
    def node(n):
        if isinstance(n, ast.Expression):
            return node(n.body)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return ('coefficient',)
        if isinstance(n, ast.Name):
            return ('name', n.id)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            return ('call', n.func.id, tuple(node(a) for a in n.args))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            if isinstance(n.operand, ast.Constant):
                return ('coefficient',)
            return node(n.operand) if isinstance(n.op, ast.UAdd) else ('neg', node(n.operand))
        if isinstance(n, ast.BinOp):
            if isinstance(n.op, (ast.Add, ast.Mult)):
                kind = 'add' if isinstance(n.op, ast.Add) else 'mul'
                children = []
                for child in (node(n.left), node(n.right)):
                    children.extend(child[1] if child[0] == kind else [child])
                return (kind, tuple(sorted(children, key=repr)))
            if isinstance(n.op, ast.Sub):
                right = node(n.right)
                right = right if right[0] == 'coefficient' else ('neg', right)
                children = []
                for child in (node(n.left), right):
                    children.extend(child[1] if child[0] == 'add' else [child])
                return ('add', tuple(sorted(children, key=repr)))
            if isinstance(n.op, ast.Div):
                return ('div', node(n.left), node(n.right))
            if isinstance(n.op, ast.Pow):
                # Exponent identity is structural; no arbitrary reparameterization.
                return ('pow', node(n.left), ast.dump(n.right, include_attributes=False))
        raise ValueError('Unsupported AST for convergence structure identity')
    canonical = json.dumps(node(ast.parse(str(expression), mode='eval')), separators=(',', ':'))
    return hashlib.sha256(canonical.encode()).hexdigest()


class ConvergenceTracker:
    def __init__(self, min_search_generations=10, stagnation_patience=5):
        for value in (min_search_generations, stagnation_patience):
            if type(value) is not int or value <= 0:
                raise ValueError('Positive integer convergence limits required')
        self.minimum = min_search_generations
        self.patience = stagnation_patience
        self.generation = 0
        self.stagnation = 0
        self.seen = set()
        self.pending = set()
        self.rows = []
        self.stages = []

    def begin_stage(self, signature):
        previous = self.stages[-1]['signature'] if self.stages else None
        self.stages.append({'stage': len(self.stages) + 1, 'signature': signature,
                            'generation_at_start': self.generation})
        # Do not carry stagnation across a change of search space.
        space = lambda value: {k: v for k, v in value.items() if k != 'time_limit'}
        if previous is None or space(previous) != space(signature):
            self.stagnation = 0
            self.pending = set()

    def inserted(self, expression):
        key = structure_key(expression)
        if key not in self.seen:
            self.seen.add(key)
            self.pending.add(key)

    def completed(self, pareto_size, elapsed_seconds):
        if not self.stages:
            raise RuntimeError('Stage must be declared first')
        self.generation += 1
        count = len(self.pending)
        self.stagnation = 0 if count else self.stagnation + 1
        ready = self.generation >= self.minimum and self.stagnation >= self.patience
        row = {'generation': self.generation, 'stage': len(self.stages),
               'new_pareto_structure_count': count,
               'total_unique_pareto_structures': len(self.seen),
               'stagnation_count': self.stagnation, 'pareto_size': pareto_size,
               'elapsed_seconds': elapsed_seconds,
               'stop_reason': 'CONVERGED' if ready else 'CONTINUE'}
        self.rows.append(row)
        self.pending.clear()
        return ready


class _SearchConverged(Exception):
    pass


class ConvergentUISRRegressor(DM2ParetoRegressor):
    """Opt-in boundary adapter; native engine and genetic rules are unchanged.

    A cycle completes only AFTER successful native Feedback and its ga_play.
    No DEAP generation is counted. Shadow mode records readiness but never stops.
    """
    def __init__(self, *args, stopping_enabled=False, min_search_generations=10,
                 stagnation_patience=5, **kwargs):
        self.stopping_enabled = bool(stopping_enabled)
        self.convergence_limits = (min_search_generations, stagnation_patience)
        self.convergence = ConvergenceTracker(*self.convergence_limits)
        self.search_stop_reason = 'NOT_RUN'
        self.frozen_frontier_json = None
        self._reward_owner = None
        super().__init__(*args, **kwargs)

    def pareto_update_and_check(self, samples):
        before = len(self.candidate_trace)
        result = super().pareto_update_and_check(samples)
        for row in self.candidate_trace[before:]:
            if row.get('status') == 'EVALUATED' and row.get('retained'):
                self.convergence.inserted(row['expression'])
        return result

    def _install_cycle_boundary(self):
        owner = self.token_generator
        if self._reward_owner is owner:
            return
        self._reward_owner = owner
        original = owner.reward

        def reward(*args, **kwargs):
            result = original(*args, **kwargs)
            ready = self.convergence.completed(len(self.pareto_frontier),
                                               time.monotonic() - self._search_started)
            if ready and self.stopping_enabled:
                raise _SearchConverged()
            return result
        owner.reward = reward

    def get_best_expr_and_MSE_topk(self, *args, **kwargs):
        # Native fit_one has now constructed this stage's GP generator.
        self._install_cycle_boundary()
        return super().get_best_expr_and_MSE_topk(*args, **kwargs)

    def fit_one(self, operators, n_psrn_inputs, n_sample_variables, time_limit):
        signature = {'operators': list(operators), 'n_psrn_inputs': n_psrn_inputs,
                     'n_sample_variables': n_sample_variables, 'time_limit': time_limit}
        self.convergence.begin_stage(signature)
        result = super().fit_one(operators, n_psrn_inputs, n_sample_variables, time_limit)
        self.convergence.stages[-1]['stop_reason'] = ('NATIVE_TARGET_REACHED' if result[0]
                                                      else 'BUDGET_EXHAUSTED')
        return result

    def fit(self, *args, **kwargs):
        self.convergence = ConvergenceTracker(*self.convergence_limits)
        self._reward_owner = None
        self.frozen_frontier_json = None
        self._search_started = time.monotonic()
        try:
            result = super().fit(*args, **kwargs)
            self.search_stop_reason = ('NATIVE_TARGET_REACHED' if result[0]
                                       else 'BUDGET_EXHAUSTED')
        except _SearchConverged:
            self.search_stop_reason = 'CONVERGED'
            self.convergence.stages[-1]['stop_reason'] = 'CONVERGED'
            result = (False, self.pareto_frontier)
        except BaseException:
            self.search_stop_reason = 'ERROR'
            raise
        if self.convergence.rows:
            self.convergence.rows[-1]['actual_stop_reason'] = self.search_stop_reason
        rows = [copy.deepcopy(self.candidate_table[self._candidate_id(str(t[0]))])
                for t in self.pareto_frontier]
        self.frozen_frontier_json = json.dumps(
            {'stop_reason': self.search_stop_reason, 'frontier': self.pareto_frontier,
             'candidates': rows, 'Train_SHA256': self.bound_posterior.binding['Train_SHA256'],
             'GP_resource_identity': self.bound_posterior.resource_id},
            sort_keys=True, default=lambda value: value.item())
        self.frozen_frontier_SHA256 = hashlib.sha256(self.frozen_frontier_json.encode()).hexdigest()
        return result
