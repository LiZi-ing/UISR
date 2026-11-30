"""Production Train-only final-AST fitting and standard BIC, without eval.

The current user task approves the prior TRF/SVD contract and explicit positive
and negative nonzero-domain enumeration. Historical fixtures never count as a
converged formal frontier. All branch failures and scored parameters are retained.
"""
import ast
import copy
import hashlib
import itertools
import json
import traceback
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .ast_parameterization import (ast_dump, ast_sha256, build_parameter_registry,
                                  parameterize_ast_by_path, initial_parameter_values,
                                  bind_parameters_by_path)
from .safe_ast_evaluator import evaluate_ast
from .gaussian_likelihood import gaussian_likelihood
from ..posterior.gp_posterior import TrainData
from ..posterior.noise_model import NoiseModel


EXCLUDED_IDS = {
    'c637769f9474459916c5c8e374a5ea2064b2b7979c9debe89b62d4fd7a3cc8e3',
    '82659ea51fbdf2afd0639b96023efe70fd078e1f3ce817cb06fe0ed8fa44216e'}
CONTRACT = dict(version='PRODUCTION_BIC_CURRENT_USER_AUTHORIZATION_V1',
                method='trf', jac='3-point', diff_step=1e-6,
                ftol=1e-8, xtol=1e-8, gtol=1e-8, x_scale='jac',
                loss='linear', f_scale=1., tr_solver='exact', tr_options={},
                max_nfev=5000, verbose=0, random_restarts=0,
                rank_rtol=1e-8, rank_atol=0.,
                denominator_branches='Both signs; exact zero excluded; deterministic mirrored source initial',
                boundary_policy='Reject any active finite box boundary; no clipping or rank discount')
CONTRACT_SHA256 = hashlib.sha256(json.dumps(CONTRACT, sort_keys=True).encode()).hexdigest()
SELECTION_A = 'SELECTION_A'
SELECTION_B_CANDIDATE = 'UISR_SELECTION_B_CANDIDATE'
SELECTION_B = 'UISR_SELECTION_B_V1'
SELECTION_B_SCALAR_CANDIDATE = 'UISR_SELECTION_B_SCALAR_FAMILY_CANDIDATE'
SELECTION_B_SCALAR = 'UISR_SELECTION_B_SCALAR_FAMILY_V1'
SELECTION_B_PROTOCOLS = (SELECTION_B, SELECTION_B_CANDIDATE, SELECTION_B_SCALAR_CANDIDATE, SELECTION_B_SCALAR)
DEFAULT_SELECTION_PROTOCOL = SELECTION_B  # Explicit user approval: formal default.

def selection_contract_sha256(protocol):
    if protocol == SELECTION_A:
        return CONTRACT_SHA256
    if protocol not in SELECTION_B_PROTOCOLS:
        raise ValueError('Unknown selection protocol')
    if protocol in (SELECTION_B_SCALAR_CANDIDATE,SELECTION_B_SCALAR):
        from .scalar_family_parameterization import VERSION
    else:
        from .canonical_parameterization import VERSION
    return hashlib.sha256(json.dumps(dict(numerical_contract_SHA256=CONTRACT_SHA256,
        selection_protocol=protocol, parameterization_version=VERSION),sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class SelectionTrain:
    data: TrainData
    noise: NoiseModel
    Train_SHA256: str
    GP_resource_identity: str

    def __post_init__(self):
        if not isinstance(self.data, TrainData) or self.data.role != 'Train':
            raise ValueError('Original Train observations only')
        if len(self.Train_SHA256) != 64:
            raise ValueError('Explicit Train SHA256 required')
        u = self.noise.standard_deviations(len(self.data.y))
        if not np.all(np.isfinite(u)) or np.any(u <= 0):
            raise ValueError('Known observation uncertainty required')

    def identity(self):
        return dict(Train_SHA256=self.Train_SHA256, N_train=len(self.data.y),
                    row_identity='Train_SHA256 + zero-based original_row_index, no header',
                    noise_mode=self.noise.mode,
                    noise_std_SHA256=hashlib.sha256(
                        self.noise.standard_deviations(len(self.data.y)).astype('<f8').tobytes()).hexdigest(),
                    GP_resource_identity=self.GP_resource_identity)


def _nonzero_parameters(tree, symbols):
    """Derive nonzero monomial denominator factors without imposing positivity."""
    found = set()

    def factors(n):
        if isinstance(n, ast.Name) and n.id in symbols:
            found.add(n.id)
        elif isinstance(n, ast.UnaryOp):
            factors(n.operand)
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
            factors(n.left)
            factors(n.right)
        elif (isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow)
              and isinstance(n.right, ast.Constant) and n.right.value != 0):
            factors(n.left)
    for n in ast.walk(tree):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            factors(n.right)
        if (isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow)
                and isinstance(n.right, ast.UnaryOp) and isinstance(n.right.op, ast.USub)):
            factors(n.left)
    return found


def normalized_rank(jacobian, p):
    J = np.asarray(jacobian, dtype=np.float64)
    if J.ndim != 2 or J.shape[1] != p or not np.all(np.isfinite(J)):
        raise ValueError('Invalid raw Jacobian')
    norms = []
    for column in J.T:
        maximum = float(np.max(np.abs(column)))
        norm = 0. if maximum == 0 else float(maximum * np.sqrt(np.sum((column / maximum)**2)))
        norms.append(norm)
    norms = np.asarray(norms)
    base = dict(raw_Jacobian=J.tolist(), column_L2_norms=norms.tolist(),
                parameter_count=p, rank_rtol=CONTRACT['rank_rtol'], rank_atol=CONTRACT['rank_atol'])
    if np.any(norms == 0) or not np.all(np.isfinite(norms)):
        return dict(base, status='REJECTED', reason='ZERO_OR_NONFINITE_JACOBIAN_COLUMN',
                    normalized_Jacobian=None, singular_values=None, rank=None, condition_number=None)
    normalized = J / norms
    singular = np.linalg.svd(normalized, compute_uv=False)
    threshold = max(CONTRACT['rank_atol'], CONTRACT['rank_rtol'] * float(singular[0]))
    rank = int(np.sum(singular > threshold))
    condition = float(singular[0] / singular[-1]) if rank == p else 'Infinity'
    return dict(base, status='PASS' if rank == p else 'REJECTED',
                reason=None if rank == p else 'NOT_IDENTIFIABLE',
                normalized_Jacobian=normalized.tolist(), singular_values=singular.tolist(),
                threshold=threshold, rank=rank, condition_number=condition)


def fit_candidate(row, training, run_id, *, protocol=DEFAULT_SELECTION_PROTOCOL):
    if protocol not in (SELECTION_A, *SELECTION_B_PROTOCOLS):
        raise ValueError('Unknown selection protocol')
    statistical_contract_sha = selection_contract_sha256(protocol)
    expr = row['expression']
    original = ast.parse(expr, mode='eval')
    cid = row['candidate_id']
    candidate = dict(candidate_id=cid, candidate_instance_id=run_id + ':' + cid,
                     original_expression=expr, original_ast=ast_dump(original),
                     original_ast_sha256=ast_sha256(original), source_ancestry_status='UNKNOWN')
    registry = build_parameter_registry(candidate)
    base = dict(**candidate, **training.identity(), contract_SHA256=statistical_contract_sha,
                MSE=row.get('MSE'), Complexity=row.get('Complexity'), DM2=row.get('DM2'),
                Pareto_status='RETAINED_AT_FROZEN_FRONTIER', registry=registry)
    if registry['parameterization_status'] == 'UNKNOWN':
        return dict(base, status='REJECTED', reason='UNKNOWN_AST', branches=[])
    p = registry['p_proposed']
    approved = copy.deepcopy(registry)
    approved.update(p_approved=p, statistical_contract_status='APPROVED_BY_CURRENT_USER_TASK',
                    contract_SHA256=statistical_contract_sha)
    base.update(parameterization_id=registry['parameterization_id'], p_proposed=p, p_approved=p,
                parameter_count=p, approved_registry=approved,
                parameter_identity_approval='CURRENT_USER_TASK_SCHEME_A')
    if cid in EXCLUDED_IDS and protocol == SELECTION_A:
        return dict(base, status='REJECTED',
                    reason='INELIGIBLE_STANDARD_BIC_STRUCTURAL_NONIDENTIFIABILITY', branches=[])
    tree = parameterize_ast_by_path(original, registry)
    initial = initial_parameter_values(registry)
    source_initial = copy.deepcopy(initial)
    canonical_nonzero = []
    base['selection_protocol'] = protocol
    if protocol in SELECTION_B_PROTOCOLS:
        if protocol in (SELECTION_B_SCALAR_CANDIDATE,SELECTION_B_SCALAR):
            from .scalar_family_parameterization import normalize
        else:
            from .canonical_parameterization import normalize
        proof, new_tree, new_registry, new_initial, canonical_nonzero = normalize(candidate, registry)
        base['normalization'] = proof
        base['original_registry'] = registry
        if proof['applied']:
            tree, registry, initial = new_tree, new_registry, new_initial
            p = len(initial)
            approved = copy.deepcopy(registry)
            approved.update(p_approved=p, statistical_contract_status='EXPLICIT_'+protocol,
                            contract_SHA256=statistical_contract_sha)
            base.update(registry=registry, approved_registry=approved,
                        parameterization_id=registry['parameterization_id'],
                        p_proposed=p, p_approved=p, parameter_count=p,
                        parameter_identity_approval='PROVED_COEFFICIENT_FAMILY_'+protocol)
        elif cid in EXCLUDED_IDS:
            return dict(base, status='REJECTED', reason='INELIGIBLE_STANDARD_BIC_STRUCTURAL_NONIDENTIFIABILITY', branches=[])
    symbols = list(initial)
    poles = sorted(_nonzero_parameters(tree, set(symbols)) | set(canonical_nonzero))
    base.update(parameterized_expression=ast.unparse(tree),
                parameterized_ast=ast_dump(tree), original_initial_parameters=source_initial,
                nonzero_denominator_parameters=poles)
    if protocol in SELECTION_B_PROTOCOLS:
        base['fit_initial_parameters'] = copy.deepcopy(initial)
    data = training.data
    u = training.noise.standard_deviations(len(data.y))

    def predict(values):
        return np.broadcast_to(np.asarray(evaluate_ast(tree, {
            'x0': data.X[:, 0], 'x1': data.X[:, 1], **dict(zip(symbols, values))}), dtype=np.float64), data.y.shape)

    def residual(values):
        r = (data.y - predict(values)) / u
        if not np.all(np.isfinite(r)):
            raise ValueError('Nonfinite weighted residual')
        return r

    branches = []
    signs = itertools.product((-1, 1), repeat=len(poles))
    for choices in signs:
        branch = dict(nonzero_signs=dict(zip(poles, choices)),
                      initialization_policy='Frozen initial for source-sign branch; same-magnitude reflection for opposite branch, not a random restart')
        try:
            x0 = np.array([initial[s] for s in symbols], dtype=np.float64)
            lower = np.full(p, -np.inf)
            upper = np.full(p, np.inf)
            for symbol, sign in zip(poles, choices):
                index = symbols.index(symbol)
                if x0[index] == 0:
                    raise ValueError('Original denominator parameter is zero; no nonzero initial guessed')
                x0[index] = sign * abs(x0[index])
                # Closest representable nonzero limits, not a physical epsilon.
                if sign > 0:
                    lower[index] = np.nextafter(0., np.inf)
                else:
                    upper[index] = np.nextafter(0., -np.inf)
            branch.update(initial_parameters=dict(zip(symbols, x0.tolist())),
                          lower_bounds=[float(v) if np.isfinite(v) else '-Infinity' for v in lower],
                          upper_bounds=[float(v) if np.isfinite(v) else '+Infinity' for v in upper])
            if p:
                options = {k: v for k, v in CONTRACT.items() if k in (
                    'method','jac','diff_step','ftol','xtol','gtol','x_scale','loss',
                    'f_scale','tr_solver','tr_options','max_nfev','verbose')}
                result = least_squares(residual, x0, bounds=(lower, upper), **options)
                branch.update(optimizer_called=True, optimizer_success=bool(result.success),
                              optimizer_message=str(result.message), nfev=int(result.nfev),
                              active_mask=result.active_mask.tolist())
                if not result.success:
                    raise ValueError('OPTIMIZER_FAILED')
                if np.any(result.active_mask != 0):
                    raise ValueError('ACTIVE_DOMAIN_BOUNDARY')
                values = result.x
                rank = normalized_rank(result.jac, p)
                branch['identifiability'] = rank
                if rank['status'] != 'PASS':
                    raise ValueError(rank['reason'])
            else:
                values = x0
                branch.update(optimizer_called=False, nfev=0,
                              identifiability=dict(status='NO_FREE_PARAMETERS', rank=0))
            parameters = {symbol: float(value) for symbol, value in zip(symbols, values)}
            minus2 = gaussian_likelihood(data.y - predict(values), training.noise)
            score = float(minus2 + p * np.log(len(data.y)))
            bound = bind_parameters_by_path(tree, registry, parameters)
            # Output is constructed directly from these scored values, no second fit.
            branch.update(status='PASS', fitted_parameters=parameters, parameter_count=p,
                          minus2logL=minus2, log_likelihood=-.5*minus2,
                          parameter_penalty=float(p*np.log(len(data.y))), BIC=score,
                          expression=ast.unparse(bound), scored_expression_AST=ast_dump(bound),
                          scored_expression_AST_SHA256=ast_sha256(bound))
        except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as error:
            branch.update(status='REJECTED', reason=str(error), traceback=traceback.format_exc())
        branches.append(branch)
    valid = sorted((b for b in branches if b['status']=='PASS'),
                   key=lambda b: (b['BIC'], json.dumps(b['nonzero_signs'], sort_keys=True)))
    if not valid:
        return dict(base, status='REJECTED', reason='NO_ELIGIBLE_DOMAIN_BRANCH', branches=branches)
    return dict(base, status='PASS', selected_branch=copy.deepcopy(valid[0]), branches=branches)


def select_frontier(snapshot, training, run_id, *, historical_fixture=False,
                    protocol=DEFAULT_SELECTION_PROTOCOL, admission_policy='CONVERGED_ONLY',
                    pool_certificate=None):
    if protocol not in (SELECTION_A, *SELECTION_B_PROTOCOLS):
        raise ValueError('Unknown selection protocol')
    if isinstance(snapshot, str):
        snapshot = json.loads(snapshot)
    else:
        # Native four-tuples contain NumPy scalars. Preserve their exact scalar
        # values in a data-only copy before hashing or returning score metadata.
        def scalar(value):
            if isinstance(value, np.generic):
                return value.item()
            raise TypeError('Unsupported frozen-frontier value: ' + type(value).__name__)
        snapshot = json.loads(json.dumps(snapshot, default=scalar, allow_nan=False))
    if snapshot['Train_SHA256'] != training.Train_SHA256 or snapshot['GP_resource_identity'] != training.GP_resource_identity:
        raise ValueError('Frozen frontier/Train/posterior resource mismatch')
    fixed = admission_policy == 'FIXED_BUDGET_V1'
    if admission_policy not in ('CONVERGED_ONLY','FIXED_BUDGET_V1'):
        raise ValueError('Unknown explicit selection admission policy')
    if fixed:
        from ..integration.fixed_budget import verify_pool_certificate
        verify_pool_certificate(snapshot, pool_certificate)
    if not historical_fixture and not fixed and snapshot.get('stop_reason') != 'CONVERGED':
        return dict(status='NOT_RUN', reason='FRONTIER_NOT_CONVERGED', candidates=[], selected=None)
    rows = snapshot['candidates']
    # Native P0 may retain several historical tuples for the same canonical
    # expression. The frozen candidate table maps those occurrences to the
    # identical model record. Score that model once without changing the raw
    # search frontier, its Pareto decisions or its frozen-pool certificate.
    unique = []
    seen = {}
    occurrences = {}
    for position, row in enumerate(rows):
        cid = row['candidate_id']
        occurrences.setdefault(cid, []).append(position)
        if cid in seen:
            if row != seen[cid]:
                raise ValueError('Conflicting duplicate frontier candidate identity')
        else:
            seen[cid] = row
            unique.append(row)
    rows = unique
    evaluated = []
    for row in rows:
        expected = hashlib.sha256((training.GP_resource_identity+'\n'+row['expression']).encode()).hexdigest()
        if row['candidate_id'] != expected:
            raise ValueError('Candidate identity does not match original resource/expression')
        try:
            evaluated.append(fit_candidate(row, training, run_id, protocol=protocol))
        except (ValueError, SyntaxError, OverflowError) as error:
            evaluated.append(dict(candidate_id=row['candidate_id'], status='REJECTED',
                                  reason=str(error), traceback=traceback.format_exc()))
    good = sorted((r for r in evaluated if r['status']=='PASS'),
                  key=lambda r: (r['selected_branch']['BIC'], r['original_ast'], r['candidate_id']))
    return dict(status='PASS' if good else 'FAIL',
                selection_protocol=protocol,
                scope=('FIXED_BUDGET_COMPLETE_COMMITTED_POOL' if fixed else
                       'HISTORICAL_FIXTURE_ONLY' if historical_fixture else 'CONVERGED_FORMAL_FRONTIER'),
                **(dict(admission_policy=admission_policy,pool_certificate=pool_certificate) if fixed else {}),
                snapshot_SHA256=hashlib.sha256(json.dumps(snapshot,sort_keys=True).encode()).hexdigest(),
                contract=CONTRACT, contract_SHA256=selection_contract_sha256(protocol), training=training.identity(),
                candidates=evaluated, ranking=[r['candidate_id'] for r in good],
                selected=copy.deepcopy(good[0]) if good else None,
                **(dict(identity_occurrences={cid: positions for cid, positions in occurrences.items()
                                               if len(positions) > 1},
                        identity_policy='SCORE_EXACTLY_IDENTICAL_MODEL_ONCE_RAW_POOL_UNCHANGED')
                   if len(unique) != len(snapshot['candidates']) else {}),
                second_refit=False, tie_rule='Exact BIC then frozen AST then candidate_id')
