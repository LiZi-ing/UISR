"""Final-AST occurrence identities under PROPOSED_POLICY, not BIC approval.

Only final AST positions establish the new identities. Historical GP ancestry
remains UNKNOWN. No optimization, simplification or parameter sharing inference.
"""
import ast
import copy
import hashlib
import json
import math
import re

import numpy as np

from .safe_ast_evaluator import CONSTANTS, UnsupportedASTError, evaluate_ast, validate_ast


POLICY = 'PROPOSED_POLICY'
POLICY_VERSION = 'FINAL_AST_INDEPENDENT_OCCURRENCE_V1'


def ast_dump(tree):
    return ast.dump(tree, include_attributes=False)


def ast_sha256(tree):
    return hashlib.sha256(ast_dump(tree).encode('utf-8')).hexdigest()


def parse_candidate_ast(candidate):
    for key in ('candidate_id', 'candidate_instance_id', 'original_expression',
                'original_ast', 'original_ast_sha256'):
        if not isinstance(candidate.get(key), str) or not candidate[key]:
            raise ValueError('Missing frozen candidate field: ' + key)
    tree = ast.parse(candidate['original_expression'], mode='eval')
    validate_ast(tree, allow_theta=False)
    if ast_dump(tree) != candidate['original_ast'] or ast_sha256(tree) != candidate['original_ast_sha256']:
        raise ValueError('Frozen candidate AST identity mismatch')
    return tree


def enumerate_numeric_occurrences(tree, expression):
    """Preorder positions; a unary minus remains an operator, not a signed leaf.

    Rational expressions remain Div subtrees with separate integer literals.
    Exact source spelling and the parsed Python int/float are both preserved.
    """
    validate_ast(tree, allow_theta=False)
    rows = []

    def walk(node, path, parent=None, exponent=False, unary=()):
        is_number = isinstance(node, ast.Constant) and type(node.value) in (int, float)
        is_math = isinstance(node, ast.Name) and node.id in CONSTANTS
        if is_number or is_math:
            literal = ast.get_source_segment(expression, node)
            if literal is None:
                raise ValueError('Source position unavailable for literal')
            value = node.value if is_number else node.id
            role = ('FIXED_MATHEMATICAL_CONSTANT' if is_math else
                    'FIXED_POWER_EXPONENT' if exponent else 'PROPOSED_FREE')
            rows.append(dict(node_path=path, original_literal=literal, original_value=value,
                             initial_value=node.value if is_number else CONSTANTS[node.id],
                             numeric_type=type(node.value).__name__ if is_number else 'mathematical_name',
                             original_float_hex=node.value.hex() if is_number and isinstance(node.value, float) else None,
                             original_node_ast=ast_dump(node),
                             operator_context={'parent': type(parent).__name__ if parent else None,
                                               'operator': type(parent.op).__name__ if isinstance(parent, (ast.BinOp, ast.UnaryOp)) else
                                               parent.func.id if isinstance(parent, ast.Call) else None,
                                               'inside_Pow_right_subtree': exponent},
                             unary_sign_context=list(unary), parameter_role=role))
        for field, value in ast.iter_fields(node):
            in_exponent = exponent or isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and field == 'right'
            signs = unary + (type(node.op).__name__,) if isinstance(node, ast.UnaryOp) and field == 'operand' else ()
            if isinstance(value, ast.AST):
                walk(value, path + '.' + field, node, in_exponent, signs)
            elif isinstance(value, list):
                for i, child in enumerate(value):
                    if isinstance(child, ast.AST):
                        walk(child, path + '.' + field + '[' + str(i) + ']', node, in_exponent, ())
    walk(tree, 'root')
    return rows


def build_parameter_registry(candidate):
    """Return UNKNOWN for unsupported nodes; never silently accept a candidate."""
    base = {key: candidate.get(key) for key in ('candidate_id', 'candidate_instance_id',
            'original_expression', 'original_ast', 'original_ast_sha256')}
    base.update(parameter_role_policy=POLICY, policy_version=POLICY_VERSION,
                source_ancestry_status='UNKNOWN', p_approved=None, lower_bound=None, upper_bound=None,
                bounds_status='PENDING_APPROVAL')
    try:
        tree = parse_candidate_ast(candidate)
    except (UnsupportedASTError, SyntaxError) as error:
        return dict(base, parameterization_status='UNKNOWN', reason=str(error),
                    auto_selection_allowed=False, p_proposed=None, parameters=[])
    material = {key: base[key] for key in ('candidate_id', 'candidate_instance_id', 'original_ast_sha256')}
    material['policy_version'] = POLICY_VERSION
    base['parameterization_id'] = hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()
    rows = enumerate_numeric_occurrences(tree, candidate['original_expression'])
    number = 0
    for row in rows:
        row.update(parameter_id=candidate['candidate_id'] + '::param::' + row['node_path'],
                   candidate_id=candidate['candidate_id'], candidate_instance_id=candidate['candidate_instance_id'],
                   parameterization_id=base['parameterization_id'], sharing_status='INDEPENDENT_BY_OCCURRENCE',
                   source_ancestry_status='UNKNOWN', lower_bound=None, upper_bound=None,
                   bounds_status='PENDING_APPROVAL')
        if row['parameter_role'] == 'PROPOSED_FREE':
            number += 1
            row['symbol'] = 'theta_' + str(number)
        else:
            row['symbol'] = None
    return dict(base, parameterization_status='REGISTERED_UNDER_PROPOSED_POLICY',
                auto_selection_allowed=False, parameters=rows, p_proposed=number)


def _locate(tree, path):
    if not isinstance(path, str) or not re.fullmatch(r'root(?:\.[a-z_]+(?:\[[0-9]+\])?)+', path):
        raise ValueError('Invalid AST node path')
    current = tree
    for part in path.split('.')[1:]:
        match = re.fullmatch(r'([a-z_]+)(?:\[([0-9]+)\])?', part)
        field, index = match.groups()
        if not isinstance(current, ast.AST) or field not in current._fields:
            raise ValueError('Path is not an AST field')
        parent = current
        value = getattr(current, field)
        if index is not None:
            if not isinstance(value, list) or int(index) >= len(value):
                raise ValueError('Invalid AST list index')
            parent, field = value, int(index)
            value = parent[field]
        current = value
    if not isinstance(current, ast.AST):
        raise ValueError('Path does not name an AST node')
    return parent, field, current


def _assign(parent, field, node):
    if isinstance(parent, list):
        parent[field] = node
    else:
        setattr(parent, field, node)


def parameterize_ast_by_path(original_ast, registry):
    if registry.get('parameterization_status') != 'REGISTERED_UNDER_PROPOSED_POLICY':
        raise ValueError('UNKNOWN candidate cannot be parameterized')
    if ast_sha256(original_ast) != registry['original_ast_sha256']:
        raise ValueError('Original AST SHA mismatch')
    result = copy.deepcopy(original_ast)
    expected = {row['node_path']: row for row in
                enumerate_numeric_occurrences(original_ast, registry['original_expression'])}
    if len(registry['parameters']) != len(expected):
        raise ValueError('Registry does not cover every literal occurrence')
    paths, ids, symbols = set(), set(), set()
    for row in registry['parameters']:
        if row['parameter_id'] in ids or row['node_path'] in paths:
            raise ValueError('Duplicate parameter identity or path')
        ids.add(row['parameter_id'])
        paths.add(row['node_path'])
        if (row['node_path'] not in expected
                or row['parameter_role'] != expected[row['node_path']]['parameter_role']
                or row['parameter_id'] != registry['candidate_id'] + '::param::' + row['node_path']):
            raise ValueError('UNKNOWN or inconsistent parameter identity/policy')
        parent, field, node = _locate(result, row['node_path'])
        if ast_dump(node) != row['original_node_ast']:
            raise ValueError('Literal changed at registered path')
        if row['parameter_role'] == 'PROPOSED_FREE':
            if not isinstance(node, ast.Constant) or row['symbol'] in symbols:
                raise ValueError('Invalid independent free occurrence')
            symbols.add(row['symbol'])
            _assign(parent, field, ast.copy_location(ast.Name(id=row['symbol'], ctx=ast.Load()), node))
    ast.fix_missing_locations(result)
    validate_ast(result)
    if len(symbols) != registry['p_proposed'] or registry['p_approved'] is not None:
        raise ValueError('Proposed counts must remain separate from unapproved scientific counts')
    return result


def initial_parameter_values(registry):
    return {row['symbol']: row['initial_value'] for row in registry['parameters']
            if row['parameter_role'] == 'PROPOSED_FREE'}


def bind_parameters_by_path(parameterized_ast, registry, values):
    expected = set(initial_parameter_values(registry))
    if set(values) != expected:
        raise ValueError('Parameter names must exactly match the registry')
    result = copy.deepcopy(parameterized_ast)
    for row in registry['parameters']:
        if row['parameter_role'] != 'PROPOSED_FREE':
            continue
        parent, field, node = _locate(result, row['node_path'])
        if not isinstance(node, ast.Name) or node.id != row['symbol']:
            raise ValueError('Parameterized symbol moved from its registered path')
        value = values[row['symbol']]
        try:
            finite = type(value) in (int, float) and math.isfinite(float(value))
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError('Only finite Python numeric parameter values are accepted')
        # Negative Constant nodes unparse as bare signed literals, which can
        # change precedence when used as a power base. Preserve the value with
        # Python's canonical signed-literal AST, including negative zero.
        literal = ast.Constant(value=abs(value))
        if math.copysign(1., value) < 0:
            literal = ast.UnaryOp(op=ast.USub(), operand=literal)
        _assign(parent, field, ast.copy_location(literal, node))
    validate_ast(result, allow_theta=False)
    return result


def restore_initial_parameters(parameterized_ast, registry):
    return bind_parameters_by_path(parameterized_ast, registry, initial_parameter_values(registry))


def validate_parameterized_ast(original_ast, parameterized_ast, registry, inputs, *, rtol=1e-12, atol=1e-12):
    if ast_sha256(original_ast) != registry['original_ast_sha256']:
        raise ValueError('Frozen AST identity mismatch')
    restored = restore_initial_parameters(parameterized_ast, registry)
    if ast_dump(restored) != ast_dump(original_ast):
        raise ValueError('Structure or literal identity changed during round trip')
    original = np.asarray(evaluate_ast(original_ast, inputs))
    bindings = dict(inputs)
    bindings.update(initial_parameter_values(registry))
    proposed = np.asarray(evaluate_ast(parameterized_ast, bindings))
    if original.shape != proposed.shape or not np.allclose(original, proposed, rtol=rtol, atol=atol):
        raise ValueError('Initial parameter values do not reproduce the original semantics')
    return dict(status='PASS', structure_restored_exactly=True,
                original_ast_sha256=ast_sha256(original_ast),
                restored_ast_sha256=ast_sha256(restored),
                max_abs_error=float(np.max(np.abs(original - proposed))),
                original_values=original.tolist(), parameterized_initial_values=proposed.tolist(),
                rtol=rtol, atol=atol, parameter_role_policy=POLICY,
                statistical_contract_status='PARAMETER_ROLE_POLICY_PENDING')
