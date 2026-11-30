"""Strict feedback encoding into the existing GP prefix-token vocabulary.

Numeric feedback literals are fixed terminals, never generic optimizable C.
No expansion, rounding, unknown-leaf fallback, or implicit parameter inference.
"""
import ast
import math
import sympy as sp

from .exp_tree_node import Expression


def expression_to_tokens(expr, config):
    source = str(expr)
    root = ast.parse(source, mode='eval').body
    names = {v.str_name: k for k, v in config.exp_dict.items()
             if v.type_name != 'FeedbackLiteral'}
    literals = {sp.srepr(v.literal_value): k for k, v in config.exp_dict.items()
                if v.type_name == 'FeedbackLiteral'}
    pending = {}

    def literal(value):
        value = sp.sympify(value)
        if (value.free_symbols or value.is_real is not True or value.is_finite is not True
                or not math.isfinite(float(value))):
            raise ValueError(f'Invalid feedback constant: {value}')
        identity = sp.srepr(value)
        if identity not in literals:
            token = max(config.exp_dict.keys(), default=-1) + 1 + len(pending)
            literals[identity] = token
            node = Expression(0, float(value), '(' + str(value) + ')', 'literal:' + identity)
            node.type = token
            node.type_name = 'FeedbackLiteral'
            node.literal_value = value
            pending[token] = node
        return [literals[identity]]

    def op(name, *args):
        if name not in names:
            raise ValueError(f'Unsupported feedback operator: {name}')
        token = names[name]
        if config.exp_dict[token].child != len(args):
            raise ValueError(f'Invalid arity: {name}')
        if (getattr(config, 'material_operator_set', None) == 'EIGHTOPS_V3'
                and 1 + sum(len(child) for child in args) > 500):
            raise ValueError('Material feedback exceeds the existing 500-node safety limit')
        return [token] + [t for child in args for t in child]

    def visit(node):
        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                raise ValueError('Only real numeric literals are supported')
            return literal(sp.sympify(ast.get_source_segment(source, node)))
        if isinstance(node, ast.Name):
            # PSE uses zero-based lowercase names; GP uses one-based uppercase.
            name = node.id
            if name.startswith('x') and name[1:].isdigit():
                name = 'X' + str(int(name[1:]) + 1)
            if name in names and name.startswith('X') and name[1:].isdigit():
                return [names[name]]
            if name in ('pi', 'E'):
                return literal(sp.pi if name == 'pi' else sp.E)
            raise ValueError(f'Unknown feedback variable or unbound parameter: {node.id}')
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            if isinstance(node.operand, ast.Constant):
                return literal(sp.sympify(ast.get_source_segment(source, node)))
            child = visit(node.operand)
            return child if isinstance(node.op, ast.UAdd) else op('Mul', literal(-1), child)
        if isinstance(node, ast.BinOp):
            if (isinstance(node.op, ast.Pow)
                    and getattr(config, 'material_operator_set', None) == 'EIGHTOPS_V3'):
                # Native square/sqrt printers and simplifiers use ** syntax.
                # Re-encode integer/dyadic aliases using only N2/Sqrt/Mul/Div,
                # never register a general power primitive or fit an exponent.
                def rational(n):
                    if isinstance(n, ast.Constant) and type(n.value) in (int, float) and math.isfinite(float(n.value)):
                        return sp.Rational(ast.get_source_segment(source, n))
                    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
                        v = rational(n.operand)
                        return -v if isinstance(n.op, ast.USub) else v
                    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
                        a, b = rational(n.left), rational(n.right)
                        if b != 0: return a/b
                    raise ValueError('Eight-operator power notation is not a square/sqrt alias')
                p = rational(node.right)
                numerator, denominator = int(p.p), int(p.q)
                if denominator & (denominator - 1):
                    raise ValueError('Exponent cannot be encoded by square/sqrt operators')
                if abs(numerator).bit_length() + denominator.bit_length() > 500:
                    raise ValueError('Square/sqrt alias exceeds the existing 500-node safety limit')
                base = visit(node.left)
                if numerator == 0:
                    return op('Add', op('Sub', base, base), literal(1))
                while denominator > 1:
                    base = op('Sqrt', base); denominator //= 2
                result, factor, n = None, base, abs(numerator)
                while n:
                    if n & 1: result = factor if result is None else op('Mul', result, factor)
                    n //= 2
                    if n: factor = op('N2', factor)
                return op('Div', literal(1), result) if numerator < 0 else result
            if (isinstance(node.op, ast.Pow)
                    and getattr(config, 'power_exponent_policy', None) == 'NUMERIC_LEAF_ONLY_FIXED'):
                exponent = node.right
                if isinstance(exponent, ast.UnaryOp) and isinstance(exponent.op, (ast.USub, ast.UAdd)):
                    exponent = exponent.operand
                if not (isinstance(exponent, ast.Constant) and type(exponent.value) in (int, float)
                        and math.isfinite(float(exponent.value))):
                    raise ValueError('Material Pow exponent must be a finite numeric leaf, not an expression')
            left, right = visit(node.left), visit(node.right)
            binary = {ast.Add: 'Add', ast.Sub: 'Sub', ast.Mult: 'Mul', ast.Div: 'Div'}
            if type(node.op) in binary:
                return op(binary[type(node.op)], left, right)
            if isinstance(node.op, ast.Pow):
                if 'Pow' in names:
                    return op('Pow', left, right)
                power = sp.sympify(ast.get_source_segment(source, node.right))
                if power.is_Integer and abs(int(power)) <= 100:
                    n = int(power)
                    result = literal(1) if n == 0 else list(left)
                    for _ in range(1, abs(n)):
                        result = op('Mul', result, left)
                    return op('Div', literal(1), result) if n < 0 else result
                if power == sp.Rational(1, 2) and 'Sqrt' in names:
                    return op('Sqrt', left)
                raise ValueError(f'Power cannot be represented by configured GP operators: {power}')
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            functions = {'sin': 'Sin', 'cos': 'Cos', 'exp': 'Exp', 'log': 'Log',
                         'sqrt': 'Sqrt', 'asin': 'Asin', 'atan': 'Atan'}
            if node.func.id in functions:
                return op(functions[node.func.id], *(visit(a) for a in node.args))
        raise ValueError(f'Unsupported feedback syntax: {ast.dump(node)}')

    tokens = visit(root)
    # Commit only after the entire expression has been validated.
    config.exp_dict.update(pending)
    return tokens
