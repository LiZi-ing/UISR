import sys

sys.path.append(".")
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # set gpu idx here for generating drmask

import numpy as np
import sympy
from tqdm import tqdm
from model.models import PSRN
import click


def material_domain_key(node):
    """AC equality only, with all operands/domain-restricting nodes retained.

    Addition/multiplication reassociation/permutation preserve the intersection
    of operand domains. No cancellation, constant folding, x/x=1, x*0=0,
    square-to-product, log/exp or power identities are applied.
    """
    import ast
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult)):
        tag = type(node.op).__name__
        values = []
        for child in (node.left, node.right):
            key = material_domain_key(child)
            if key[0] == tag:
                values.extend(key[1])
            else:
                values.append(key)
        return (tag, tuple(sorted(values, key=repr)))
    if isinstance(node, ast.AST):
        return (type(node).__name__, tuple((field, material_domain_key(value))
                                         for field, value in ast.iter_fields(node)))
    if isinstance(node, list):
        return tuple(material_domain_key(v) for v in node)
    return (type(node).__name__, node)


def generate_exact_material_mask(n_inputs, operators, save_dir, *, algebraic=False,
                                 replace_expected_sha=None):
    """Domain-conservative mask in native two-prefix-layer channel order.

    Only byte-identical AST structures are duplicates. No cancellation, power
    identity, numerical sampling or target values establish equivalence. This
    deliberately does not claim parity with the older SymPy hash-only policy.
    The caller must record and approve the policy before a scientific search.
    """
    import ast
    import hashlib
    import io
    from pathlib import Path
    required = ['Add', 'Sub', 'Mul', 'Div', 'Pow2', 'Sqrt', 'Log', 'Exp', 'Pow']
    if list(operators) not in (required, required[:-1]) or n_inputs not in (5, 7):
        raise ValueError('Explicit material grammar and 5/7 input slots required')
    required = list(operators)
    # Use the real native expression decoder, not a second symbolic network.
    net = PSRN(n_variables=n_inputs, operators=required,
               n_symbol_layers=2, device='cpu')
    net.current_expr_ls = [f'x{i}' for i in range(n_inputs)]
    mask = np.empty(net.out_dim, dtype=np.bool_)
    seen = set()
    for index in range(net.out_dim):
        expression = net.get_expr(index)
        tree = ast.parse(expression, mode='eval')
        # Native decoder emits square/sqrt as Pow nodes. Fail closed if a
        # future decoder introduces any function outside this grammar.
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name)
                    or node.func.id not in ('log', 'exp')):
                raise ValueError('Unexpected material decoder function')
        key = material_domain_key(tree) if algebraic else ast.dump(tree, include_attributes=False)
        mask[index] = key not in seen
        seen.add(key)
    stream = io.BytesIO()
    np.save(stream, mask, allow_pickle=False)
    payload = stream.getvalue()
    directory = Path(save_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'3_{n_inputs}_[{"_".join(required)}]_mask.npy'
    if path.exists():
        if path.read_bytes() != payload:
            if (replace_expected_sha is None or
                    hashlib.sha256(path.read_bytes()).hexdigest() != replace_expected_sha):
                raise ValueError('Existing mask differs; replacement requires exact prior candidate SHA')
            # Explicitly replacing an unapproved candidate, never a formal or
            # historical scientific resource. Caller retains prior SHA metadata.
            path.write_bytes(payload)
    else:
        with path.open('xb') as handle:
            handle.write(payload)
    return dict(path=str(path), sha256=hashlib.sha256(payload).hexdigest(),
                n_inputs=n_inputs, prefix_layers=2, total_layers=3,
                operators=required, channel_count=int(len(mask)),
                retained_channels=int(mask.sum()),
                policy=('NATIVE_AST_AC_DOMAIN_CONSERVATIVE_V2' if algebraic
                        else 'EXACT_NATIVE_AST_DOMAIN_CONSERVATIVE_V1'),
                policy_status='CANDIDATE_REQUIRES_APPROVAL',
                domain_proof=('AST equality plus Add/Mul associativity/commutativity only; all operand multiplicities and domain restrictions retained' if algebraic else
                              'Only identical native ASTs merged; domains and values identical without algebraic cancellation'),
                old_sympy_mask_parity_claim=False)


@click.command()
@click.option("--n_symbol_layers", type=int, help="Number of Symbol Layers.")
@click.option("--n_inputs", type=int, help="Number of PSRN Inputs.")
@click.option(
    "--ops",
    help="`basic` or `koza` or Operators List e.g. ['Add','Mul','Identity',...]",
)
@click.option("--save_dir", type=str, default="./dr_mask", help="Mask Save Dir")
def generate_dr_mask(n_symbol_layers, n_inputs, ops, save_dir):
    """
    generate DR mask of PSRN's DRLayer

    Example
    =======
    >>> python utils/gen_dr_mask.py --n_symbol_layers=3 --n_inputs=5 --ops=koza

    Returns:
        None : save mask to dir `./dr_mask`
    """

    if ops == "basic":
        ops = ["Add", "Mul", "Identity", "Neg", "Inv", "Sin", "Cos", "Exp", "Log"]
    elif ops == "koza":
        ops = [
            "Add",
            "Mul",
            "Sub",
            "Div",
            "Identity",
            "Neg",
            "Inv",
            "Sin",
            "Cos",
            "Exp",
            "Log",
        ]
    elif ops == "basic_sign":
        ops = ["Add", "Mul", "Identity", "Neg", "Inv", "Sign"]
    elif ops == "koza_sign":
        ops = ["Add", "Mul", "Sub", "Div", "Identity", "Sign"]
    else:
        print(ops)
        ops = eval(ops)
        print(ops)
        assert type(ops) == list

    input_variable_names = ["x{}".format(i + 1) for i in range(n_inputs)]

    n_layers = n_symbol_layers - 1
    qsrn = PSRN(
        n_variables=len(input_variable_names),
        operators=ops,
        n_symbol_layers=n_layers,
        device="cuda",
    )

    qsrn.current_expr_ls = input_variable_names

    out_expr_ls = []

    print("generating expressions ...")
    for out_index in tqdm(range(qsrn.out_dim)):
        expr = qsrn.get_expr(out_index)
        out_expr_ls.append(expr)

    print("sympifying ...")
    out_expr_sympy_ls = []
    for expr_str in tqdm(out_expr_ls):
        expr_sympy = sympy.sympify(expr_str)
        out_expr_sympy_ls.append(expr_sympy)

    out_expr_sympy_hash_ls = [hash(expr) for expr in out_expr_sympy_ls]

    def get_mask_ls():
        mask_ls = []
        select_expr_hash_ls = []
        for i in range(len(out_expr_sympy_hash_ls)):
            expr_hash = out_expr_sympy_hash_ls[i]

            if expr_hash not in select_expr_hash_ls:
                select_expr_hash_ls.append(expr_hash)
                mask_ls.append(True)
            else:
                mask_ls.append(False)
        return mask_ls

    print("removing duplicate expressions ...")
    mask_ls = get_mask_ls()
    # to numpy bool array
    mask_np = np.array(mask_ls)
    print("Final Expressions", mask_np.sum())

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    file_name = f'{n_layers + 1}_{len(input_variable_names)}_[{"_".join(ops)}]'
    # save
    p = f"{save_dir}/{file_name}_mask.npy"
    np.save(p, mask_np)
    print("Saved >>> {} <<<".format(p))


if __name__ == "__main__":
    generate_dr_mask()

