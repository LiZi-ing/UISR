"""Safe allowlisted AST certification; exact family/domain, never metrics."""
import ast,math
import sympy as s
X=s.symbols('x0 x1',real=True)
CONTRACT={'authority':'Explicit user F1/F2 contract','F1_LINEAR':'0.20 + 0.05*x0 + 0.10*x1','F2_INTERACTION':'0.20 + 0.08*x0*x1','domain':'real x0,x1; original expression must be defined on required domain','nondegeneracy':'All required variable-bearing coefficients nonzero; intercept may be zero','equivalence':'Exact polynomial identity after expansion, preserving original domain restrictions; no RMSE/BIC','converter_version':'SAFE_NODE_ALLOWLIST_2'}
FUNCTIONS={'sin':s.sin,'cos':s.cos,'exp':s.exp,'log':s.log,'sqrt':s.sqrt,'Abs':s.Abs,'abs':s.Abs}
class UnsupportedNode(ValueError):pass

def convert(n,conditions=None,path='root'):
    if conditions is None:conditions=[]
    def child(v,suffix):return convert(v,conditions,path+suffix)
    if isinstance(n,ast.Expression):return child(n.body,'.body')
    if isinstance(n,ast.Constant) and type(n.value) in (int,float) and math.isfinite(n.value):return s.Rational(str(n.value))
    if isinstance(n,ast.Name):
        if n.id in ('x0','x1'):return X[int(n.id[1])]
        if n.id=='E':return s.E
        if n.id=='pi':return s.pi
    if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):return child(n.operand,'.operand')*(-1 if isinstance(n.op,ast.USub) else 1)
    if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in FUNCTIONS and not n.keywords and len(n.args)==1:
        a=child(n.args[0],'.args[0]')
        if n.func.id in ['log','sqrt']:conditions.append(('positive' if n.func.id=='log' else 'nonnegative',a,path))
        return FUNCTIONS[n.func.id](a)
    if isinstance(n,ast.BinOp):
        a,b=child(n.left,'.left'),child(n.right,'.right')
        if isinstance(n.op,ast.Add):return a+b
        if isinstance(n.op,ast.Sub):return a-b
        if isinstance(n.op,ast.Mult):return a*b
        if isinstance(n.op,ast.Div):conditions.append(('nonzero',b,path+'.right'));return a/b
        if isinstance(n.op,ast.Pow) and b.is_Integer and abs(b)<=20:
            if b<0:conditions.append(('nonzero',a,path+'.left'))
            return a**b
    raise UnsupportedNode('Unsupported '+type(n).__name__+' at '+path+': '+ast.dump(n,include_attributes=False))

def certify(expression,dataset):
    if dataset not in ('F1_LINEAR','F2_INTERACTION'):raise ValueError('Unknown dataset')
    try:
        tree=ast.parse(expression,mode='eval')
        if len(list(ast.walk(tree)))>500:raise UnsupportedNode('AST size exceeds fixed500-node symbolic safety limit')
        conditions=[];value=convert(tree,conditions);restrictions=[dict(kind=k,expression=str(v),node_path=p) for k,v,p in conditions]
        details=dict(domain_restrictions=restrictions,safe_symbolic_expression=str(value),converter_version=CONTRACT['converter_version'])
        if value.has(s.zoo,s.nan,s.oo,-s.oo):return dict(status='FALSE',reason='Expression contains undefined/nonfinite value',**details)
        missing=[str(x) for x in X if x not in value.free_symbols]
        if missing:return dict(status='FALSE',reason='Independent of required variable(s) '+','.join(missing)+'; target requires nonzero variable-bearing coefficients on a 2D domain',proof={'free_symbols':sorted(str(x) for x in value.free_symbols),'missing_required_variables':missing},**details)
        try:poly=s.Poly(s.expand(value),*X)
        except s.PolynomialError:return dict(status='UNKNOWN',reason='Safe conversion succeeded but non-polynomial algebraic-equivalence proof is not implemented',**details)
        required={(1,0),(0,1)} if dataset=='F1_LINEAR' else {(1,1)};terms=dict(poly.terms());allowed=required|{(0,0)}
        if set(terms)-allowed or any(terms.get(k,0)==0 for k in required):return dict(status='FALSE',reason='Exact polynomial contains extra monomials or a required nonzero coefficient is absent',coefficients={str(k):str(v) for k,v in terms.items()},**details)
        for kind,v,path in conditions:
            valid=(v.is_nonzero is True) if kind=='nonzero' else (v.is_positive is True if kind=='positive' else v.is_nonnegative is True)
            if not valid:return dict(status='UNKNOWN',reason='Polynomial family matches but original expression global domain restriction remains unproved at '+path,**details)
        return dict(status='TRUE',reason='Exact polynomial family, required nonzero coefficients and global domain proven',coefficients={str(k):str(v) for k,v in terms.items()},domain='R^2',**details)
    except (ValueError,TypeError,SyntaxError,NotImplementedError,OverflowError) as e:return dict(status='UNKNOWN',reason=str(e),converter_version=CONTRACT['converter_version'])
