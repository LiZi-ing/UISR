import ast
from dataclasses import dataclass
import numpy as np
FUNCTIONS={'sin':np.sin,'cos':np.cos,'exp':np.exp,'log':np.log,'sqrt':np.sqrt}
CONSTANTS={'E':np.e,'pi':np.pi}
@dataclass(frozen=True)
class Parameter:
    name: str
    initial: float
    free: bool=True
    lower: float=-np.inf
    upper: float=np.inf
class ParameterRegistry:
    def __init__(self,template,variables,parameters):
        if parameters is None:raise ValueError('UNKNOWN_PARAMETER_IDENTITY')
        self.template=str(template);self.variables=tuple(variables);self.parameters=tuple(parameters)
        names=[p.name for p in self.parameters]
        if len(set(names))!=len(names) or set(names)&set(variables) or set(names)&(set(FUNCTIONS)|set(CONSTANTS)):raise ValueError('Ambiguous parameter identity')
        if len(set(variables))!=len(variables) or set(variables)&(set(FUNCTIONS)|set(CONSTANTS)):raise ValueError('Ambiguous variable identity')
        for p in self.parameters:
            if not p.name.isidentifier() or not np.isfinite(p.initial) or not p.lower<=p.initial<=p.upper or p.free and not p.lower<p.upper:raise ValueError('Invalid parameter specification')
        self.tree=ast.parse(self.template,mode='eval')
        allowed=(ast.Expression,ast.BinOp,ast.UnaryOp,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.Pow,ast.USub,ast.UAdd,ast.Call,ast.Name,ast.Load,ast.Constant)
        for n in ast.walk(self.tree):
            if not isinstance(n,allowed):raise ValueError('Unsupported AST')
            if isinstance(n,ast.Call) and (not isinstance(n.func,ast.Name) or n.func.id not in FUNCTIONS or len(n.args)!=1 or n.keywords):raise ValueError('Unsupported function')
            if isinstance(n,ast.Constant) and (type(n.value) not in (int,float) or not np.isfinite(n.value)):raise ValueError('Only finite numeric constants')
        used={n.id for n in ast.walk(self.tree) if isinstance(n,ast.Name)}-set(FUNCTIONS)-set(CONSTANTS)
        if not used<=set(variables)|set(names) or not set(names)<=used:raise ValueError('UNKNOWN_PARAMETER_IDENTITY')
        self.code=compile(self.tree,'<registered_candidate>','eval');self.free=tuple(p for p in self.parameters if p.free)
        self.structure=ast.dump(self.tree,include_attributes=False)
    def values(self,theta):
        if len(theta)!=len(self.free):raise ValueError('Parameter dimensions')
        free=dict(zip([p.name for p in self.free],theta));return {p.name:free[p.name] if p.free else p.initial for p in self.parameters}
    def evaluate(self,X,theta):
        X=np.asarray(X,np.float64)
        if X.ndim!=2 or X.shape[1]!=len(self.variables):raise ValueError('Input variables mismatch')
        context=dict(FUNCTIONS);context.update(CONSTANTS);context.update({v:X[:,i] for i,v in enumerate(self.variables)});context.update(self.values(theta))
        with np.errstate(all='ignore'):y=np.asarray(eval(self.code,{'__builtins__':{}},context),np.float64)
        y=np.broadcast_to(y,(len(X),))
        if not np.all(np.isfinite(y)):raise ValueError('Nonfinite/domain-invalid candidate')
        return y
    def expression(self,theta):
        values=self.values(theta)
        class Bind(ast.NodeTransformer):
            def visit_Name(self,n):return ast.copy_location(ast.Constant(float(values[n.id])),n) if n.id in values else n
        tree=Bind().visit(ast.parse(self.template,mode='eval'));return ast.unparse(ast.fix_missing_locations(tree))
