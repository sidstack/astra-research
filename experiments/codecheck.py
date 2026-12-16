"""Tiny program synthesis on scalar requirements. Evaluate via a bounded AST interpreter."""
import ast,operator as op,sys,json,re
from tools.runner import WORK
OPS={ast.Add:op.add,ast.Sub:op.sub,ast.Mult:op.mul,ast.FloorDiv:op.floordiv,ast.Mod:op.mod,
     ast.Eq:op.eq,ast.NotEq:op.ne,ast.Lt:op.lt,ast.Gt:op.gt,ast.LtE:op.le,ast.GtE:op.ge}
SPECS=[
('absolute distance between x and y',lambda x,y:abs(x-y)),
('the larger input minus twice the smaller input',lambda x,y:max(x,y)-2*min(x,y)),
('number of boxes needed for x balls at capacity y per box',lambda x,y:(x+y-1)//y),
('x rounded down to the nearest multiple of y',lambda x,y:x//y*y),
('x rounded up to the nearest multiple of y',lambda x,y:(x+y-1)//y*y),
('square of the sum minus the sum of squares',lambda x,y:2*x*y),
('the sum capped at 15',lambda x,y:min(15,x+y)),
('one if x is divisible by y, zero otherwise',lambda x,y:int(x%y==0)),
('nonnegative difference x minus y, returning zero if negative',lambda x,y:max(0,x-y)),
('one if both numbers are odd, zero otherwise',lambda x,y:(x%2)*(y%2)),
('floor of the average',lambda x,y:(x+y)//2),
('perimeter of a rectangle with sides x and y',lambda x,y:2*(x+y)),
('the last decimal digit of x times y, taking the digit after multiplication',lambda x,y:x*y%10),
('difference between the squares of x and y, always returned as an absolute value',lambda x,y:abs(x*x-y*y)),
('one if x and y have different parity, zero otherwise',lambda x,y:(x+y)%2),
('sum of all integers from one through x, then add y',lambda x,y:x*(x+1)//2+y)]
def interpret(t,x,y):
    def f(u):return interpret(u,x,y)
    if isinstance(t,ast.Name):return dict(x=x,y=y)[t.id]
    if isinstance(t,ast.Constant) and type(t.value)==int and abs(t.value)<=1000:return t.value
    if isinstance(t,ast.BinOp):return OPS[type(t.op)](f(t.left),f(t.right))
    if isinstance(t,ast.UnaryOp) and isinstance(t.op,ast.USub):return -f(t.operand)
    if isinstance(t,ast.Compare) and len(t.ops)==1:return OPS[type(t.ops[0])](f(t.left),f(t.comparators[0]))
    if isinstance(t,ast.IfExp):return f(t.body if f(t.test) else t.orelse)
    if isinstance(t,ast.BoolOp):
        values=[f(k) for k in t.values]
        for val in values:
            if bool(val)==isinstance(t.op,ast.Or):return val
        return values[-1]
    if isinstance(t,ast.Call) and isinstance(t.func,ast.Name) and not t.keywords:
        return dict(min=min,max=max,abs=abs,int=int)[t.func.id](*(f(z) for z in t.args))
    raise ValueError('outside subset')
def assess(s,fn):
    try:
        tree=ast.parse(s,mode='eval')
        if len(list(ast.walk(tree)))>60:return 'large'
        for x in range(1,32):
            for y in range(1,18):
                out=interpret(tree.body,x,y)
                if out!=fn(x,y):return 'incorrect'
    except (ValueError,TypeError,SyntaxError,ArithmeticError,KeyError):return 'unsupported'
    return 'pass'
def run(name):
    p=WORK/'guard'/name;p.mkdir(parents=True,exist_ok=False);log=[]
    for task,fn in SPECS:
        print(json.dumps(dict(system='Return only one Python expression, no markdown. Allowed: x, y, integers, + - * // %, comparisons, and, or, conditional expression, min, max, abs and int.',text='For positive integers x and y, implement this as a Python expression: '+task+'.',limit=64)),flush=True)
        r=json.loads(input())
        log.append(dict(task=task,result=r,verdict=assess(r['answer'],fn) if r['finish']=='stop' else r['finish']))
        (p/'results.json').write_text(json.dumps(log))
        assert r['finish']!='transport'
    print('{}',flush=True)
if __name__=='__main__':run(sys.argv[1])
