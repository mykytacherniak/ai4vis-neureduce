"""Linear-MBA helpers without torch: expression -> {term kind: coefficient}, corner signature."""
import ast, itertools, re
from collections import Counter

_SAFE = re.compile(r"[a-z0-9&|^~+\-*() ]+")
_BIN = {ast.BitAnd: lambda a, b: a & b, ast.BitOr: lambda a, b: a | b, ast.BitXor: lambda a, b: a ^ b,
        ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b}

def parse(expr):
    if not isinstance(expr, str) or not _SAFE.fullmatch(expr) or re.search(r"[0-9][a-z]|[a-z][a-z0-9]", expr):
        raise ValueError(expr)
    return ast.parse(expr, mode="eval").body

def ev(n, env):
    if isinstance(n, ast.BinOp): return _BIN[type(n.op)](ev(n.left, env), ev(n.right, env))
    if isinstance(n, ast.UnaryOp):
        v = ev(n.operand, env)
        return -v if isinstance(n.op, ast.USub) else (~v if isinstance(n.op, ast.Invert) else v)
    if isinstance(n, ast.Name): return env[n.id]
    if isinstance(n, ast.Constant): return n.value
    raise ValueError

def _bitwise(n):
    if isinstance(n, ast.Name): return True
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Invert): return _bitwise(n.operand)
    return isinstance(n, ast.BinOp) and isinstance(n.op, (ast.BitAnd, ast.BitOr, ast.BitXor)) and _bitwise(n.left) and _bitwise(n.right)

def _const(n):
    return isinstance(n, ast.Constant) or (isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)) and _const(n.operand))

def tt(n, names):
    return "".join(str(ev(n, dict(zip(names, b))) & 1) for b in itertools.product((0, 1), repeat=len(names)))

def terms(expr, names=("x", "y")):
    """{truth table over `names` or 'const': coefficient}; raises ValueError if not linear MBA."""
    out = Counter()
    def walk(n, s):
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub)):
            walk(n.left, s); walk(n.right, s if isinstance(n.op, ast.Add) else -s)
        elif _const(n): out["const"] += s * ev(n, {})
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            walk(n.operand, -s if isinstance(n.op, ast.USub) else s)
        elif _bitwise(n): out[tt(n, names)] += s
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult) and _const(n.left): walk(n.right, s * ev(n.left, {}))
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult) and _const(n.right): walk(n.left, s * ev(n.right, {}))
        else: raise ValueError
    walk(parse(expr), 1)
    return {k: v for k, v in out.items() if v}
