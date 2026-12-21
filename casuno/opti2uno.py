import platform
import subprocess

import casadi as cs

from casuno.nlp import Nlp

if platform.system() == "Windows":
    subprocess.run("chcp 65001", shell=True)


def opti2nlp(opti: cs.Opti) -> Nlp:
    x_nlp = cs.MX.sym("x_nlp", opti.nx, 1)
    x_opti = opti.x
    if opti.np != 0:
        raise NotImplementedError("Opti with parameters not supported in casuno")
    f = cs.Function("f", [x_opti], [opti.f])
    f = f(x_nlp)
    g_i, lbx, ubx, _, _ = cs.detect_simple_bounds(
        opti.x, opti.p, opti.g, opti.lbg, opti.ubg
    )
    if g_i:
        g = cs.Function("g", [x_opti], [opti.g[g_i]])
        lbg = cs.Function("lbg", [x_opti], [opti.lbg[g_i]])
        ubg = cs.Function("ubg", [x_opti], [opti.ubg[g_i]])
        g = g(x_nlp)
        g_lb = lbg(0)
        g_ub = ubg(0)
    else:
        g = None
        g_lb = None
        g_ub = None

    nlp = Nlp(x_nlp, cs.evalf(lbx), cs.evalf(ubx), f, g, g_lb, g_ub)
    return nlp
