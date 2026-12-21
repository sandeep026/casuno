import casadi as cs

from casuno.nlp import Nlp


def hs071() -> tuple[Nlp, list[float]]:
    """Construct the Hock-Schittkowski #71 NLP and its standard starting point."""
    x = cs.MX.sym("x", 4, 1)
    x0, x1, x2, x3 = x[0], x[1], x[2], x[3]

    f = x0 * x3 * (x0 + x1 + x2) + x2
    g = cs.vertcat(
        x0 * x1 * x2 * x3,
        x0**2 + x1**2 + x2**2 + x3**2,
    )

    x_lb = cs.DM([1.0, 1.0, 1.0, 1.0])
    x_ub = cs.DM([5.0, 5.0, 5.0, 5.0])

    g_lb = cs.DM([25.0, 40.0])
    g_ub = cs.DM([cs.DM.inf(), 40.0])

    nlp = Nlp(
        x=x,
        x_lb=x_lb,
        x_ub=x_ub,
        f=f,
        g=g,
        g_lb=g_lb,
        g_ub=g_ub,
    )
    x0_init = [1.0, 5.0, 5.0, 1.0]
    return nlp, x0_init


def hs015() -> tuple[Nlp, list[float]]:
    """Construct the Hock-Schittkowski #15 NLP and its standard starting point."""
    x = cs.MX.sym("x", 2, 1)
    x0, x1 = x[0], x[1]

    f = 100.0 * (x1 - x0**2) ** 2 + (1.0 - x0) ** 2
    g = cs.vertcat(
        x0 * x1 - 1.0,
        x0 + x1**2,
    )

    x_lb = cs.DM([-cs.inf, -cs.inf])
    x_ub = cs.DM([0.5, cs.inf])

    g_lb = cs.DM([0.0, 0.0])
    g_ub = cs.DM([cs.inf, cs.inf])

    nlp = Nlp(
        x=x,
        x_lb=x_lb,
        x_ub=x_ub,
        f=f,
        g=g,
        g_lb=g_lb,
        g_ub=g_ub,
    )
    x0_init = [-2.0, 1.0]
    return nlp, x0_init
