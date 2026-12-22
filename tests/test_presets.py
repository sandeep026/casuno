from itertools import product

import casadi as cs
import numpy.testing as npt
import pytest
import unopy

from casuno.nlp2uno import set_unomodel
from casuno.opti2uno import opti2nlp

# for discrete OCPs the discretization intervals can be set using n
# solve flag lets u solve nlp from within opti with IPOPT


def preset_ipopt(nlp, x0):
    model = set_unomodel(nlp=nlp, x0=x0)
    solver = unopy.UnoSolver()
    solver.set_preset("ipopt")
    solver.set_option("hessian_model", "exact")  # better than lbfgs
    solver.set_option("inertia_correction_strategy", "primal")
    result = solver.optimize(model)
    return result


def preset_ipopt_hipo(nlp, x0):
    model = set_unomodel(nlp=nlp, x0=x0)
    solver = unopy.UnoSolver()
    solver.set_preset("ipopt")
    solver.set_option("linear_solver", "HIPO")  # better than lbfgs
    solver.set_option("inertia_correction_strategy", "primal")
    result = solver.optimize(model)
    return result


def preset_filtersqp(nlp, x0):
    model = set_unomodel(nlp=nlp, x0=x0)
    solver = unopy.UnoSolver()
    solver.set_preset("filtersqp")
    solver.set_option("hessian_model", "exact")  # better than lbfgs
    result = solver.optimize(model)
    return result


def preset_filterslp(nlp, x0):
    model = set_unomodel(nlp=nlp, x0=x0)
    solver = unopy.UnoSolver()
    solver.set_preset("filterslp")
    solver.set_option("LP_solver", "HIGHS")  # better than lbfgs
    solver.set_option("hessian_model", "exact")  # better than lbfgs
    result = solver.optimize(model)
    return result


def preset_filtersqp_hvp(nlp, x0):
    model = set_unomodel(nlp=nlp, x0=x0, hvp=True)
    solver = unopy.UnoSolver()
    solver.set_preset("filtersqp")
    solver.set_option("hessian_model", "exact")  # better than lbfgs
    result = solver.optimize(model)
    return result


presets = [
    preset_ipopt,
    preset_ipopt_hipo,
    preset_filtersqp,
    preset_filtersqp_hvp,
    preset_filterslp,
]


def get_initial(opti: cs.Opti) -> list:
    """
    obtain the initial value for the decision vector as a python list

    Parameters
    ----------
    opti : cs.Opti
        opti object

    Returns
    -------
    list
        list of initial values for decision vector
    """
    return opti.debug.value(opti.x, opti.initial()).flatten().tolist()


def hs015(solve=False) -> tuple:
    # optimal value -306.5
    opti = cs.Opti()
    x = opti.variable()
    y = opti.variable()
    objective = 100 * (y - x**2) ** 2 + (1 - x) ** 2
    opti.minimize(objective)
    inf = 1e16  # cs.DM.inf()
    opti.subject_to(opti.bounded(0, x * y - 1, inf))
    opti.subject_to(opti.bounded(0, x + y**2, inf))
    opti.subject_to(opti.bounded(-inf, x - 0.5, 0))
    opti.set_initial(x, -2)
    opti.set_initial(y, 1)
    if solve:
        opti.solver("ipopt", {"ipopt.print_level": 5})
        sol = opti.solve()
        ini = get_initial(opti=opti)
        ret = (opti, ini, sol)
    else:
        ini = get_initial(opti=opti)
        ret = (opti, ini, None)

    return ret


cases = [(func, preset) for (func), preset in product([hs015], presets)]


@pytest.mark.parametrize("func,preset", cases)
def test_sol_ipopt_unopy(func, preset) -> None:
    opti, x0, xsol = func(solve=True)
    nlp = opti2nlp(opti)
    result = preset(nlp, x0)

    print("testing - unopy solution vs. opti+IPOPT solution")
    npt.assert_allclose(
        xsol.value(opti.f), result.solution_objective, rtol=1e-5, atol=1e-8
    )
