import unopy

# from casuno import opti2unomodel, print_stats
from opti_examples import hs015, kelly_ocp, racecar_ocp

from casuno.nlp2uno import print_stats, set_unomodel
from casuno.opti2uno import opti2nlp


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
opti_problems = [racecar_ocp, kelly_ocp]

for problem in opti_problems:
    opti, x0, xsol = problem(n=100, solve=False)
    nlp = opti2nlp(opti)
    model = set_unomodel(nlp=nlp, x0=x0)
    solver = unopy.UnoSolver()
    for preset in presets:
        result = preset(nlp, x0)
        print_stats(result=result)
        print("-" * 100)

opti, x0, xsol = hs015()
nlp = opti2nlp(opti)
model = set_unomodel(nlp=nlp, x0=x0)
solver = unopy.UnoSolver()
for preset in presets:
    result = preset(nlp, x0)
    print_stats(result=result)
    print("-" * 100)
