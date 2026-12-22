import unopy

# from casuno import opti2unomodel, print_stats
from nlp_examples import hs015, hs071, racecar_ocp

from casuno.nlp2uno import print_stats, set_unomodel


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
nlp_problems = [hs071, hs015]

for problem in nlp_problems:
    nlp, x0 = problem()
    model = set_unomodel(nlp=nlp, x0=x0)
    solver = unopy.UnoSolver()
    for preset in presets:
        result = preset(nlp, x0)
        print_stats(result=result)
        print("-" * 100)

nlp, x0 = racecar_ocp()
model = set_unomodel(nlp=nlp, x0=x0)
solver = unopy.UnoSolver()
for preset in presets:
    result = preset(nlp, x0)
    print_stats(result=result)
    print("-" * 100)
