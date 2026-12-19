import unopy
from nlp_examples import make_hs015

from casuno.nlp2uno import print_stats, set_unomodel

nlp, x0 = make_hs015()
# nlp, x0 = racecar_ocp(n=100)
# unomodel = casuno(nlp, x0)
unomodel = set_unomodel(nlp, x0, True)
solver = unopy.UnoSolver()
solver.set_preset("filtersqp")
solver.set_option("QP_solver", "BQPD")
solver.set_option("hessian_model", "exact")
# solver.set_option("inertia_correction_strategy", "primal")
result = solver.optimize(unomodel)
print("-" * 50)
print_stats(result=result)
