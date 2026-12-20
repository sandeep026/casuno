import unopy

# from casuno import opti2unomodel, print_stats
from opti_examples import hs015, kelly_ocp, racecar_ocp

from casuno.opti2uno_v2 import print_stats, set_unomodel

# for discrete OCPs the discretization intervals can be set using n
# solve flag lets u solve nlp from within opti with IPOPT
opti, x0, xsol = kelly_ocp(n=100, solve=False)
# generate unopy model of NLP from opti
model = set_unomodel(nlp=opti, x0=x0)
solver = unopy.UnoSolver()
# create solver class and configure (ipopt/filtersqp)
# use the exact hessian. better than lbfgs is most cases tested
solver.set_preset("filtersqp")
solver.set_option("hessian_model", "exact")
# solver.set_option("inertia_correction_strategy", "primal")
result = solver.optimize(model)
print_stats(result=result)

opti, x0, xsol = racecar_ocp(n=100, solve=False)
model = set_unomodel(nlp=opti, x0=x0)
solver = unopy.UnoSolver()
solver.set_preset("filtersqp")
solver.set_option("hessian_model", "exact")
# solver.set_option("inertia_correction_strategy", "primal")
result = solver.optimize(model)
print_stats(result=result)


opti, x0, xsol = hs015(solve=False)
model = set_unomodel(nlp=opti, x0=x0)
solver = unopy.UnoSolver()
solver.set_preset("filtersqp")
solver.set_option("hessian_model", "exact")  # better than lbfgs
# solver.set_option("inertia_correction_strategy", "primal")
result = solver.optimize(model)
print_stats(result=result)
