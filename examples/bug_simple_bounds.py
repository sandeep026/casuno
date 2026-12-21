import casadi as cs

# hs015
opti = cs.Opti()
x = opti.variable()
y = opti.variable()
objective = 100 * (y - x**2) ** 2 + (1 - x) ** 2
opti.minimize(objective)
# inf = cs.DM.inf()
inf = 1e16
opti.subject_to(opti.bounded(0, x * y - 1, inf))
opti.subject_to(opti.bounded(0, x + y**2, inf))
opti.subject_to(opti.bounded(-inf, x - 0.5, 0))

g_i, lbx, ubx, _, _ = cs.detect_simple_bounds(
    opti.x, opti.p, opti.g, opti.lbg, opti.ubg
)

print(g_i, "[0, 1]")
print(cs.evalf(lbx), "[-inf, -inf]")
print(cs.evalf(ubx), "[0.5, inf]")
