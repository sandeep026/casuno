from dataclasses import dataclass, field

import casadi as cs


@dataclass
class Nlp:
    x: cs.MX
    x_lb: cs.DM | None = field(default=None)
    x_ub: cs.DM | None = field(default=None)
    f: cs.MX | None = field(default=None)
    g: cs.MX | None = field(default=None)
    g_lb: cs.DM | None = field(default=None)
    g_ub: cs.DM | None = field(default=None)

    def __post_init__(self):

        self.set_defaults()
        self.typechecks()
        self.scopechecks()
        self.shapechecks()
        self.boundchecks()

    def set_defaults(self):

        if self.f is None:
            self.f = cs.MX(0)

        if self.x_lb is None:
            self.x_lb = cs.DM([-cs.DM.inf()] * self.x.numel())
        if self.x_ub is None:
            self.x_ub = cs.DM([cs.DM.inf()] * self.x.numel())

        if self.g is None:
            self.g_lb = None
            self.g_ub = None

    def typechecks(self):
        names = ["x_lb", "x_ub", "g_lb", "g_ub"]
        for name in names:
            if getattr(self, name) is not None and not isinstance(
                getattr(self, name), cs.DM
            ):
                raise TypeError(f"{name} must be a DM")

        names = ["x", "f", "g"]
        for name in names:
            if getattr(self, name) is not None and not isinstance(
                getattr(self, name), cs.MX
            ):
                raise TypeError(f"{name} must be a MX")

    def scopechecks(self):
        #        if not self.x.is_symbolic():
        #            raise ValueError("x must be pure symbolic primitive")
        if self.g is not None and Nlp._undeclared_mx_deps(self.g, self.x):
            raise ValueError("g is not constructed using x alone")
        if Nlp._undeclared_mx_deps(self.f, self.x):
            raise ValueError("f is not constructed using x alone")

    @staticmethod
    def _undeclared_mx_deps(expr: cs.MX, x: cs.MX) -> list[cs.MX]:
        x_syms = {(v.name(), v.shape) for v in cs.symvar(x)}
        return [v for v in cs.symvar(expr) if (v.name(), v.shape) not in x_syms]

    def shapechecks(self):
        if self.f.shape != (1, 1):
            raise ValueError(
                f"Objective must be a scalar but recieved shape {self.f.shape}"
            )

        if not (self.x.shape == self.x_lb.shape == self.x_ub.shape):
            raise ValueError(
                f"Decision vector dimension ({self.x.shape}) don't match\
                the bounds x_lb ({self.x_lb.shape}) and x_ub ({self.x_ub.shape})"
            )

        if (
            self.g is not None
            and not (self.g.shape == self.g_lb.shape == self.g_ub.shape)
            and self.g.is_column()
            and self.g_lb.is_column()
            and self.g_ub.is_column()
        ):
            raise ValueError(
                f"Constraint vector g dimension ({self.g.shape}) don't match\
                the bounds g_lb ({self.g_lb.shape}) and g_ub ({self.g_ub.shape})"
            )

    def boundchecks(self):
        if (cs.sum1(self.x_lb > self.x_ub)) >= 1:
            raise ValueError("x_lb must be lower than x_ub")

        if self.g is not None and (cs.sum1(self.g_lb > self.g_ub)) >= 1:
            raise ValueError("g_lb must be lower than g_ub")
