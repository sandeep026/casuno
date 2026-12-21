# casuno

Uno is a modular C++ framework for non-linear optimization and exposes a python API [unopy](https://github.com/cvanaret/Uno)
Writing the objective, constraints and their derivatives is cumbersome and boilerplate code. More over it is difficult to provide sparsity patterns to uno which can be difficult by hand.

Casuno (casadi <--> casADi+Uno)
Leveraging the symbolic and autodiff package casadi, Nlp a modelling class for optimization is provided to the user which is compatible with the Uno. Casuno has nlp2uno func which creates the func and func derivative callbacks required for uno and
created the unopy.model object. Now, user simply needs to configre the solver.

Although the same functionality available the opti in casadi, its stuck to an older release. As uno is actively evolving, latest patches and improvements can be used and test via unopy. Casuno makes this process much simpler.

If you already have a optimization problem in opti, use the opti2nlp func which converts the opti object to a nlp object.
A bug is nan which can be avoided by setting inf bounds explicityl with a large finite value.

Initially, the callbacks converted DM to numpyarrays via full. Not an issue for small sizes but scales poorly when problem is large. To boost the performance the buffer protocol is implemented in casadi.functions is used to provided direct memory access
to the evaluated functions.

## Prerequisites & Installation

1. Python 3.14
2. CasADi
3. Unopy

Installation can be done either via pip or poetry (recommended).

```bash
pip install git+https://github.com/sandeep026/casuno.git
```

```bash
poetry install
```

---

## Quickstart

---

## Core Components

## Running Benchmarks & Tests

### Quick start
