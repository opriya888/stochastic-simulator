"""Parser for the small Antimony-subset model language.

Produces a Model object with species, reactions, stoichiometry and rate
constants. Errors are reported as ModelError with a line number when the
problem is tied to a line.
"""
import re
from dataclasses import dataclass, field

import numpy as np

IDENT = r"[A-Za-z][A-Za-z0-9_]*"
NUMBER = r"[0-9]+(?:\.[0-9]*)?(?:[eE][-+]?[0-9]+)?|\.[0-9]+(?:[eE][-+]?[0-9]+)?"

_assign_re = re.compile(rf"^({IDENT})\s*=\s*({NUMBER})$")
_term_re = re.compile(rf"^(?:([0-9]+)\s*)?(\$)?\s*({IDENT})$")


class ModelError(Exception):
    """Raised for any problem with the model text."""

    def __init__(self, message, line=None):
        self.line = line
        self.message = message
        super().__init__(f"Line {line}: {message}" if line else message)


@dataclass
class Reaction:
    name: str
    reactants: dict   # species -> stoichiometry
    products: dict    # species -> stoichiometry
    rate: str         # name of rate constant
    line: int = 0


@dataclass
class Model:
    species: list = field(default_factory=list)       # ordered, includes boundary
    boundary: set = field(default_factory=set)
    reactions: list = field(default_factory=list)
    initial: dict = field(default_factory=dict)       # species -> int
    constants: dict = field(default_factory=dict)     # name -> float

    # ---- derived structures (built by finalize) ----
    def finalize(self):
        idx = {s: i for i, s in enumerate(self.species)}
        self.index = idx
        R, S = len(self.reactions), len(self.species)
        # net change per reaction (boundary species never change)
        self.stoich = np.zeros((R, S), dtype=np.int64)
        self.k = np.zeros(R)
        # reactant index arrays for fast propensities; -1 means unused
        self.r1 = np.full(R, -1, dtype=np.int64)
        self.r2 = np.full(R, -1, dtype=np.int64)
        self.kind = np.zeros(R, dtype=np.int64)  # 0: zero-order, 1: A, 2: A+B, 3: 2A
        for j, rx in enumerate(self.reactions):
            self.k[j] = self.constants[rx.rate]
            for s, n in rx.reactants.items():
                if s not in self.boundary:
                    self.stoich[j, idx[s]] -= n
            for s, n in rx.products.items():
                if s not in self.boundary:
                    self.stoich[j, idx[s]] += n
            items = list(rx.reactants.items())
            total = sum(n for _, n in items)
            if total == 0:
                self.kind[j] = 0
            elif total == 1:
                self.kind[j] = 1
                self.r1[j] = idx[items[0][0]]
            elif len(items) == 2:
                self.kind[j] = 2
                self.r1[j], self.r2[j] = idx[items[0][0]], idx[items[1][0]]
            else:
                self.kind[j] = 3
                self.r1[j] = idx[items[0][0]]
        self.x0 = np.array([self.initial[s] for s in self.species], dtype=np.int64)
        self.reaction_names = [r.name for r in self.reactions]
        return self

    def propensities(self, x):
        """Mass-action propensities for state vector x (int array)."""
        a = np.empty(len(self.reactions))
        for j in range(len(a)):
            kd = self.kind[j]
            if kd == 0:
                a[j] = self.k[j]
            elif kd == 1:
                a[j] = self.k[j] * x[self.r1[j]]
            elif kd == 2:
                a[j] = self.k[j] * x[self.r1[j]] * x[self.r2[j]]
            else:
                n = x[self.r1[j]]
                a[j] = self.k[j] * n * (n - 1) / 2.0
        return a


def _parse_side(text, lineno):
    text = text.strip()
    result = {}
    boundary = set()
    if text == "":
        return result, boundary
    for part in text.split("+"):
        part = part.strip()
        m = _term_re.match(part)
        if not m:
            raise ModelError(f"syntax error - cannot read term '{part}'", lineno)
        n = int(m.group(1)) if m.group(1) else 1
        if n < 1:
            raise ModelError("stoichiometry must be a positive integer", lineno)
        sp = m.group(3)
        if m.group(2):
            boundary.add(sp)
        result[sp] = result.get(sp, 0) + n
    return result, boundary


def parse_model(text):
    """Parse model text into a finalized Model. Raises ModelError."""
    model = Model()
    species_seen = []
    assignments = {}  # name -> (value, line)
    auto = 0
    names_used = set()

    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue

        if "->" in line:
            # optional "name:" prefix
            name = None
            body = line
            if ":" in line:
                head, body = line.split(":", 1)
                head = head.strip()
                if not re.fullmatch(IDENT, head):
                    raise ModelError(f"syntax error - bad reaction name '{head}'", lineno)
                name = head
            if ";" not in body:
                raise ModelError('syntax error - expected ";" followed by a rate constant', lineno)
            eq, rate = body.split(";", 1)
            rate = rate.strip()
            if not re.fullmatch(IDENT, rate):
                raise ModelError(
                    f"syntax error - rate must be a single constant name, got '{rate}'", lineno)
            if eq.count("->") != 1:
                raise ModelError('syntax error - expected exactly one "->"', lineno)
            lhs, rhs = eq.split("->")
            reac, b1 = _parse_side(lhs, lineno)
            prod, b2 = _parse_side(rhs, lineno)
            if sum(reac.values()) > 2:
                raise ModelError("more than two reactant molecules", lineno)
            auto += 1
            if name is None:
                name = f"J{auto}"
            if name in names_used:
                raise ModelError(f"duplicate reaction name '{name}'", lineno)
            names_used.add(name)
            model.boundary |= b1 | b2
            for s in list(reac) + list(prod):
                if s not in species_seen:
                    species_seen.append(s)
            model.reactions.append(Reaction(name, reac, prod, rate, lineno))
        elif "=" in line and ";" not in line:
            m = _assign_re.match(line)
            if not m:
                raise ModelError('syntax error - expected "name = number"', lineno)
            nm = m.group(1)
            if nm in assignments:
                raise ModelError(f"'{nm}' is assigned more than once", lineno)
            assignments[nm] = (float(m.group(2)), lineno)
        elif ";" in line:
            raise ModelError('syntax error - expected "->" in reaction', lineno)
        else:
            raise ModelError('syntax error - expected "->" (reaction) or "=" (assignment)', lineno)

    if not model.reactions:
        raise ModelError("model has no reactions")

    # a species is boundary if marked $ anywhere; check consistency of use
    model.species = species_seen
    rate_names = {rx.rate for rx in model.reactions}
    for s in species_seen:
        if s in rate_names:
            raise ModelError(f"'{s}' is used as both a species and a rate constant")

    for s in species_seen:
        if s not in assignments:
            raise ModelError(f'Missing value for symbol "{s}"')
        v, ln = assignments[s]
        if v != int(v):
            raise ModelError(f"initial amount of '{s}' must be a whole number", ln)
        model.initial[s] = int(v)
    for k in sorted(rate_names, key=lambda n: [r.rate for r in model.reactions].index(n)):
        if k not in assignments:
            raise ModelError(f'Missing value for symbol "{k}"')
        model.constants[k] = assignments[k][0]
        if assignments[k][0] < 0:
            raise ModelError(f"rate constant '{k}' must be non-negative", assignments[k][1])

    return model.finalize()
