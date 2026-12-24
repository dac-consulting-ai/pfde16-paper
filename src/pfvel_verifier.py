"""
P-FVEL: Semantic Kripke-Belnap Model Checker, Translation Verifier,
Countermodel-Size Witnesses, and PSPACE Reduction Checks (v1.0.0).

Companion verification suite for:
  "Simultaneous Signed Assignments in a Four-Valued Modal Logic:
   Reduction, Countermodel Size, and Complexity"

Zero external dependencies (Python 3.10+ standard library only).
All runtime checks remain active even under `python -O`.

Author: Thomas Santori (dac. consulting)
License: MIT
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from itertools import product
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

N, T, F, B = (0, 0), (1, 0), (0, 1), (1, 1)
FOUR = (N, T, F, B)
SHORT = {N: "N", T: "T", F: "F", B: "B"}


def check(cond: bool, msg: str) -> None:
    """Explicit runtime check active even under python -O."""
    if not cond:
        raise RuntimeError(f"Verification failed: {msg}")


# --- 4-valued dynamic modal syntax (L_0 and L_dyn) ---

@dataclass(frozen=True)
class Atom:
    name: str


@dataclass(frozen=True)
class Neg:
    sub: "Formula"


@dataclass(frozen=True)
class And:
    left: "Formula"
    right: "Formula"


@dataclass(frozen=True)
class Or:
    left: "Formula"
    right: "Formula"


@dataclass(frozen=True)
class K:
    agent: str
    sub: "Formula"


@dataclass(frozen=True)
class Perf:
    """Simultaneous signed update [pi]phi with static postconditions sigma^+, sigma^- : Phi -> L_0."""
    label: str
    sigma_pos: Tuple[Tuple[str, "Formula"], ...]
    sigma_neg: Tuple[Tuple[str, "Formula"], ...]
    sub: "Formula"


Formula = Union[Atom, Neg, And, Or, K, Perf]


def has_dynamic(phi: Formula) -> bool:
    if isinstance(phi, Atom):
        return False
    if isinstance(phi, (Neg, K)):
        return has_dynamic(phi.sub)
    if isinstance(phi, (And, Or)):
        return has_dynamic(phi.left) or has_dynamic(phi.right)
    if isinstance(phi, Perf):
        return True
    raise TypeError(phi)


def count_boxes(phi: Formula) -> int:
    if isinstance(phi, Atom):
        return 0
    if isinstance(phi, Neg):
        return count_boxes(phi.sub)
    if isinstance(phi, K):
        return 1 + count_boxes(phi.sub)
    if isinstance(phi, (And, Or)):
        return count_boxes(phi.left) + count_boxes(phi.right)
    if isinstance(phi, Perf):
        return count_boxes(phi.sub)
    raise TypeError(phi)


def action_depth(phi: Formula) -> int:
    if isinstance(phi, Atom):
        return 0
    if isinstance(phi, (Neg, K)):
        return action_depth(phi.sub)
    if isinstance(phi, (And, Or)):
        return max(action_depth(phi.left), action_depth(phi.right))
    if isinstance(phi, Perf):
        return 1 + action_depth(phi.sub)
    raise TypeError(phi)


# --- Classical multimodal K syntax (L_K) over doubled signed letters {p^+, p^-} ---

@dataclass(frozen=True)
class CConst:
    val: bool


@dataclass(frozen=True)
class CAtom:
    name: str
    sign: str  # "+" or "-"


@dataclass(frozen=True)
class CNeg:
    sub: "CFormula"


@dataclass(frozen=True)
class CAnd:
    left: "CFormula"
    right: "CFormula"


@dataclass(frozen=True)
class COr:
    left: "CFormula"
    right: "CFormula"


@dataclass(frozen=True)
class CBox:
    agent: str
    sub: "CFormula"


CFormula = Union[CConst, CAtom, CNeg, CAnd, COr, CBox]


def count_cformula_tree_nodes(cphi: CFormula) -> int:
    if isinstance(cphi, (CConst, CAtom)):
        return 1
    if isinstance(cphi, (CNeg, CBox)):
        return 1 + count_cformula_tree_nodes(cphi.sub)
    if isinstance(cphi, (CAnd, COr)):
        return 1 + count_cformula_tree_nodes(cphi.left) + count_cformula_tree_nodes(cphi.right)
    raise TypeError(cphi)


def count_distinct_csubformulas(cphi: CFormula) -> int:
    """Count distinct subformulas structurally (reserved for small independent checks)."""
    seen: Set[CFormula] = set()

    def visit(node: CFormula) -> None:
        if node in seen:
            return
        seen.add(node)
        if isinstance(node, (CNeg, CBox)):
            visit(node.sub)
        elif isinstance(node, (CAnd, COr)):
            visit(node.left)
            visit(node.right)

    visit(cphi)
    return len(seen)


def inspect_dag_object_sharing(root: CFormula) -> Tuple[int, int, int]:
    """
    Verify actual in-memory DAG node sharing by Python object identity `id(node)`.
    Returns (reachable_unique_python_objects, total_conjunctions, conjunctions_with_left_is_right).
    """
    seen_ids: Set[int] = set()
    cand_total = 0
    cand_shared_lr = 0

    def visit(node: CFormula) -> None:
        nonlocal cand_total, cand_shared_lr
        nid = id(node)
        if nid in seen_ids:
            return
        seen_ids.add(nid)
        if isinstance(node, (CNeg, CBox)):
            visit(node.sub)
        elif isinstance(node, CAnd):
            cand_total += 1
            if node.left is node.right:
                cand_shared_lr += 1
            visit(node.left)
            visit(node.right)
        elif isinstance(node, COr):
            visit(node.left)
            visit(node.right)

    visit(root)
    return len(seen_ids), cand_total, cand_shared_lr


# --- Kripke-Belnap model with forall/forall unanimity modality ---

class KripkeBelnapModel:
    def __init__(
        self,
        worlds: Sequence[int],
        relations: Dict[str, Dict[int, Set[int]]],
        v_pos: Dict[str, Set[int]],
        v_neg: Dict[str, Set[int]],
    ):
        self.worlds = list(worlds)
        self.relations = relations
        self.v_pos = {k: set(v) for k, v in v_pos.items()}
        self.v_neg = {k: set(v) for k, v in v_neg.items()}

    def apply_performative(
        self,
        sigma_pos: Dict[str, Formula],
        sigma_neg: Dict[str, Formula],
    ) -> "KripkeBelnapModel":
        """Simultaneous update M^pi evaluating all postconditions in pre-action model M."""
        atoms = set(self.v_pos.keys()) | set(self.v_neg.keys()) | set(sigma_pos.keys()) | set(sigma_neg.keys())
        new_pos: Dict[str, Set[int]] = {}
        new_neg: Dict[str, Set[int]] = {}
        for p in atoms:
            sp = sigma_pos.get(p, Atom(p))
            sn = sigma_neg.get(p, Neg(Atom(p)))
            check(not has_dynamic(sp) and not has_dynamic(sn), "Postconditions must be static in L_0")
            new_pos[p] = {w for w in self.worlds if self.sat_pos(w, sp)}
            new_neg[p] = {w for w in self.worlds if self.sat_pos(w, sn)}
        return KripkeBelnapModel(self.worlds, self.relations, new_pos, new_neg)

    def apply_classical_public_assignment(
        self,
        sigma_pos: Dict[str, Formula],
        sigma_neg: Dict[str, Formula],
    ) -> "KripkeBelnapModel":
        """Independent oracle: classical simultaneous public multiple assignment on doubled letters."""
        atoms = set(self.v_pos.keys()) | set(self.v_neg.keys()) | set(sigma_pos.keys()) | set(sigma_neg.keys())
        new_pos: Dict[str, Set[int]] = {}
        new_neg: Dict[str, Set[int]] = {}
        for p in atoms:
            cp = t_pos(sigma_pos[p]) if p in sigma_pos else CAtom(p, "+")
            cn = t_pos(sigma_neg[p]) if p in sigma_neg else CAtom(p, "-")
            new_pos[p] = {w for w in self.worlds if self.eval_classical_K(w, cp)}
            new_neg[p] = {w for w in self.worlds if self.eval_classical_K(w, cn)}
        return KripkeBelnapModel(self.worlds, self.relations, new_pos, new_neg)

    def sat_pos(self, w: int, phi: Formula) -> bool:
        if isinstance(phi, Atom):
            return w in self.v_pos.get(phi.name, set())
        if isinstance(phi, Neg):
            return self.sat_neg(w, phi.sub)
        if isinstance(phi, And):
            return self.sat_pos(w, phi.left) and self.sat_pos(w, phi.right)
        if isinstance(phi, Or):
            return self.sat_pos(w, phi.left) or self.sat_pos(w, phi.right)
        if isinstance(phi, K):
            return all(self.sat_pos(u, phi.sub) for u in self.relations[phi.agent][w])
        if isinstance(phi, Perf):
            return self.apply_performative(dict(phi.sigma_pos), dict(phi.sigma_neg)).sat_pos(w, phi.sub)
        raise TypeError(phi)

    def sat_neg(self, w: int, phi: Formula) -> bool:
        if isinstance(phi, Atom):
            return w in self.v_neg.get(phi.name, set())
        if isinstance(phi, Neg):
            return self.sat_pos(w, phi.sub)
        if isinstance(phi, And):
            return self.sat_neg(w, phi.left) or self.sat_neg(w, phi.right)
        if isinstance(phi, Or):
            return self.sat_neg(w, phi.left) and self.sat_neg(w, phi.right)
        if isinstance(phi, K):
            return all(self.sat_neg(u, phi.sub) for u in self.relations[phi.agent][w])
        if isinstance(phi, Perf):
            return self.apply_performative(dict(phi.sigma_pos), dict(phi.sigma_neg)).sat_neg(w, phi.sub)
        raise TypeError(phi)

    def val4(self, w: int, phi: Formula) -> Tuple[int, int]:
        return (1 if self.sat_pos(w, phi) else 0, 1 if self.sat_neg(w, phi) else 0)

    def eval_classical_K(self, w: int, cphi: CFormula) -> bool:
        if isinstance(cphi, CConst):
            return cphi.val
        if isinstance(cphi, CAtom):
            if cphi.sign == "+":
                return w in self.v_pos.get(cphi.name, set())
            return w in self.v_neg.get(cphi.name, set())
        if isinstance(cphi, CNeg):
            return not self.eval_classical_K(w, cphi.sub)
        if isinstance(cphi, CAnd):
            return self.eval_classical_K(w, cphi.left) and self.eval_classical_K(w, cphi.right)
        if isinstance(cphi, COr):
            return self.eval_classical_K(w, cphi.left) or self.eval_classical_K(w, cphi.right)
        if isinstance(cphi, CBox):
            return all(self.eval_classical_K(u, cphi.sub) for u in self.relations[cphi.agent][w])
        raise TypeError(cphi)


# --- Theorem 1: Total signed reduction (r_+, r_-) and classical-K translation ---

def reduce_pos(phi: Formula) -> Formula:
    if isinstance(phi, Atom):
        return phi
    if isinstance(phi, Neg):
        return reduce_neg(phi.sub)
    if isinstance(phi, And):
        return And(reduce_pos(phi.left), reduce_pos(phi.right))
    if isinstance(phi, Or):
        return Or(reduce_pos(phi.left), reduce_pos(phi.right))
    if isinstance(phi, K):
        return K(phi.agent, reduce_pos(phi.sub))
    if isinstance(phi, Perf):
        sp = dict(phi.sigma_pos)
        sn = dict(phi.sigma_neg)
        sub = phi.sub
        if isinstance(sub, Atom):
            return sp.get(sub.name, Atom(sub.name))
        if isinstance(sub, Neg):
            return reduce_neg(Perf(phi.label, phi.sigma_pos, phi.sigma_neg, sub.sub))
        if isinstance(sub, And):
            return And(
                reduce_pos(Perf(phi.label, phi.sigma_pos, phi.sigma_neg, sub.left)),
                reduce_pos(Perf(phi.label, phi.sigma_pos, phi.sigma_neg, sub.right)),
            )
        if isinstance(sub, Or):
            return Or(
                reduce_pos(Perf(phi.label, phi.sigma_pos, phi.sigma_neg, sub.left)),
                reduce_pos(Perf(phi.label, phi.sigma_pos, phi.sigma_neg, sub.right)),
            )
        if isinstance(sub, K):
            return K(sub.agent, reduce_pos(Perf(phi.label, phi.sigma_pos, phi.sigma_neg, sub.sub)))
        if isinstance(sub, Perf):
            inner_static = reduce_pos(sub)
            return reduce_pos(Perf(phi.label, phi.sigma_pos, phi.sigma_neg, inner_static))
    raise TypeError(phi)


def reduce_neg(phi: Formula, use_wrong_nested_sign: bool = False) -> Formula:
    if isinstance(phi, Atom):
        return Neg(phi)
    if isinstance(phi, Neg):
        return reduce_pos(phi.sub)
    if isinstance(phi, And):
        return Or(reduce_neg(phi.left, use_wrong_nested_sign), reduce_neg(phi.right, use_wrong_nested_sign))
    if isinstance(phi, Or):
        return And(reduce_neg(phi.left, use_wrong_nested_sign), reduce_neg(phi.right, use_wrong_nested_sign))
    if isinstance(phi, K):
        return K(phi.agent, reduce_neg(phi.sub, use_wrong_nested_sign))
    if isinstance(phi, Perf):
        sn = dict(phi.sigma_neg)
        sub = phi.sub
        if isinstance(sub, Atom):
            return sn.get(sub.name, Neg(Atom(sub.name)))
        if isinstance(sub, Neg):
            return reduce_pos(Perf(phi.label, phi.sigma_pos, phi.sigma_neg, sub.sub))
        if isinstance(sub, And):
            return Or(
                reduce_neg(Perf(phi.label, phi.sigma_pos, phi.sigma_neg, sub.left), use_wrong_nested_sign),
                reduce_neg(Perf(phi.label, phi.sigma_pos, phi.sigma_neg, sub.right), use_wrong_nested_sign),
            )
        if isinstance(sub, Or):
            return And(
                reduce_neg(Perf(phi.label, phi.sigma_pos, phi.sigma_neg, sub.left), use_wrong_nested_sign),
                reduce_neg(Perf(phi.label, phi.sigma_pos, phi.sigma_neg, sub.right), use_wrong_nested_sign),
            )
        if isinstance(sub, K):
            return K(sub.agent, reduce_neg(Perf(phi.label, phi.sigma_pos, phi.sigma_neg, sub.sub), use_wrong_nested_sign))
        if isinstance(sub, Perf):
            inner_static = reduce_neg(sub, use_wrong_nested_sign)
            outer_call = Perf(phi.label, phi.sigma_pos, phi.sigma_neg, inner_static)
            # Outer sign MUST be positive (r_+) because inner_static is already a positive-support formula.
            if use_wrong_nested_sign:
                return reduce_neg(outer_call, use_wrong_nested_sign=True)
            return reduce_pos(outer_call)
    raise TypeError(phi)


def t_pos(phi: Formula) -> CFormula:
    if isinstance(phi, Atom):
        return CAtom(phi.name, "+")
    if isinstance(phi, Neg):
        return t_neg(phi.sub)
    if isinstance(phi, And):
        return CAnd(t_pos(phi.left), t_pos(phi.right))
    if isinstance(phi, Or):
        return COr(t_pos(phi.left), t_pos(phi.right))
    if isinstance(phi, K):
        return CBox(phi.agent, t_pos(phi.sub))
    raise TypeError(f"Expected static formula in t_pos: {phi}")


def t_neg(phi: Formula) -> CFormula:
    if isinstance(phi, Atom):
        return CAtom(phi.name, "-")
    if isinstance(phi, Neg):
        return t_pos(phi.sub)
    if isinstance(phi, And):
        return COr(t_neg(phi.left), t_neg(phi.right))
    if isinstance(phi, Or):
        return CAnd(t_neg(phi.left), t_neg(phi.right))
    if isinstance(phi, K):
        return CBox(phi.agent, t_neg(phi.sub))
    raise TypeError(f"Expected static formula in t_neg: {phi}")


def translate_dag(phi: Formula, sign: str = "+", stats_out: Optional[Dict[str, int]] = None) -> CFormula:
    """
    Environment-passing DAG translator C_s(phi, mu) into classical multimodal K using flat integer-ID hash-consing.

    For a source tree of expanded length L, the translator makes O(L) interning calls using flat keys.
    Each dictionary lookup takes expected constant time under standard hashing assumptions; the two
    environment copies per action have an additional cost proportional to their current sizes.
    """
    key_to_id: Dict[Tuple, int] = {}
    id_to_node: List[CFormula] = []
    lookups = 0
    allocs = 0

    def intern(key: Tuple, build_fn) -> int:
        nonlocal lookups, allocs
        lookups += 1
        nid = key_to_id.get(key)
        if nid is None:
            nid = len(id_to_node)
            key_to_id[key] = nid
            id_to_node.append(build_fn())
            allocs += 1
        return nid

    def rec(f: Formula, s: str, env_p: Dict[str, int], env_n: Dict[str, int]) -> int:
        if isinstance(f, Atom):
            env = env_p if s == "+" else env_n
            nid = env.get(f.name)
            if nid is not None:
                return nid
            return intern(("Atom", f.name, s), lambda: CAtom(f.name, s))
        if isinstance(f, Neg):
            return rec(f.sub, "-" if s == "+" else "+", env_p, env_n)
        if isinstance(f, And):
            lid = rec(f.left, s, env_p, env_n)
            rid = rec(f.right, s, env_p, env_n)
            if s == "+":
                return intern(("And", lid, rid), lambda: CAnd(id_to_node[lid], id_to_node[rid]))
            return intern(("Or", lid, rid), lambda: COr(id_to_node[lid], id_to_node[rid]))
        if isinstance(f, Or):
            lid = rec(f.left, s, env_p, env_n)
            rid = rec(f.right, s, env_p, env_n)
            if s == "+":
                return intern(("Or", lid, rid), lambda: COr(id_to_node[lid], id_to_node[rid]))
            return intern(("And", lid, rid), lambda: CAnd(id_to_node[lid], id_to_node[rid]))
        if isinstance(f, K):
            cid = rec(f.sub, s, env_p, env_n)
            return intern(("Box", f.agent, cid), lambda: CBox(f.agent, id_to_node[cid]))
        if isinstance(f, Perf):
            new_p = dict(env_p)
            new_n = dict(env_n)
            for atom_name, post_f in f.sigma_pos:
                new_p[atom_name] = rec(post_f, "+", env_p, env_n)
            for atom_name, post_f in f.sigma_neg:
                new_n[atom_name] = rec(post_f, "+", env_p, env_n)
            return rec(f.sub, s, new_p, new_n)
        raise TypeError(f)

    root_id = rec(phi, sign, {}, {})
    if stats_out is not None:
        stats_out["intern_lookups"] = lookups
        stats_out["intern_allocations"] = allocs
    return id_to_node[root_id]


# --- Random generators ---

def random_model(rng: random.Random, n_worlds: int = 4, atoms: Sequence[str] = ("p", "q", "r"), agents: Sequence[str] = ("a", "b")) -> KripkeBelnapModel:
    worlds = list(range(n_worlds))
    rels: Dict[str, Dict[int, Set[int]]] = {}
    for ag in agents:
        rels[ag] = {w: {u for u in worlds if rng.random() < 0.45} for w in worlds}
    vp = {a: {w for w in worlds if rng.random() < 0.5} for a in atoms}
    vn = {a: {w for w in worlds if rng.random() < 0.5} for a in atoms}
    return KripkeBelnapModel(worlds, rels, vp, vn)


def random_static_formula(rng: random.Random, depth: int = 3, atoms: Sequence[str] = ("p", "q", "r"), agents: Sequence[str] = ("a", "b")) -> Formula:
    if depth <= 0 or rng.random() < 0.30:
        return Atom(rng.choice(atoms))
    op = rng.choice(("neg", "and", "or", "K"))
    if op == "neg":
        return Neg(random_static_formula(rng, depth - 1, atoms, agents))
    if op == "and":
        return And(random_static_formula(rng, depth - 1, atoms, agents), random_static_formula(rng, depth - 1, atoms, agents))
    if op == "or":
        return Or(random_static_formula(rng, depth - 1, atoms, agents), random_static_formula(rng, depth - 1, atoms, agents))
    return K(rng.choice(agents), random_static_formula(rng, depth - 1, atoms, agents))


def random_dynamic_formula(
    rng: random.Random,
    actions: List[Tuple[str, Tuple[Tuple[str, Formula], ...], Tuple[Tuple[str, Formula], ...]]],
    depth: int = 3,
    dyn_budget: int = 2,
    atoms: Sequence[str] = ("p", "q", "r"),
    agents: Sequence[str] = ("a", "b"),
) -> Formula:
    if depth <= 0:
        return Atom(rng.choice(atoms))
    choices = ["atom", "neg", "and", "or", "K"] + (["perf", "perf"] if dyn_budget > 0 else [])
    op = rng.choice(choices)
    if op == "atom":
        return Atom(rng.choice(atoms))
    if op == "neg":
        return Neg(random_dynamic_formula(rng, actions, depth - 1, dyn_budget, atoms, agents))
    if op == "and":
        return And(
            random_dynamic_formula(rng, actions, depth - 1, dyn_budget, atoms, agents),
            random_dynamic_formula(rng, actions, depth - 1, dyn_budget, atoms, agents),
        )
    if op == "or":
        return Or(
            random_dynamic_formula(rng, actions, depth - 1, dyn_budget, atoms, agents),
            random_dynamic_formula(rng, actions, depth - 1, dyn_budget, atoms, agents),
        )
    if op == "K":
        return K(rng.choice(agents), random_dynamic_formula(rng, actions, depth - 1, dyn_budget, atoms, agents))
    aname, sp, sn = rng.choice(actions)
    return Perf(aname, sp, sn, random_dynamic_formula(rng, actions, depth - 1, dyn_budget - 1, atoms, agents))


# --- Section 3 checks: self-duality, empty validity, epistemic dependence, paraconsistency/paracompleteness ---

def verify_section_3_properties() -> Dict:
    p, q = Atom("p"), Atom("q")

    # 1. Self-duality of K_a: val4(w, ~K_a ~phi) == val4(w, K_a phi) over all 2-world frames & valuations
    sd_formulas = [p, And(p, Neg(q)), K("a", p)]
    sd_checks = 0
    sd_failures = 0
    for rel_m in range(16):
        rel_a = {
            0: ({0} if (rel_m & 1) else set()) | ({1} if (rel_m & 2) else set()),
            1: ({0} if (rel_m & 4) else set()) | ({1} if (rel_m & 8) else set()),
        }
        for val_m in range(16):
            vp_p = {w for w in (0, 1) if (val_m >> w) & 1}
            vn_p = {w for w in (0, 1) if (val_m >> (w + 2)) & 1}
            M = KripkeBelnapModel([0, 1], {"a": rel_a}, {"p": vp_p, "q": vn_p}, {"p": vn_p, "q": vp_p})
            for phi in sd_formulas:
                lhs = Neg(K("a", Neg(phi)))
                rhs = K("a", phi)
                for w in (0, 1):
                    sd_checks += 1
                    if M.val4(w, lhs) != M.val4(w, rhs):
                        sd_failures += 1
    check(sd_checks == 1536 and sd_failures == 0, f"Self-duality check failed: {sd_checks}, {sd_failures}")

    # 2. Empty validity: reflexive singleton all-N stays N across 100 dynamic formulas
    M_allN = KripkeBelnapModel([0], {"a": {0: {0}}, "b": {0: {0}}}, {"p": set(), "q": set(), "r": set()}, {"p": set(), "q": set(), "r": set()})
    rng = random.Random(3001)
    actions_s3 = [
        ("flip", (("p", K("a", Neg(p))),), (("p", K("a", p)),)),
        ("join", (("p", Or(p, q)),), (("p", And(Neg(p), Neg(q))),)),
    ]
    allN_checks = 100
    allN_failures = 0
    for _ in range(allN_checks):
        f = random_dynamic_formula(rng, actions_s3, depth=3, dyn_budget=2)
        if M_allN.val4(0, f) != N:
            allN_failures += 1
    check(allN_failures == 0, f"All-N reflexive singleton failed: {allN_failures}")

    # 3. Dead-end and two-successor T/F witnesses
    M_dead = KripkeBelnapModel([0], {"a": {0: set()}}, {"p": set()}, {"p": set()})
    dead_val = SHORT[M_dead.val4(0, K("a", p))]
    check(dead_val == "B", f"Expected B at dead end, got {dead_val}")

    M_split = KripkeBelnapModel([0, 1, 2], {"a": {0: {1, 2}, 1: set(), 2: set()}}, {"p": {1}}, {"p": {2}})
    split_val = SHORT[M_split.val4(0, K("a", p))]
    check(split_val == "N", f"Expected N on T/F successors, got {split_val}")

    # 4. Semantic epistemic dependence witness
    M_e1 = KripkeBelnapModel([0, 1], {"a": {0: {1}, 1: set()}}, {"p": {1}}, {"p": set()})
    M_e2 = KripkeBelnapModel([0, 1], {"a": {0: {1}, 1: set()}}, {"p": set()}, {"p": {1}})
    flip_ep = Perf("unanimity_flip", (("p", K("a", Neg(p))),), (("p", K("a", p)),), p)
    ep_ok = (M_e1.val4(0, p) == M_e2.val4(0, p) == N) and (M_e1.val4(0, flip_ep) == F) and (M_e2.val4(0, flip_ep) == T)
    check(ep_ok, "Epistemic dependence witness failed")

    # 5. Paraconsistency ({p, ~p} |=/=+ q) and non-trivial paracompleteness ({q} |=/=+ p v ~p)
    M_para = KripkeBelnapModel([0], {"a": {0: {0}}}, {"p": {0}, "q": set()}, {"p": {0}, "q": {0}})
    para_ok = M_para.sat_pos(0, p) and M_para.sat_pos(0, Neg(p)) and not M_para.sat_pos(0, q)
    M_paracomp = KripkeBelnapModel([0], {"a": {0: {0}}}, {"p": set(), "q": {0}}, {"p": set(), "q": set()})
    paracomp_ok = (
        M_paracomp.sat_pos(0, q)
        and not M_paracomp.sat_pos(0, p)
        and not M_paracomp.sat_pos(0, Neg(p))
        and not M_paracomp.sat_pos(0, Or(p, Neg(p)))
    )
    check(para_ok and paracomp_ok, "Paraconsistency/paracompleteness check failed")

    return {
        "self_duality_2world_checks": sd_checks,
        "self_duality_2world_failures": sd_failures,
        "all_N_reflexive_singleton_formulas_checked": allN_checks,
        "all_N_reflexive_singleton_failures": allN_failures,
        "dead_end_Ka_value": dead_val,
        "two_successor_TF_Ka_value": split_val,
        "epistemic_dependence_witness_verified": ep_ok,
        "paraconsistency_verified": para_ok,
        "paracompleteness_with_premise_q_verified": paracomp_ok,
    }


# --- Suites A, B, C (exhaustive 2-world regressions for signed reduction & DAG translation) ---

def run_targeted_suites_AB() -> Dict:
    p, q = Atom("p"), Atom("q")
    I = lambda sub: Perf("I", (), (), sub)
    J = lambda sub: Perf("J", (("p", p),), (("p", p),), sub)
    L = lambda sub: Perf("L", (("p", K("a", q)),), (("p", Neg(p)),), sub)
    formulas_A: List[Formula] = [
        I(I(p)), J(J(p)), J(I(p)), L(L(p)), L(J(p)),
        J(K("a", L(p))), L(K("a", Neg(J(p)))),
        And(L(J(p)), Neg(J(L(q)))), Or(I(L(p)), K("a", J(Neg(p)))),
    ]

    # Suite B: P and D update one sign each; S swaps both signs of p,q; C updates both signs of p
    P_act = lambda sub: Perf("P", (("p", K("a", q)),), (), sub)
    D_act = lambda sub: Perf("D", (), (("p", K("b", Neg(p))),), sub)
    S_act = lambda sub: Perf("S", (("p", q), ("q", p)), (("p", Neg(q)), ("q", Neg(p))), sub)
    C_act = lambda sub: Perf("C", (("p", And(p, K("a", Neg(q)))),), (("p", Or(Neg(p), K("b", q))),), sub)
    formulas_B: List[Formula] = [
        P_act(D_act(S_act(C_act(p)))),
        C_act(S_act(D_act(P_act(K("a", Neg(p)))))),
        And(S_act(p), Neg(S_act(q))),
        D_act(K("b", P_act(Or(p, Neg(q))))),
        S_act(C_act(K("a", And(p, q)))),
        P_act(Neg(S_act(D_act(K("b", p))))),
    ]
    suite_B_depths = [action_depth(f) for f in formulas_B]
    check(suite_B_depths == [4, 4, 1, 2, 2, 3], f"Unexpected Suite B depths: {suite_B_depths}")

    def run_suite(formulas: List[Formula], two_agents: bool) -> Tuple[int, int, int, int]:
        signed_checks = k_checks = signed_fail = k_fail = 0
        translated = [
            (f, reduce_pos(f), reduce_neg(f), t_pos(reduce_pos(f)), t_pos(reduce_neg(f)), translate_dag(f, "+"), translate_dag(f, "-"))
            for f in formulas
        ]
        for _, rp, rn, _, _, _, _ in translated:
            check(not has_dynamic(rp) and not has_dynamic(rn), "Dynamic operator remained after reduction")

        for rel_mask in range(16):
            r_a = {
                0: ({0} if (rel_mask & 1) else set()) | ({1} if (rel_mask & 2) else set()),
                1: ({0} if (rel_mask & 4) else set()) | ({1} if (rel_mask & 8) else set()),
            }
            rels = {"a": r_a}
            if two_agents:
                rels["b"] = {0: {0, 1} - r_a[0], 1: {0, 1} - r_a[1]}
            for val_mask in range(256):
                vp = {"p": {w for w in (0, 1) if (val_mask >> w) & 1}, "q": {w for w in (0, 1) if (val_mask >> (w + 4)) & 1}}
                vn = {"p": {w for w in (0, 1) if (val_mask >> (w + 2)) & 1}, "q": {w for w in (0, 1) if (val_mask >> (w + 6)) & 1}}
                M = KripkeBelnapModel([0, 1], rels, vp, vn)
                for f, rp, rn, kp, kn, dp, dn in translated:
                    for w in (0, 1):
                        sp_sem = M.sat_pos(w, f)
                        sn_sem = M.sat_neg(w, f)
                        signed_checks += 2
                        k_checks += 2
                        if sp_sem != M.sat_pos(w, rp):
                            signed_fail += 1
                        if sn_sem != M.sat_pos(w, rn):
                            signed_fail += 1
                        if sp_sem != M.eval_classical_K(w, kp) or sp_sem != M.eval_classical_K(w, dp):
                            k_fail += 1
                        if sn_sem != M.eval_classical_K(w, kn) or sn_sem != M.eval_classical_K(w, dn):
                            k_fail += 1
        return signed_checks, k_checks, signed_fail, k_fail

    a_sc, a_kc, a_sf, a_kf = run_suite(formulas_A, two_agents=False)
    b_sc, b_kc, b_sf, b_kf = run_suite(formulas_B, two_agents=True)
    check(a_sf == 0 and a_kf == 0 and b_sf == 0 and b_kf == 0, "Targeted Suite A/B failure")
    return {
        "suite_A_1agent": {"formulas": len(formulas_A), "signed_checks": a_sc, "classical_K_checks": a_kc, "signed_failures": a_sf, "classical_K_failures": a_kf},
        "suite_B_2agent_complement": {"formulas": len(formulas_B), "action_depths": suite_B_depths, "signed_checks": b_sc, "classical_K_checks": b_kc, "signed_failures": b_sf, "classical_K_failures": b_kf},
        "combined_targeted_signed_checks": a_sc + b_sc,
        "combined_targeted_failures": a_sf + a_kf + b_sf + b_kf,
    }


def _eval_formula_2w_bitmask(phi: Formula, r_a: int, r_b: int, vp_p: int, vn_p: int, vp_q: int, vn_q: int) -> Tuple[int, int]:
    if isinstance(phi, Atom):
        return (vp_p, vn_p) if phi.name == "p" else (vp_q, vn_q)
    if isinstance(phi, Neg):
        ep, en = _eval_formula_2w_bitmask(phi.sub, r_a, r_b, vp_p, vn_p, vp_q, vn_q)
        return en, ep
    if isinstance(phi, And):
        lp, ln = _eval_formula_2w_bitmask(phi.left, r_a, r_b, vp_p, vn_p, vp_q, vn_q)
        rp, rn = _eval_formula_2w_bitmask(phi.right, r_a, r_b, vp_p, vn_p, vp_q, vn_q)
        return lp & rp, ln | rn
    if isinstance(phi, Or):
        lp, ln = _eval_formula_2w_bitmask(phi.left, r_a, r_b, vp_p, vn_p, vp_q, vn_q)
        rp, rn = _eval_formula_2w_bitmask(phi.right, r_a, r_b, vp_p, vn_p, vp_q, vn_q)
        return lp | rp, ln & rn
    if isinstance(phi, K):
        ep, en = _eval_formula_2w_bitmask(phi.sub, r_a, r_b, vp_p, vn_p, vp_q, vn_q)
        rm = r_a if phi.agent == "a" else r_b
        s0, s1 = rm & 3, (rm >> 2) & 3
        kp = (1 if (s0 & ~ep) == 0 else 0) | (2 if (s1 & ~ep) == 0 else 0)
        kn = (1 if (s0 & ~en) == 0 else 0) | (2 if (s1 & ~en) == 0 else 0)
        return kp, kn
    if isinstance(phi, Perf):
        sp_d, sn_d = dict(phi.sigma_pos), dict(phi.sigma_neg)
        nvp_p = _eval_formula_2w_bitmask(sp_d["p"], r_a, r_b, vp_p, vn_p, vp_q, vn_q)[0] if "p" in sp_d else vp_p
        nvn_p = _eval_formula_2w_bitmask(sn_d["p"], r_a, r_b, vp_p, vn_p, vp_q, vn_q)[0] if "p" in sn_d else vn_p
        nvp_q = _eval_formula_2w_bitmask(sp_d["q"], r_a, r_b, vp_p, vn_p, vp_q, vn_q)[0] if "q" in sp_d else vp_q
        nvn_q = _eval_formula_2w_bitmask(sn_d["q"], r_a, r_b, vp_p, vn_p, vp_q, vn_q)[0] if "q" in sn_d else vn_q
        return _eval_formula_2w_bitmask(phi.sub, r_a, r_b, nvp_p, nvn_p, nvp_q, nvn_q)
    raise TypeError(phi)


def _eval_cformula_2w_bitmask(cphi: CFormula, r_a: int, r_b: int, vp_p: int, vn_p: int, vp_q: int, vn_q: int) -> int:
    if isinstance(cphi, CConst):
        return 3 if cphi.val else 0
    if isinstance(cphi, CAtom):
        if cphi.name == "p":
            return vp_p if cphi.sign == "+" else vn_p
        return vp_q if cphi.sign == "+" else vn_q
    if isinstance(cphi, CNeg):
        return 3 ^ _eval_cformula_2w_bitmask(cphi.sub, r_a, r_b, vp_p, vn_p, vp_q, vn_q)
    if isinstance(cphi, CAnd):
        return _eval_cformula_2w_bitmask(cphi.left, r_a, r_b, vp_p, vn_p, vp_q, vn_q) & _eval_cformula_2w_bitmask(cphi.right, r_a, r_b, vp_p, vn_p, vp_q, vn_q)
    if isinstance(cphi, COr):
        return _eval_cformula_2w_bitmask(cphi.left, r_a, r_b, vp_p, vn_p, vp_q, vn_q) | _eval_cformula_2w_bitmask(cphi.right, r_a, r_b, vp_p, vn_p, vp_q, vn_q)
    if isinstance(cphi, CBox):
        sub_m = _eval_cformula_2w_bitmask(cphi.sub, r_a, r_b, vp_p, vn_p, vp_q, vn_q)
        rm = r_a if cphi.agent == "a" else r_b
        s0, s1 = rm & 3, (rm >> 2) & 3
        return (1 if (s0 & ~sub_m) == 0 else 0) | (2 if (s1 & ~sub_m) == 0 else 0)
    raise TypeError(cphi)


def run_suite_C_independent_2agent() -> Dict:
    p, q = Atom("p"), Atom("q")
    S_act = lambda sub: Perf("S", (("p", q), ("q", p)), (("p", Neg(q)), ("q", Neg(p))), sub)
    Dp_act = lambda sub: Perf("D'", (), (("p", K("a", p)),), sub)
    Cp_act = lambda sub: Perf("C'", (("q", Neg(K("b", q))),), (("p", And(Neg(q), K("a", p))),), sub)

    formulas_C: List[Formula] = [
        S_act(Dp_act(p)),
        Neg(Cp_act(Dp_act(K("b", Neg(p))))),
        Dp_act(Neg(S_act(Cp_act(Or(q, K("a", And(p, Neg(p)))))))),
    ]
    translated_C = [
        (f, reduce_pos(f), reduce_neg(f), t_pos(reduce_pos(f)), t_pos(reduce_neg(f)), translate_dag(f, "+"), translate_dag(f, "-"))
        for f in formulas_C
    ]
    wrong_rneg_0 = reduce_neg(formulas_C[0], use_wrong_nested_sign=True)

    # Spot-check bitmask evaluator against KripkeBelnapModel across 4 models (8 pointed models, 48 signed checks)
    spot_models = spot_signed = spot_failures = 0
    for ra, rb, vm in [(0, 15, 0), (5, 10, 77), (13, 6, 211), (3, 12, 185)]:
        spot_models += 1
        rel_a = {0: ({0} if ra & 1 else set()) | ({1} if ra & 2 else set()), 1: ({0} if ra & 4 else set()) | ({1} if ra & 8 else set())}
        rel_b = {0: ({0} if rb & 1 else set()) | ({1} if rb & 2 else set()), 1: ({0} if rb & 4 else set()) | ({1} if rb & 8 else set())}
        vpp, vnp, vpq, vnq = vm & 3, (vm >> 2) & 3, (vm >> 4) & 3, (vm >> 6) & 3
        M_obj = KripkeBelnapModel(
            [0, 1], {"a": rel_a, "b": rel_b},
            {"p": {w for w in (0, 1) if (vpp >> w) & 1}, "q": {w for w in (0, 1) if (vpq >> w) & 1}},
            {"p": {w for w in (0, 1) if (vnp >> w) & 1}, "q": {w for w in (0, 1) if (vnq >> w) & 1}},
        )
        for f in formulas_C:
            bp, bn = _eval_formula_2w_bitmask(f, ra, rb, vpp, vnp, vpq, vnq)
            for w in (0, 1):
                spot_signed += 2
                if bool((bp >> w) & 1) != M_obj.sat_pos(w, f):
                    spot_failures += 1
                if bool((bn >> w) & 1) != M_obj.sat_neg(w, f):
                    spot_failures += 1
    check(spot_failures == 0 and spot_signed == 48, f"Suite C bitmask spot-check failed: {spot_failures}")

    signed_checks = signed_fail = mut_rneg_fail = 0
    for r_a in range(16):
        for r_b in range(16):
            for vm in range(256):
                vpp, vnp, vpq, vnq = vm & 3, (vm >> 2) & 3, (vm >> 4) & 3, (vm >> 6) & 3
                for idx, (f, rp, rn, kp, kn, dp, dn) in enumerate(translated_C):
                    sp_m, sn_m = _eval_formula_2w_bitmask(f, r_a, r_b, vpp, vnp, vpq, vnq)
                    rp_m = _eval_formula_2w_bitmask(rp, r_a, r_b, vpp, vnp, vpq, vnq)[0]
                    rn_m = _eval_formula_2w_bitmask(rn, r_a, r_b, vpp, vnp, vpq, vnq)[0]
                    kp_m = _eval_cformula_2w_bitmask(kp, r_a, r_b, vpp, vnp, vpq, vnq)
                    kn_m = _eval_cformula_2w_bitmask(kn, r_a, r_b, vpp, vnp, vpq, vnq)
                    dp_m = _eval_cformula_2w_bitmask(dp, r_a, r_b, vpp, vnp, vpq, vnq)
                    dn_m = _eval_cformula_2w_bitmask(dn, r_a, r_b, vpp, vnp, vpq, vnq)
                    signed_checks += 4
                    if not (sp_m == rp_m == kp_m == dp_m):
                        signed_fail += bin(sp_m ^ rp_m).count("1") + bin(sp_m ^ kp_m).count("1") + bin(sp_m ^ dp_m).count("1")
                    if not (sn_m == rn_m == kn_m == dn_m):
                        signed_fail += bin(sn_m ^ rn_m).count("1") + bin(sn_m ^ kn_m).count("1") + bin(sn_m ^ dn_m).count("1")
                    if idx == 0:
                        wm = _eval_formula_2w_bitmask(wrong_rneg_0, r_a, r_b, vpp, vnp, vpq, vnq)[0]
                        mut_rneg_fail += bin(sn_m ^ wm).count("1")

    check(signed_checks == 786432 and signed_fail == 0, f"Suite C signed checks failed: {signed_checks}, {signed_fail}")
    check(mut_rneg_fail == 45056, f"Expected 45056 wrong-outer-r_- failures, got {mut_rneg_fail}")
    return {
        "independent_2agent_pointed_models": 16 * 16 * 256 * 2,
        "formulas": len(formulas_C),
        "bitmask_vs_object_spot_check": {"models": spot_models, "pointed_models": spot_models * 2, "signed_comparisons": spot_signed, "failures": spot_failures},
        "signed_checks": signed_checks,
        "signed_failures": signed_fail,
        "mutation_wrong_outer_rneg_failures_on_SDp": mut_rneg_fail,
    }


# --- Proposition 1: Effective linear tree countermodel extractor for static fragment L_0 ---

def extract_static_linear_countermodel(
    M: KripkeBelnapModel,
    w0: int,
    conclusion: Formula,
    agents: Sequence[str],
) -> KripkeBelnapModel:
    """
    Constructive proof of Proposition 1: given a countermodel (M, w0) where M, w0 |=+ Gamma
    and M, w0 |=/=+ phi (with Gamma, phi in L_0), extract a finite tree countermodel T with
    root 0 and at most 1 + #_box(phi) worlds preserving positive support of all premises and
    failing phi at the root.
    """
    c_concl = t_pos(conclusion)
    check(not M.eval_classical_K(w0, c_concl), "Input model must fail the static conclusion at w0")

    node_to_orig: List[int] = [w0]
    rels: Dict[str, Dict[int, Set[int]]] = {ag: {0: set()} for ag in agents}

    def add_node(orig_w: int) -> int:
        nid = len(node_to_orig)
        node_to_orig.append(orig_w)
        for ag in agents:
            rels[ag][nid] = set()
        return nid

    def build(vid: int, cpsi: CFormula) -> None:
        orig_w = node_to_orig[vid]
        if isinstance(cpsi, CAtom):
            return
        if isinstance(cpsi, CAnd):
            if not M.eval_classical_K(orig_w, cpsi.left):
                build(vid, cpsi.left)
            else:
                build(vid, cpsi.right)
            return
        if isinstance(cpsi, COr):
            build(vid, cpsi.left)
            build(vid, cpsi.right)
            return
        if isinstance(cpsi, CBox):
            for u in sorted(M.relations[cpsi.agent][orig_w]):
                if not M.eval_classical_K(u, cpsi.sub):
                    child = add_node(u)
                    rels[cpsi.agent][vid].add(child)
                    build(child, cpsi.sub)
                    return
            raise RuntimeError("No falsifying successor found for failing box")
        raise TypeError(f"Unexpected classical operator in static positive translation: {cpsi}")

    build(0, c_concl)
    atoms = sorted(set(M.v_pos.keys()) | set(M.v_neg.keys()))
    vp = {a: {vid for vid, ow in enumerate(node_to_orig) if ow in M.v_pos.get(a, set())} for a in atoms}
    vn = {a: {vid for vid, ow in enumerate(node_to_orig) if ow in M.v_neg.get(a, set())} for a in atoms}
    return KripkeBelnapModel(list(range(len(node_to_orig))), rels, vp, vn)


def verify_proposition_1_static_linear_models(n_cases: int = 500) -> Dict:
    rng = random.Random(20261224)
    atoms = ("p", "q", "r")
    agents = ("a", "b")
    checked = failures = 0
    max_extracted = 0
    max_boxes = 0
    attempts = 0
    while checked < n_cases:
        attempts += 1
        M = random_model(rng, n_worlds=6, atoms=atoms, agents=agents)
        w0 = rng.randrange(6)
        # Collect 1..3 premises satisfied at w0 and 1 conclusion failing at w0 with at least 1 box
        premises = [random_static_formula(rng, depth=3, atoms=atoms, agents=agents) for _ in range(3)]
        premises = [g for g in premises if M.sat_pos(w0, g)]
        concl = random_static_formula(rng, depth=3, atoms=atoms, agents=agents)
        if not premises or M.sat_pos(w0, concl) or count_boxes(concl) == 0:
            continue
        T_mod = extract_static_linear_countermodel(M, w0, concl, agents)
        n_boxes = count_boxes(concl)
        ok_size = len(T_mod.worlds) <= 1 + n_boxes
        ok_prem = all(T_mod.sat_pos(0, g) for g in premises)
        ok_concl = not T_mod.sat_pos(0, concl)
        checked += 1
        max_extracted = max(max_extracted, len(T_mod.worlds))
        max_boxes = max(max_boxes, n_boxes)
        if not (ok_size and ok_prem and ok_concl):
            failures += 1
    check(checked == n_cases and failures == 0, f"Proposition 1 linear extraction failed: {checked}, {failures}")
    return {
        "invalid_static_consequences_tested": checked,
        "source_model_worlds": 6,
        "max_boxes_in_conclusion": max_boxes,
        "max_extracted_tree_worlds": max_extracted,
        "all_within_1_plus_boxes_bound": failures == 0,
        "failures": failures,
    }


# --- Theorem 2: Single-agent 2^{Theta(L)} lower bound (2 atoms, 1 agent, 2 fixed actions, serial) ---

def _build_serial_tree_model(n: int) -> KripkeBelnapModel:
    width = 2 ** n
    nodes = list(range(1, 2 * width))
    rel: Dict[int, Set[int]] = {w: {2 * w, 2 * w + 1} for w in range(1, width)}
    pos: Dict[str, Set[int]] = {"x": set(range(width, 2 * width)), "p": set()}
    neg: Dict[str, Set[int]] = {"x": set(), "p": set()}
    for leaf in range(width, 2 * width):
        (neg if (leaf & 1) else pos)["p"].add(leaf)
        rel[leaf] = {width + ((leaf - width) >> 1)}
    return KripkeBelnapModel(nodes, {"a": rel}, pos, neg)


def verify_theorem_2_single_agent_lower_bound() -> Dict:
    p, x = Atom("p"), Atom("x")
    q, y = Neg(p), Neg(x)
    Ka = lambda f: K("a", f)
    prep = ({}, {"x": Or(And(p, q), Ka(y))})
    step = (
        {"p": Ka(Ka(p)), "x": Ka(And(x, Or(p, q)))},
        {"p": Ka(Ka(q)), "x": Or(Ka(Or(p, y)), Ka(Or(q, y)))},
    )

    serial_witnesses: Dict[str, Dict[str, object]] = {}
    for n in range(1, 11):
        orig = cur = _build_serial_tree_model(n)
        check(all(bool(orig.relations["a"][w]) for w in orig.worlds), f"Witness non-serial at n={n}")
        seq = [prep] * n + [step] * n
        for step_idx, (sp, sn) in enumerate(seq, 1):
            cur = cur.apply_performative(sp, sn)
            if step_idx >= n:
                first = 2 ** (2 * n - step_idx)
                check(
                    all(cur.val4(w, x) == (1, 0) for w in range(first, 2 * first)),
                    f"Theorem 2 upward induction failed at n={n}, step={step_idx}",
                )
        check(cur.sat_pos(1, x) and not cur.sat_pos(1, y), f"Theorem 2 root check failed at n={n}")
        dag_ok = False
        if n <= 5:
            form: Formula = x
            for idx_rev, (sp, sn) in reversed(list(enumerate(seq))):
                form = Perf("A" if idx_rev < n else "delta", tuple(sp.items()), tuple(sn.items()), form)
            for sgn in ("+", "-"):
                check(
                    orig.eval_classical_K(1, translate_dag(form, sgn)) == (sgn == "+"),
                    f"Theorem 2 DAG mismatch at n={n}, sign={sgn}",
                )
            dag_ok = True
        serial_witnesses[f"n={n}"] = {
            "worlds": len(orig.worlds),
            "min_worlds_lower_bound": 2 ** n,
            "serial": True,
            "root_final_val4_x": SHORT[cur.val4(1, x)],
            "dag_cross_checked": dag_ok,
        }

    # Exhaustive search over BOTH:
    # (a) Full unreduced state space (all frames x all valuations of p+, p-, x+, x-): 2,101,312 cases for size < 2^n
    # (b) Monotone-reduced state space (x_0 = W, y_0 = empty): 33,040 cases for size < 2^n
    full_breakdown: Dict[str, Dict[str, int]] = {}
    mono_breakdown: Dict[str, Dict[str, int]] = {}
    full_below_total = full_below_witnesses = 0
    mono_below_total = mono_below_witnesses = 0

    for n_val, max_sz in ((1, 2), (2, 3)):
        for sz in range(1, max_sz + 1):
            full_mask = (1 << sz) - 1
            univ = range(1 << sz)
            n_states = 1 << sz
            m_configs = m_wits = 0
            f_configs = f_wits = 0
            for row in product(univ, repeat=sz):
                K_map = [sum(1 << i for i, succ in enumerate(row) if (succ & ~u) == 0) for u in univ]
                for pm in univ:
                    for qm in univ:
                        pq = pm & qm
                        # Precompute p_i, q_i for i = 0..n_val-1
                        p_seq = [pm]
                        q_seq = [qm]
                        for _ in range(n_val - 1):
                            p_seq.append(K_map[K_map[p_seq[-1]]])
                            q_seq.append(K_map[K_map[q_seq[-1]]])

                        # Compute final x_n(x0) for all x0 in univ, and final y_n(y0) for all y0 in univ independently!
                        # (x_i evolves strictly from x0 and p_seq, q_seq; y_i evolves strictly from y0 and pq, p_seq, q_seq.)
                        x_final = [0] * n_states
                        y_final = [0] * n_states
                        for x0 in univ:
                            xm = x0
                            for idx_s in range(n_val):
                                xm = K_map[xm & (p_seq[idx_s] | q_seq[idx_s])]
                            x_final[x0] = xm
                        for y0 in univ:
                            ym = y0
                            for _ in range(n_val):
                                ym = pq | K_map[ym]
                            for idx_s in range(n_val):
                                ym = K_map[p_seq[idx_s] | ym] | K_map[q_seq[idx_s] | ym]
                            y_final[y0] = ym

                        # Monotone-reduced case: x0 = full_mask, y0 = 0
                        m_configs += 1
                        if x_final[full_mask] & ~y_final[0]:
                            m_wits += 1

                        # Full unreduced space: every (x0, y0) in univ x univ
                        f_configs += n_states * n_states
                        if x_final[full_mask] & ~y_final[0]:
                            for x0 in univ:
                                xf = x_final[x0]
                                if not xf:
                                    continue
                                for y0 in univ:
                                    if xf & ~y_final[y0]:
                                        f_wits += 1
                        else:
                            # Directly verify monotonicity invariant holds on every (x0, y0) too!
                            for x0 in univ:
                                xf = x_final[x0]
                                if not xf:
                                    continue
                                for y0 in univ:
                                    if xf & ~y_final[y0]:
                                        f_wits += 1

            key = f"n={n_val}_size={sz}"
            mono_breakdown[key] = {"configurations_checked": m_configs, "countermodels_found": m_wits}
            full_breakdown[key] = {"configurations_checked": f_configs, "countermodels_found": f_wits}
            if sz < (2 ** n_val):
                check(m_wits == 0 and f_wits == 0, f"Unexpected countermodel below 2^n at {key}: mono={m_wits}, full={f_wits}")
                mono_below_total += m_configs
                mono_below_witnesses += m_wits
                full_below_total += f_configs
                full_below_witnesses += f_wits
            else:
                check(m_wits > 0 and f_wits > 0, f"Expected countermodel at threshold {key}")

    check(mono_below_total == 33040 and mono_below_witnesses == 0, f"Monotone small-frame count mismatch: {mono_below_total}")
    check(full_below_total == 2101312 and full_below_witnesses == 0, f"Full small-frame count mismatch: {full_below_total}")

    return {
        "atoms": 2,
        "agents": 1,
        "fixed_actions": 2,
        "serial_witnesses": True,
        "max_n_verified": 10,
        "max_worlds_verified": serial_witnesses["n=10"]["worlds"],
        "dag_cross_checked_up_to_n": 5,
        "witnesses": serial_witnesses,
        "exhaustive_small_frame_search_full_space": {
            "total_below_bound_configurations_checked": full_below_total,
            "below_bound_countermodels_found": full_below_witnesses,
            "breakdown": full_breakdown,
        },
        "exhaustive_small_frame_search_monotone_reduced": {
            "total_below_bound_configurations_checked": mono_below_total,
            "below_bound_countermodels_found": mono_below_witnesses,
            "breakdown": mono_breakdown,
        },
    }


# --- Proposition 2: Positive-only multi-agent 2^{Theta(L)} lower bound (4 atoms, 2 agents, 3 actions) ---

def verify_proposition_2_positive_only_lower_bound() -> Dict:
    p, q, x, y = Atom("p"), Atom("q"), Atom("x"), Atom("y")
    D = lambda chi: And(K("a", chi), K("b", chi))
    D2 = lambda chi: D(D(chi))

    iota_sp: Tuple[Tuple[str, Formula], ...] = (("y", And(p, q)),)
    lam_sp: Tuple[Tuple[str, Formula], ...] = (("y", Or(And(p, q), K("a", y))),)
    pi_sp: Tuple[Tuple[str, Formula], ...] = (
        ("p", D2(p)),
        ("q", D2(q)),
        ("x", And(K("a", And(x, p)), K("b", And(x, q)))),
        ("y", Or(K("a", y), K("b", y))),
    )

    witness_table: Dict[str, Dict[str, object]] = {}
    for n in range(1, 9):
        n_tree = (1 << (n + 1)) - 1
        n_leaves = 1 << n
        size = n_tree + (n - 1) * n_leaves
        check(size == (n + 1) * (1 << n) - 1, f"Unexpected world count for n={n}")

        rel_a: Dict[int, Set[int]] = {w: set() for w in range(size)}
        rel_b: Dict[int, Set[int]] = {w: set() for w in range(size)}
        for u in range((1 << n) - 1):
            rel_a[u].add(2 * u + 1)
            rel_b[u].add(2 * u + 2)

        leaf_start = (1 << n) - 1
        vp_x = set(range(leaf_start, n_tree))
        vp_p: Set[int] = set()
        vp_q: Set[int] = set()
        next_id = n_tree
        for leaf_idx in range(n_leaves):
            leaf_world = leaf_start + leaf_idx
            chain = [leaf_world]
            for _ in range(n - 1):
                rel_a[chain[-1]].add(next_id)
                chain.append(next_id)
                next_id += 1
            for j in range(n):
                bit_pos = n - 1 - j
                is_b = (leaf_idx >> (n - 1 - bit_pos)) & 1
                if is_b == 0:
                    vp_p.add(chain[j])
                else:
                    vp_q.add(chain[j])
        check(next_id == size, f"Chain allocation mismatch for n={n}")

        M_init = KripkeBelnapModel(
            list(range(size)),
            {"a": rel_a, "b": rel_b},
            {"p": vp_p, "q": vp_q, "x": vp_x, "y": set()},
            {"p": set(), "q": set(), "x": set(), "y": set()},
        )
        cur = M_init.apply_performative(dict(iota_sp), {})
        for _ in range(n - 1):
            cur = cur.apply_performative(dict(lam_sp), {})
        for _ in range(n):
            cur = cur.apply_performative(dict(pi_sp), {})
        x_ok = cur.sat_pos(0, x)
        y_not_ok = not cur.sat_pos(0, y)
        check(x_ok and y_not_ok, f"Proposition 2 witness failed at n={n}")

        dag_ok = False
        if n <= 4:
            def build_Pn(sub: Formula) -> Formula:
                res = sub
                for _ in range(n):
                    res = Perf("pi", pi_sp, (), res)
                for _ in range(n - 1):
                    res = Perf("lam", lam_sp, (), res)
                return Perf("iota", iota_sp, (), res)

            check(
                M_init.eval_classical_K(0, translate_dag(build_Pn(x), "+")) is True
                and M_init.eval_classical_K(0, translate_dag(build_Pn(y), "+")) is False,
                f"Proposition 2 DAG cross-check failed at n={n}",
            )
            dag_ok = True

        witness_table[f"n={n}"] = {
            "worlds": size,
            "min_worlds_lower_bound": 2 ** n,
            "root_supports_P_n_x": x_ok,
            "root_fails_P_n_y": y_not_ok,
            "dag_cross_checked": dag_ok,
        }

    return {
        "atoms": 4,
        "agents": 2,
        "fixed_actions": 3,
        "modifies_positive_components_only": True,
        "max_n_verified": 8,
        "max_worlds_verified": witness_table["n=8"]["worlds"],
        "dag_cross_checked_up_to_n": 4,
        "witnesses": witness_table,
    }


# --- Theorem 3: Executable verification of the TQBF -> P-FVEL PSPACE-hardness reduction ---

def _eval_qbf_exact(quantifiers: Sequence[str], clauses: Sequence[Tuple[Tuple[int, bool], ...]]) -> bool:
    """Exact truth value of Q_1 z_1 ... Q_n z_n M, where M is a conjunction of disjunctions of (var_idx_0based, is_pos)."""
    n = len(quantifiers)

    def eval_matrix(assign_mask: int) -> bool:
        for cl in clauses:
            if not any((((assign_mask >> v) & 1) == 1) == is_pos for v, is_pos in cl):
                return False
        return True

    def rec(d: int, mask: int) -> bool:
        if d == n:
            return eval_matrix(mask)
        # Bit d = 1 means z_{d+1} = True (encoded as w_{d+1} = 0 in the serial model)
        t_val = rec(d + 1, mask | (1 << d))
        f_val = rec(d + 1, mask)
        return (t_val and f_val) if quantifiers[d] == "A" else (t_val or f_val)

    return rec(0, 0)


def _eval_pspace_reduction_serial_bitmask(quantifiers: Sequence[str], clauses: Sequence[Tuple[Tuple[int, bool], ...]]) -> bool:
    """
    Directly evaluate whether the root of the serial (2^{n+1}-1)-world model supports W(x)
    and fails to support W(y), where W = [A]^n [mu] [delta_{Q_n}] ... [delta_{Q_1}].
    """
    n = len(quantifiers)
    width = 1 << n
    total = 2 * width - 1  # worlds 1..total mapped to bit indices 0..total-1
    full_mask = (1 << total) - 1

    succs: List[Tuple[int, ...]] = []
    for w in range(1, total + 1):
        if w < width:
            succs.append((2 * w - 1, 2 * w))
        else:
            succs.append((width + ((w - width) >> 1) - 1,))

    def box_mask(u_mask: int) -> int:
        res = 0
        for idx, s_tuple in enumerate(succs):
            if all((u_mask >> s) & 1 for s in s_tuple):
                res |= 1 << idx
        return res

    # Initial valuations on worlds 1..total (0-indexed bits 0..total-1)
    p_m = q_m = x_m = y_m = 0
    for leaf in range(width, 2 * width):
        bit = 1 << (leaf - 1)
        x_m |= bit
        if (leaf & 1) == 0:
            p_m |= bit
        else:
            q_m |= bit

    # Precompute K^{k} p and K^{k} q for k = 0..n-1
    Kp_pow = [p_m]
    Kq_pow = [q_m]
    for _ in range(n - 1):
        Kp_pow.append(box_mask(Kp_pow[-1]))
        Kq_pow.append(box_mask(Kq_pow[-1]))

    # Step 1: [A]^n updating y <- (p & q) | K(y)
    pq_init = p_m & q_m
    for _ in range(n):
        y_m = pq_init | box_mask(y_m)

    # Step 2: [mu] updating y <- y | nu, where nu is NNF(~M) = OR over clauses of (AND over negated literals)
    # In ~M, literal (z_d, is_pos=True) becomes ~z_d -> K^{n-d} q, and (z_d, is_pos=False) becomes z_d -> K^{n-d} p.
    nu_m = 0
    for cl in clauses:
        cl_neg_m = full_mask
        for v_idx, is_pos in cl:
            # v_idx is 0-based (d = v_idx + 1), so n - d = n - 1 - v_idx
            shift = n - 1 - v_idx
            lit_m = Kq_pow[shift] if is_pos else Kp_pow[shift]
            cl_neg_m &= lit_m
        nu_m |= cl_neg_m
    y_m |= nu_m

    # Step 3: [delta_{Q_n}] ... [delta_{Q_1}]
    for q_sym in reversed(quantifiers):
        new_p = box_mask(box_mask(p_m))
        new_q = box_mask(box_mask(q_m))
        new_x = box_mask(x_m & (p_m | q_m))
        kp_y = box_mask(p_m | y_m)
        kq_y = box_mask(q_m | y_m)
        new_y = (kp_y | kq_y) if q_sym == "A" else (kp_y & kq_y)
        p_m, q_m, x_m, y_m = new_p, new_q, new_x, new_y

    # Root is world 1 (bit 0)
    return bool(x_m & 1) and not bool(y_m & 1)


def _build_pspace_W_formula(
    quantifiers: Sequence[str],
    clauses: Sequence[Tuple[Tuple[int, bool], ...]],
    target: Formula,
) -> Formula:
    n = len(quantifiers)
    p, x = Atom("p"), Atom("x")
    q, y = Neg(p), Neg(x)
    Ka = lambda f: K("a", f)

    def K_pow(k: int, base: Formula) -> Formula:
        res = base
        for _ in range(k):
            res = Ka(res)
        return res

    # Build nu = NNF(~M) = OR_{clause} (AND_{lit in clause} negated_lit)
    disj_terms: List[Formula] = []
    for cl in clauses:
        conj_lits: List[Formula] = []
        for v_idx, is_pos in cl:
            shift = n - 1 - v_idx
            conj_lits.append(K_pow(shift, q if is_pos else p))
        term = conj_lits[0]
        for lit in conj_lits[1:]:
            term = And(term, lit)
        disj_terms.append(term)
    nu = disj_terms[0]
    for dt in disj_terms[1:]:
        nu = Or(nu, dt)

    prep_sn = (("x", Or(And(p, q), Ka(y))),)
    mu_sn = (("x", Or(y, nu)),)
    delta_sp = (("p", Ka(Ka(p))), ("x", Ka(And(x, Or(p, q)))))
    delta_forall_sn = (("p", Ka(Ka(q))), ("x", Or(Ka(Or(p, y)), Ka(Or(q, y)))))
    delta_exists_sn = (("p", Ka(Ka(q))), ("x", And(Ka(Or(p, y)), Ka(Or(q, y)))))

    res = target
    for q_sym in quantifiers:
        res = Perf(f"delta_{q_sym}", delta_sp, delta_forall_sn if q_sym == "A" else delta_exists_sn, res)
    res = Perf("mu", (), mu_sn, res)
    for _ in range(n):
        res = Perf("A", (), prep_sn, res)
    return res


def verify_theorem_3_pspace_qbf_reduction() -> Dict:
    rng = random.Random(20261224)
    total_qbfs = 0
    true_qbfs = 0
    false_qbfs = 0
    disagreements = 0
    dag_and_object_cross_checks = 0
    dag_and_object_failures = 0
    x = Atom("x")

    for n in range(1, 6):
        per_n = 240
        for idx in range(per_n):
            quants = [rng.choice(("A", "E")) for _ in range(n)]
            n_clauses = rng.randint(max(1, n), max(2, 2 * n + 1))
            clauses: List[Tuple[Tuple[int, bool], ...]] = []
            for _ in range(n_clauses):
                width_c = rng.randint(1, min(3, n))
                chosen_vars = rng.sample(range(n), width_c)
                clauses.append(tuple((v, rng.choice((True, False))) for v in chosen_vars))

            qbf_val = _eval_qbf_exact(quants, clauses)
            red_val = _eval_pspace_reduction_serial_bitmask(quants, clauses)
            total_qbfs += 1
            if qbf_val:
                true_qbfs += 1
            else:
                false_qbfs += 1
            if qbf_val != red_val:
                disagreements += 1

            # Cross-check 20 QBFs per n for n in {1, 2, 3} against KripkeBelnapModel and translate_dag
            if n <= 3 and idx < 20:
                M_ser = _build_serial_tree_model(n)
                Wx = _build_pspace_W_formula(quants, clauses, x)
                Wy = _build_pspace_W_formula(quants, clauses, Neg(x))
                obj_val = M_ser.sat_pos(1, Wx) and not M_ser.sat_pos(1, Wy)
                dag_val = M_ser.eval_classical_K(1, translate_dag(Wx, "+")) and not M_ser.eval_classical_K(1, translate_dag(Wy, "+"))
                dag_and_object_cross_checks += 1
                if not (obj_val == dag_val == qbf_val):
                    dag_and_object_failures += 1

    check(total_qbfs == 1200 and disagreements == 0, f"PSPACE QBF check failed: {disagreements}/{total_qbfs}")
    check(dag_and_object_cross_checks == 60 and dag_and_object_failures == 0, f"PSPACE DAG/object check failed: {dag_and_object_failures}")
    return {
        "qbfs_tested": total_qbfs,
        "variables_range": "n=1..5 (240 random QBFs per n)",
        "true_qbfs": true_qbfs,
        "false_qbfs": false_qbfs,
        "disagreements": disagreements,
        "object_and_dag_cross_checks_n1_to_3": dag_and_object_cross_checks,
        "object_and_dag_cross_check_failures": dag_and_object_failures,
    }


# --- One-action normal form, DAG scaling, and edge witnesses (Section 4) ---

def verify_normal_form_and_dag() -> Dict:
    p, q = Atom("p"), Atom("q")

    # 1. Two one-action normal-form instances (J and swap_signs) over all 512 2-world pointed models
    nf_body = Or(p, K("a", Neg(p)))
    nf_details: Dict[str, Dict[str, int]] = {}
    for label, rhs_pos in (("J", p), ("swap_signs", Neg(p))):
        phi_nf = Perf(label, (("p", rhs_pos),), (("p", p),), nf_body)
        rp_nf, rn_nf = reduce_pos(phi_nf), reduce_neg(phi_nf)
        nf_formula = Perf(f"pi_{label}", (("p", rp_nf),), (("p", rn_nf),), p)
        checks_i = seq_mut_divs = nf_failures = 0
        for rel_m in range(16):
            rel_a = {
                0: ({0} if (rel_m & 1) else set()) | ({1} if (rel_m & 2) else set()),
                1: ({0} if (rel_m & 4) else set()) | ({1} if (rel_m & 8) else set()),
            }
            for val_m in range(16):
                vp = {w for w in (0, 1) if (val_m >> w) & 1}
                vn = {w for w in (0, 1) if (val_m >> (w + 2)) & 1}
                M_nf = KripkeBelnapModel([0, 1], {"a": rel_a}, {"p": vp}, {"p": vn})
                new_p = vp if label == "J" else vn
                for w in (0, 1):
                    exp_pos = (w in new_p) or rel_a[w].issubset(vp)
                    exp_neg = (w in vp) and rel_a[w].issubset(new_p)
                    nf_failures += int(not (M_nf.sat_pos(w, phi_nf) == M_nf.sat_pos(w, nf_formula) == exp_pos))
                    nf_failures += int(not (M_nf.sat_neg(w, phi_nf) == M_nf.sat_neg(w, nf_formula) == exp_neg))
                    wrong_pos = (w in new_p) or rel_a[w].issubset(new_p)
                    wrong_neg = (w in new_p) and rel_a[w].issubset(new_p)
                    seq_mut_divs += int(wrong_pos != exp_pos) + int(wrong_neg != exp_neg)
                    checks_i += 2
        check(checks_i == 1024 and nf_failures == 0, f"One-action normal form failed ({label}): {nf_failures}")
        nf_details[label] = {
            "pointed_models": 512,
            "signed_checks": checks_i,
            "failures": nf_failures,
            "sequential_mutation_divergences": seq_mut_divs,
        }
    check(nf_details["J"]["sequential_mutation_divergences"] == 0 and nf_details["swap_signs"]["sequential_mutation_divergences"] == 224, "Unexpected sequential-mutation sensitivity")

    # 2. DAG object sharing on [pi]^k p vs unfolded occurrences of shared static input
    dup_sp, dup_sn = (("p", And(p, p)),), ()
    dag_scaling: Dict[str, Dict[str, int]] = {}
    static_scaling: Dict[str, Dict[str, int]] = {}
    dup_tree_nodes = dup_distinct = dup_reach = dup_shared = 0
    for k_dup in (8, 12, 16, 18):
        f_k: Formula = p
        for _ in range(k_dup):
            f_k = Perf("dup", dup_sp, dup_sn, f_k)
        st_k: Dict[str, int] = {}
        dag_k = translate_dag(f_k, "+", stats_out=st_k)
        robj, ctot, csh = inspect_dag_object_sharing(dag_k)
        check(robj == k_dup + 1 and ctot == k_dup and csh == k_dup and st_k["intern_lookups"] == k_dup + 2 and st_k["intern_allocations"] == k_dup + 1, f"DAG check failed at k={k_dup}")
        dag_scaling[f"k={k_dup}"] = {
            "reachable_python_objects": robj,
            "conjunctions_left_is_right": csh,
            "intern_lookups": st_k["intern_lookups"],
            "intern_allocations": st_k["intern_allocations"],
        }
        if k_dup in (8, 12):
            f_stat: Formula = p
            for _ in range(k_dup):
                f_stat = And(f_stat, f_stat)
            st_s: Dict[str, int] = {}
            dag_s = translate_dag(f_stat, "+", stats_out=st_s)
            robj_s, ctot_s, csh_s = inspect_dag_object_sharing(dag_s)
            unfolded_occ = (1 << (k_dup + 1)) - 1
            check(robj_s == k_dup + 1 and ctot_s == k_dup and csh_s == k_dup and st_s["intern_lookups"] == unfolded_occ and st_s["intern_allocations"] == k_dup + 1, f"Static DAG check failed at k={k_dup}")
            static_scaling[f"k={k_dup}"] = {
                "shared_input_distinct_objects": k_dup + 1,
                "unfolded_input_occurrences": unfolded_occ,
                "reachable_output_python_objects": robj_s,
                "intern_lookups": st_s["intern_lookups"],
                "intern_allocations": st_s["intern_allocations"],
            }
        if k_dup == 12:
            dup_distinct = count_distinct_csubformulas(dag_k)
            dup_tree = t_pos(reduce_pos(f_k))
            dup_tree_nodes = count_cformula_tree_nodes(dup_tree)
            tree_objs, _, _ = inspect_dag_object_sharing(dup_tree)
            dup_reach, dup_shared = robj, csh
            check(dup_distinct == 13 and dup_tree_nodes == 8191 and tree_objs == 8191, "Unshared AST k=12 mismatch")

    # 3. Edge witnesses: r_-([I][I]p), positive-support non-congruence under negation, and [J]p static separation
    M_pT = KripkeBelnapModel([0], {"a": {0: {0}}}, {"p": {0}}, {"p": set()})
    f_IIp = Perf("I", (), (), Perf("I", (), (), p))
    w_IIp = (
        not M_pT.sat_neg(0, f_IIp)
        and not M_pT.sat_pos(0, reduce_neg(f_IIp, use_wrong_nested_sign=False))
        and M_pT.sat_pos(0, reduce_neg(f_IIp, use_wrong_nested_sign=True))
    )
    f_Jp = Perf("J", (("p", p),), (("p", p),), p)
    w_pos_noncong = M_pT.sat_pos(0, f_Jp) == M_pT.sat_pos(0, p) and M_pT.sat_pos(0, Neg(f_Jp)) != M_pT.sat_pos(0, Neg(p))
    w_static_sep = M_pT.val4(0, f_Jp) == B
    check(w_IIp and w_pos_noncong and w_static_sep, "Theorem 1 edge witnesses failed")

    return {
        "one_action_normal_form": {
            "instances": nf_details,
            "total_signed_checks": sum(v["signed_checks"] for v in nf_details.values()),
            "total_failures": sum(v["failures"] for v in nf_details.values()),
        },
        "dag_translation": {
            "duplication_formula_k12_tree_nodes": dup_tree_nodes,
            "duplication_formula_k12_distinct_subformulas": dup_distinct,
            "duplication_formula_k12_reachable_python_objects": dup_reach,
            "duplication_formula_k12_conjunctions_left_is_right": dup_shared,
            "flat_key_interning_scaling_dynamic": dag_scaling,
            "flat_key_interning_scaling_shared_static_unfolded_occurrences": static_scaling,
        },
        "edge_witnesses": {
            "nested_r_neg_IIp_at_pT_verified": w_IIp,
            "positive_support_non_congruence_under_negation_verified": w_pos_noncong,
            "static_single_formula_separation_Jp_at_pT_verified": w_static_sep,
        },
    }


# --- Proposition 3 (Finite-frame monotone iteration 2m|W|) and Remark (accum_neg_unanimity) ---

def verify_proposition_3_finite_frames() -> Dict:
    rng = random.Random(2026)
    p = Atom("p")
    sp_acc = {"p": Or(p, K("a", Neg(p)))}
    sn_acc = {"p": Or(Neg(p), K("a", p))}

    mono_v = bound_v = top_changes = 0
    for _ in range(100):
        nw = rng.randint(1, 5)
        rel = {"a": {w: {u for u in range(nw) if rng.random() < 0.5} for w in range(nw)}}
        M_bot = KripkeBelnapModel(list(range(nw)), rel, {"p": set()}, {"p": set()})
        cur = M_bot
        steps = 0
        for _ in range(2 * nw + 2):
            nxt = cur.apply_performative(sp_acc, sn_acc)
            if not (cur.v_pos["p"] <= nxt.v_pos["p"] and cur.v_neg["p"] <= nxt.v_neg["p"]):
                mono_v += 1
            if nxt.v_pos["p"] == cur.v_pos["p"] and nxt.v_neg["p"] == cur.v_neg["p"]:
                break
            steps += 1
            cur = nxt
        if steps > 2 * nw:
            bound_v += 1

        M_top = KripkeBelnapModel(list(range(nw)), rel, {"p": set(range(nw))}, {"p": set(range(nw))})
        nxt_top = M_top.apply_performative(sp_acc, sn_acc)
        if nxt_top.v_pos["p"] != M_top.v_pos["p"] or nxt_top.v_neg["p"] != M_top.v_neg["p"]:
            top_changes += 1

    # Pure replacement (K_a ~p, K_a p) on dead-end and serial frames
    sp_pure = {"p": K("a", Neg(p))}
    sn_pure = {"p": K("a", p)}
    M_dead_top = KripkeBelnapModel([0], {"a": {0: set()}}, {"p": {0}}, {"p": {0}})
    M_ser_top = KripkeBelnapModel([0], {"a": {0: {0}}}, {"p": {0}}, {"p": {0}})
    M_dead_bot = KripkeBelnapModel([0], {"a": {0: set()}}, {"p": set()}, {"p": set()})
    M_ser_bot = KripkeBelnapModel([0], {"a": {0: {0}}}, {"p": set()}, {"p": set()})
    pure_ok = (
        M_dead_top.apply_performative(sp_pure, sn_pure).val4(0, p) == B
        and M_ser_top.apply_performative(sp_pure, sn_pure).val4(0, p) == B
        and M_dead_bot.apply_performative(sp_pure, sn_pure).val4(0, p) == B
        and M_ser_bot.apply_performative(sp_pure, sn_pure).val4(0, p) == N
    )
    check(pure_ok, "Pure replacement dead-end/serial check failed")

    # Exact 2mn bottom-start chain witness for m in {1..4}, n in {1..5}
    tight_cases = []
    for m in range(1, 5):
        atoms = [f"p{i}" for i in range(m)]
        lits: List[Formula] = []
        for a in atoms:
            lits.append(Atom(a))
            lits.append(Neg(Atom(a)))
        sp_shift = {atoms[i]: (K("a", lits[-1]) if i == 0 else lits[2 * i - 1]) for i in range(m)}
        sn_shift = {atoms[i]: lits[2 * i] for i in range(m)}
        for n in range(1, 6):
            rel_chain = {"a": {w: (set() if w == 0 else {w - 1}) for w in range(n)}}
            cur = KripkeBelnapModel(list(range(n)), rel_chain, {a: set() for a in atoms}, {a: set() for a in atoms})
            strict_changes = 0
            while True:
                nxt = cur.apply_performative(sp_shift, sn_shift)
                if nxt.v_pos == cur.v_pos and nxt.v_neg == cur.v_neg:
                    break
                strict_changes += 1
                cur = nxt
            check(strict_changes == 2 * m * n, f"Exact 2mn witness failed for m={m}, n={n}: got {strict_changes}")
            tight_cases.append({"m": m, "n": n, "strict_changes": strict_changes})

    # Remark on accum_neg_unanimity: R_a(w) = {w} characterization
    id2_checks = id2_fail = 0
    M_id2_rel = {"a": {0: {0}, 1: {1}}}
    for v0, v1 in product(FOUR, repeat=2):
        vp_p = {w for w, v in ((0, v0), (1, v1)) if v[0] == 1}
        vn_p = {w for w, v in ((0, v0), (1, v1)) if v[1] == 1}
        M_id2 = KripkeBelnapModel([0, 1], M_id2_rel, {"p": vp_p}, {"p": vn_p})
        nxt = M_id2.apply_performative(sp_acc, sn_acc)
        for w, v in ((0, v0), (1, v1)):
            id2_checks += 1
            local_acc = (max(v[0], v[1]), max(v[0], v[1]))
            if nxt.val4(w, p) != local_acc:
                id2_fail += 1
    dead_div = KripkeBelnapModel([0], {"a": {0: set()}}, {"p": set()}, {"p": set()}).apply_performative(sp_acc, sn_acc).val4(0, p) == B
    succ_div = KripkeBelnapModel([0, 1], {"a": {0: {0, 1}, 1: {1}}}, {"p": {0}}, {"p": {1}}).apply_performative(sp_acc, sn_acc).val4(0, p) == T
    check(mono_v == 0 and bound_v == 0 and top_changes == 0 and id2_fail == 0 and dead_div and succ_div, "Proposition 3 / accum_neg check failed")

    return {
        "random_frames_checked": 100,
        "monotonicity_violations": mono_v,
        "bound_2mW_violations": bound_v,
        "top_all_B_changes_observed": top_changes,
        "pure_replacement_dead_end_and_serial_passed": pure_ok,
        "exact_2mn_chain_witness_pairs_verified": len(tight_cases),
        "accum_neg_unanimity": {
            "two_world_identity_frame_checks": id2_checks,
            "two_world_identity_frame_failures": id2_fail,
            "dead_end_N_yields_B_diverges_from_local_N": dead_div,
            "distinct_successor_F_stays_T_diverges_from_local_B": succ_div,
        },
    }


# --- Random 4-world 2-agent model checks ---

def run_random_4world_checks(n_models: int = 500) -> Dict:
    rng = random.Random(2026)
    p, q, r = Atom("p"), Atom("q"), Atom("r")
    actions = [
        ("identity", (), ()),
        ("epistemic_unanimity_flip", (("p", K("a", Neg(p))),), (("p", K("a", p)),)),
        ("accum_neg_unanimity", (("p", Or(p, K("a", Neg(p)))),), (("p", Or(Neg(p), K("a", p))),)),
        ("simultaneous_swap_pq", (("p", q), ("q", p)), (("p", Neg(q)), ("q", Neg(p)))),
        ("independent_signs", (("p", Or(p, K("b", q))),), (("p", And(Neg(r), K("a", p))),)),
    ]
    pos_c = neg_c = pos_f = neg_f = elim_f = k_f = dag_f = pub_c = pub_f = sd_c = sd_f = 0
    depth_hist = {"depth_0_static": 0, "depth_1": 0, "depth_2_plus": 0}

    for _ in range(n_models):
        M = random_model(rng, n_worlds=4)
        _, sp0, sn0 = rng.choice(actions)
        M_sem = M.apply_performative(dict(sp0), dict(sn0))
        M_cls = M.apply_classical_public_assignment(dict(sp0), dict(sn0))
        pub_c += 1
        if M_sem.v_pos != M_cls.v_pos or M_sem.v_neg != M_cls.v_neg:
            pub_f += 1

        for _ in range(5):
            dyn = random_dynamic_formula(rng, actions, depth=3, dyn_budget=2)
            d_val = action_depth(dyn)
            if d_val == 0:
                depth_hist["depth_0_static"] += 1
            elif d_val == 1:
                depth_hist["depth_1"] += 1
            else:
                depth_hist["depth_2_plus"] += 1

            rp, rn = reduce_pos(dyn), reduce_neg(dyn)
            if has_dynamic(rp) or has_dynamic(rn):
                elim_f += 1
            kp, kn = t_pos(rp), t_pos(rn)
            dp, dn = translate_dag(dyn, "+"), translate_dag(dyn, "-")
            ag = rng.choice(("a", "b"))
            sd_lhs = Neg(K(ag, Neg(dyn)))
            sd_rhs = K(ag, dyn)
            for w in M.worlds:
                sp_s, sn_s = M.sat_pos(w, dyn), M.sat_neg(w, dyn)
                pos_c += 1
                neg_c += 1
                sd_c += 1
                if sp_s != M.sat_pos(w, rp):
                    pos_f += 1
                if sn_s != M.sat_pos(w, rn):
                    neg_f += 1
                if sp_s != M.eval_classical_K(w, kp) or sn_s != M.eval_classical_K(w, kn):
                    k_f += 1
                if sp_s != M.eval_classical_K(w, dp) or sn_s != M.eval_classical_K(w, dn):
                    dag_f += 1
                if M.val4(w, sd_lhs) != M.val4(w, sd_rhs):
                    sd_f += 1

    total_f = pos_f + neg_f + elim_f + k_f + dag_f + pub_f + sd_f
    check(total_f == 0, f"Random 4-world checks reported {total_f} failures")
    return {
        "models_tested": n_models,
        "formulas_drawn": sum(depth_hist.values()),
        "action_depth_distribution": depth_hist,
        "signed_checks": pos_c + neg_c,
        "classical_K_checks": pos_c + neg_c,
        "dag_checks": pos_c + neg_c,
        "doubled_public_assignment_oracle_checks": pub_c,
        "self_duality_checks": sd_c,
        "total_failures": total_f,
    }


def run_all_modal_checks() -> Dict:
    sec3 = verify_section_3_properties()
    ab = run_targeted_suites_AB()
    suite_c = run_suite_C_independent_2agent()
    nf_dag = verify_normal_form_and_dag()
    prop1 = verify_proposition_1_static_linear_models(n_cases=500)
    thm2 = verify_theorem_2_single_agent_lower_bound()
    prop2 = verify_proposition_2_positive_only_lower_bound()
    thm3 = verify_theorem_3_pspace_qbf_reduction()
    prop3 = verify_proposition_3_finite_frames()
    rand4 = run_random_4world_checks(n_models=500)

    total_failures = (
        sec3["self_duality_2world_failures"]
        + sec3["all_N_reflexive_singleton_failures"]
        + ab["combined_targeted_failures"]
        + suite_c["signed_failures"]
        + suite_c["bitmask_vs_object_spot_check"]["failures"]
        + nf_dag["one_action_normal_form"]["total_failures"]
        + prop1["failures"]
        + thm2["exhaustive_small_frame_search_full_space"]["below_bound_countermodels_found"]
        + thm2["exhaustive_small_frame_search_monotone_reduced"]["below_bound_countermodels_found"]
        + thm3["disagreements"]
        + thm3["object_and_dag_cross_check_failures"]
        + prop3["monotonicity_violations"]
        + prop3["bound_2mW_violations"]
        + prop3["top_all_B_changes_observed"]
        + prop3["accum_neg_unanimity"]["two_world_identity_frame_failures"]
        + rand4["total_failures"]
    )
    check(total_failures == 0, f"Suite reported {total_failures} total failures")

    return {
        "schema_version": "1.0.0",
        "modal_convention": "forall/forall self-dual unanimity box on arbitrary Kripke-Belnap frames (W != empty, R_a subseteq W^2)",
        "section_3_basic_properties": sec3,
        "section_4_suites_AB": ab,
        "section_4_suite_C_independent_2agent": suite_c,
        "section_4_normal_form_and_dag": nf_dag,
        "proposition_1_static_linear_countermodels": prop1,
        "theorem_2_single_agent_exponential_lower_bound": thm2,
        "proposition_2_positive_only_multi_agent_lower_bound": prop2,
        "theorem_3_pspace_qbf_reduction": thm3,
        "proposition_3_finite_frame_monotone_iteration": prop3,
        "random_4world_checks": rand4,
        "total_failures": total_failures,
    }


if __name__ == "__main__":
    print(json.dumps(run_all_modal_checks(), indent=2))
