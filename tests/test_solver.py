"""PERM: the linear solver of RUN ANALYSIS (run in Blender):

    blender -b --factory-startup --python-exit-code 1 --python tests/test_solver.py -- --addon perm.py [--site <SciPy site>] [--out report.json]

1. A curved shell under self-weight, solved with SciPy alone and, where PyPardiso is installed, with PyPardiso: the same
   displacements, reactions, stresses and moments; the report names the library and gives the residual.
2. PyPardiso missing, or its Intel library missing: SciPy takes over, with the same result.
3. The two tests of a solution, on chains of springs with stiff links and a known exact solution. Links 1e9 times stiffer: the
   residual cannot go below 1e-6 in double precision; the solution is accepted by the size of the correction, and its true error is
   as small. Links 1e12 times stiffer: the digits are lost, and the solution is not accepted.
4. A plate pinned along one edge only (it turns about that edge) and a plate with a loose second part: PERM says that the
   results must not be used, in the report and in the status bar. The same plate, held, gives no such warning.
Without PyPardiso the checks that need it are left out and the script says so.
"""
import os, sys, tempfile, glob, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bpy
import perm_testlib as T
from perm_testlib import call, select_verts, select_faces, check

perm = T.load_addon()
from scipy import sparse
scn = bpy.context.scene; scn.perm_results_dir = tempfile.mkdtemp(prefix="perm_solver_")
try:
    import pypardiso
    pypardiso.PyPardisoSolver(); HAS = True
except Exception as e:
    HAS = False; print("PyPardiso is not available here:", e)


class without:
    """PyPardiso as if it were not installed."""
    def __enter__(self): self.m = sys.modules.get("pypardiso"); sys.modules["pypardiso"] = None
    def __exit__(self, *a):
        if self.m is None: sys.modules.pop("pypardiso", None)
        else: sys.modules["pypardiso"] = self.m


def model(V, F, supports):
    T.clear_scene(); o = T.new_mesh("m", V, F)
    call("perm.add_material", name="c", youngs_modulus=30e9, poissons_ratio=0.2, density=2400.0); call("perm.add_section", name="S", thickness=0.1)
    scn.perm_section_index = 0; scn.perm_material_index = 0
    select_faces(o, None); call("perm.assign_material_to_faces"); call("perm.assign_section_to_faces"); T.obj_mode(); call("perm.reset_details")
    for name, test, kind in supports:
        select_verts(o, [i for i, p in enumerate(V) if test(p)]); call("perm.assign_bc", group_name=name, bc_type=kind); T.obj_mode()
    scn.perm_gravity_x = 0.0; scn.perm_gravity_y = 0.0; scn.perm_gravity_z = -9.81; scn.perm_mesh_topology = 'QUAD4'
    return o


def run(o):
    s = T.solve(o, gravity=True); r = s.results; d = lambda q: np.array([np.ravel(q[k]) for k in sorted(q)], float)
    files = sorted(glob.glob(os.path.join(scn.perm_results_dir, "*.txt")), key=os.path.getmtime)
    return s, dict(displacements=r.displacements.copy(), reactions=r.reaction_forces.copy(), stresses_top=d(r.stresses_top), stresses_bottom=d(r.stresses_bot),
                   moments=d(r.moments)), open(files[-1], encoding="utf-8").read()


true = lambda name, ok: check(name, 1.0 if ok else 0.0, 1.0, rtol=1e-12)
V, F = T.grid(6.0, 2.0, 60, 20, y0=-1.0); V = [(p[0], p[1], 0.3 * np.cos(1.2 * p[1])) for p in V]
held = [("A", lambda p: abs(p[0]) < 1e-9, 'PINNED'), ("B", lambda p: abs(p[0] - 6.0) < 1e-9, 'ROLLER_X')]
o = model(V, F, held)
with without():
    s, a, rep = run(o)
true("1a SciPy alone: named in the solver and in the report", s._solve_engine.startswith("SciPy SuperLU") and "Linear solver : SciPy SuperLU" in rep)
true("1b the report gives the residual, and no warning", "Solution check: residual" in rep and "WARNING     : The equations" not in rep)
check("1c SciPy: residual below the limit", s._solve_residual, 0.0, atol=perm.PERM_SOLVE_RESIDUAL)
if HAS:
    s, b, rep = run(o)
    true("1d PyPardiso: named in the solver and in the report", s._solve_engine.startswith("PyPardiso") and "Linear solver : PyPardiso" in rep)
    check("1e PyPardiso: residual below the limit", s._solve_residual, 0.0, atol=perm.PERM_SOLVE_RESIDUAL)
    for k in a:
        check(f"1f {k}: largest difference between the libraries / largest value", float(np.abs(a[k] - b[k]).max() / np.abs(a[k]).max()), 0.0, atol=1e-8)
    env, find = os.environ.pop("PYPARDISO_MKL_RT", None), pypardiso.PyPardisoSolver
    def broken(*a, **k): raise ImportError("Shared library mkl_rt not found (test)")
    pypardiso.PyPardisoSolver = broken
    try: s, c, rep = run(o)
    finally:
        pypardiso.PyPardisoSolver = find
        if env: os.environ["PYPARDISO_MKL_RT"] = env
    true("2a Intel's library missing: SciPy takes over", s._solve_engine.startswith("SciPy SuperLU"))
    check("2b the same displacements", float(np.abs(c["displacements"] - a["displacements"]).max()), 0.0, atol=1e-15)

# 3. n nodes with 6 DOF: every DOF a chain of springs to the ground, k = 1; every third spring a link of k = stiff
n = 60
def chain(stiff):
    k = np.ones(n); k[2::3] = stiff; C = sparse.lil_matrix((n, n))
    for i in range(n):
        C[i, i] += k[i]
        if i: C[i - 1, i - 1] += k[i]; C[i, i - 1] -= k[i]; C[i - 1, i] -= k[i]
    K = sparse.kron(C.tocsr(), sparse.identity(6)).tocsr(); f = np.tile(np.linspace(1.0, 2.0, 6), n)
    return K, f, np.outer(np.cumsum(np.arange(n, 0, -1) / k), np.linspace(1.0, 2.0, 6)).ravel()
for lib in (["PyPardiso"] if HAS else []) + ["SciPy"]:
    for stiff, ok in ((1e9, True), (1e12, False)):
        K, f, exact = chain(stiff)
        with (contextlib.nullcontext() if lib == "PyPardiso" else without()):
            u, eng, r = perm._perm_linear_solve(K, f)
        i = dict(perm._PERM_SOLVE_INFO); err = float(np.abs(u - exact).max() / exact.max())
        print(f"   {lib}, links {stiff:.0e} times stiffer: {eng}, residual {r:.1e}, {i}, true error {err:.1e}")
        if ok:
            true(f"3a {lib}: links 1e9 times stiffer, residual above 1e-6, accepted by the correction", eng.startswith(lib) and "COLAMD" not in eng and i["accepted"]
                 and r > perm.PERM_SOLVE_RESIDUAL and i["correction"] < perm.PERM_SOLVE_CORRECTION)
            check(f"3b {lib}: true error of that solution", err, 0.0, atol=perm.PERM_SOLVE_CORRECTION)
        else:
            true(f"3c {lib}: links 1e12 times stiffer, the digits are lost (true error {err:.0e}): not accepted", not i["accepted"] and err > perm.PERM_SOLVE_CORRECTION)

# 4. models that are not held
turn = [("A", lambda p: abs(p[0]) < 1e-9, 'PINNED')]
P, Q = T.grid(4.0, 2.0, 16, 8); P2 = [(p[0] + 10.0, p[1], p[2]) for p in P]; Q2 = [tuple(i + len(P) for i in f_) for f_ in Q]
for name, V_, F_, sup, bad in (("4a pinned along one edge", P, Q, turn, True), ("4b loose second part", list(P) + P2, list(Q) + Q2, [("A", lambda p: abs(p[0]) < 1e-9, 'FIXED')], True),
                               ("4c clamped along that edge", P, Q, [("A", lambda p: abs(p[0]) < 1e-9, 'FIXED')], False)):
    o = model(V_, F_, sup)
    for lib in (["PyPardiso"] if HAS else []) + ["SciPy"]:
        with (contextlib.nullcontext() if lib == "PyPardiso" else without()):
            s, r_, rep = run(o)
        true(f"{name}, {lib}: " + ("PERM says that the results must not be used" if bad else "no warning"), ("WARNING     : The equations have no reliable solution" in rep) == bad and s._solve_ok != bad)

bad = [k for k, v in T.LOG.items() for (_, st, _) in v if st == "ERROR" or st.startswith("UNEXPECTED")]
check("operators: no Python error, outcomes as expected", len(bad), 0, rtol=0)
if T.opt("--out"):
    import json; json.dump(T.CHECKS, open(T.opt("--out"), "w"), indent=1)
n_bad = sum(1 for c in T.CHECKS if not c['ok'])
print(f"\nRESULT: {'PASS' if n_bad == 0 else 'FAIL'} ({len(T.CHECKS) - n_bad} of {len(T.CHECKS)} checks; PyPardiso {'tested' if HAS else 'not available, SciPy only'})")
sys.exit(0 if n_bad == 0 else 1)
