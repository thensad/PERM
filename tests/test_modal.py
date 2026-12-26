"""PERM: modal analysis checks (run in Blender):

    blender -b --factory-startup --python-exit-code 1 --python tests/test_modal.py -- --addon perm.py [--site <SciPy site>] [--out report.json]

1. Simply supported strip of shells (span 10 m, 1.0 x 0.4 m section, Poisson's ratio 0), run with the operator of the
   panel: total mass = rho L b t; vertical bending modes 1 to 3 against the closed-form Timoshenko beam (pinned ends,
   shear factor 5/6), also against Euler-Bernoulli; effective vertical mass of mode 1 = 8/pi^2 of the total;
   phi^T M phi = 1; K phi = w^2 M phi.
2. Files and the mode-shape object: the CSV, NPZ and report are written; shape key = mesh + mode / largest translation;
   'Show mode shape' sets the chosen key; the list drawn in the panel has one row per mode.
3. The same strip on bearing pads with a railing of beams on its edges and a second material: the mass includes the
   bars; the model still solves.
4. Wrong use ends with a message: materials without density; no mode-shape object.
5. The static solver is untouched by a modal run: a static solve after the modal run equals one before it.
"""
import os, sys, math, json, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bpy
import perm_testlib as T
from perm_testlib import call, select_verts, select_faces, check

perm = T.load_addon()
scn = bpy.context.scene
scn.perm_results_dir = tempfile.mkdtemp(prefix="perm_modal_")
OUT = T.opt("--out")

L, b, t, E, rho = 10.0, 1.0, 0.4, 30.0e9, 2500.0
nx, ny = 100, 8
V, F = T.grid(L, b, nx, ny, y0=-b / 2)
T.clear_scene()
o = T.new_mesh("strip", V, F)
call("perm.add_material", name="concrete", youngs_modulus=E, poissons_ratio=0.0, density=rho)
call("perm.add_section", name="S", thickness=t)
scn.perm_section_index = 0; scn.perm_material_index = 0
select_faces(o, None); call("perm.assign_material_to_faces"); call("perm.assign_section_to_faces"); T.obj_mode()
call("perm.reset_details")
sup0 = [i for i, p in enumerate(V) if abs(p[0]) < 1e-9]; supL = [i for i, p in enumerate(V) if abs(p[0] - L) < 1e-9]
select_verts(o, sup0); call("perm.assign_bc", group_name="A", bc_type='PINNED'); T.obj_mode()
select_verts(o, supL); call("perm.assign_bc", group_name="B", bc_type='ROLLER_X'); T.obj_mode()
scn.perm_gravity_x = 0.0; scn.perm_gravity_y = 0.0; scn.perm_gravity_z = -9.81; scn.perm_apply_gravity = True
scn.perm_mesh_topology = 'QUAD4'

# static solve before the modal run (check 5)
s_before = T.solve(o, gravity=True)
u_before = s_before.results.displacements.copy()

scn["perm_last_source"] = o.name
scn.perm_modal_case = "strip"; scn.perm_modal_n = 14; scn.perm_modal_shift = 0.0; scn.perm_modal_shapes = True
T.activate(o)
call("perm.modal")
d = scn["perm_modal_dir"]
z = np.load(os.path.join(d, "strip_modes.npz"))
P, U, f = z["P"], z["U"], z["f"]
check("1a total mass = rho L b t (kg)", float(z["mass_kg"]), rho * L * b * t, rtol=1e-6)

A_, I_ = b * t, b * t ** 3 / 12.0; G = E / 2.0; kap = 5.0 / 6.0
def timo(n, L=L):
    k = n * math.pi / L
    a = rho ** 2 * I_ / (kap * G); bq = -(rho * A_ + rho * I_ * k * k * (1.0 + E / (kap * G))); c = E * I_ * k ** 4
    w2 = (-bq - math.sqrt(bq * bq - 4 * a * c)) / (2 * a)
    return math.sqrt(w2) / (2 * math.pi)
euler = lambda n: n * n * math.pi / (2 * L * L) * math.sqrt(E * I_ / (rho * A_))
rows = [r.split(",") for r in open(os.path.join(d, "strip_modes.csv")).read().strip().splitlines()[1:]]
found = {}
for n in (1, 2, 3):
    ref = np.sin(n * math.pi * P[:, 0] / L)
    c = [abs(float(U[j][:, 2] @ ref)) / (np.linalg.norm(U[j].ravel()) * np.linalg.norm(ref) + 1e-300) for j in range(len(f))]
    j = int(np.argmax(c)); found[n] = j
    check(f"1b vertical bending mode {n}: shape is sin({n} pi x / L) (correlation)", c[j], 1.0, rtol=0.01)
    check(f"1c vertical bending mode {n} vs Timoshenko beam (Hz)", f[j], timo(n), rtol=0.005)
    check(f"1d vertical bending mode {n} vs Euler-Bernoulli beam (Hz)", f[j], euler(n), rtol=0.01 * n * n)
    check(f"1e mode {n} is listed as vertical", 1.0 if rows[j][2] == "vertical" else 0.0, 1.0, rtol=0)
check("1f effective vertical mass of bending mode 1 = 8/pi^2 (%)", float(rows[found[1]][5]), 800.0 / math.pi ** 2, rtol=0.005)
check("1g effective vertical mass of bending mode 2 = 0 (%)", float(rows[found[2]][5]), 0.0, rtol=0, atol=1e-6)
check("1h effective vertical mass of bending mode 3 = 8/(9 pi^2) (%)", float(rows[found[3]][5]), 800.0 / (9 * math.pi ** 2), rtol=0.02)
check("1i first mode of the list is the first vertical bending mode", found[1], 0, rtol=0, atol=0)

# matrices: normalisation and the eigen-equation
s = perm.perm_modal_capture(bpy.context, o)
K, M, free, total = perm.perm_modal_matrices(s, log=lambda *a: None)
fv, Vv = perm.perm_modal_eigen(K, M, nmodes=14, log=lambda *a: None)
check("1j frequencies of a second run equal the first (max rel. difference)", float(np.abs(fv / f - 1).max()), 0.0, rtol=0, atol=1e-8)
check("1k phi^T M phi = 1 (max deviation)", float(np.abs(np.einsum("ij,ij->j", Vv, M @ Vv) - 1).max()), 0.0, rtol=0, atol=1e-10)
res = max(float(np.linalg.norm(K @ Vv[:, j] - (2 * math.pi * fv[j]) ** 2 * (M @ Vv[:, j])) / np.linalg.norm(K @ Vv[:, j])) for j in range(14))
check("1l K phi = w^2 M phi (largest relative residual)", res, 0.0, rtol=0, atol=1e-6)
Md = M.toarray() if M.shape[0] < 8000 else None
if Md is not None:
    check("1m mass matrix is diagonal here (no offsets): largest off-diagonal / largest diagonal",
          float(np.abs(Md - np.diag(np.diag(Md))).max() / np.diag(Md).max()), 0.0, rtol=0, atol=1e-12)
# independent dense solution of the same matrices
import scipy.linalg as sla
if Md is not None:
    mu = sla.eigh(Md, K.toarray(), eigvals_only=True, subset_by_index=[len(Md) - 14, len(Md) - 1])    # M x = mu K x, mu = 1/w^2
    check("1n shift-invert Lanczos vs dense LAPACK on the same K, M (max rel. difference of 14 frequencies)",
          float(np.abs(np.sort(np.sqrt(1.0 / mu)) / (2 * math.pi) / fv - 1).max()), 0.0, rtol=0, atol=1e-8)
    check("1o K is symmetric as assembled (largest |K - K^T| / largest |K|)", float(abs(K - K.T).max() / abs(K).max()), 0.0, rtol=0, atol=1e-12)
# a small model takes the dense path of the add-on: same frequencies as the sparse path on the same matrices
sub = np.arange(0, 0)
fd_, Vd_ = perm.perm_modal_eigen(K[:540][:, :540].tocsr(), M[:540][:, :540].tocsr(), nmodes=5, log=lambda *a: None)
mu5 = sla.eigh(M[:540][:, :540].toarray(), K[:540][:, :540].toarray(), eigvals_only=True, subset_by_index=[535, 539])
check("1p dense path (models up to 600 DOF) vs LAPACK on the same sub-matrices (max rel. difference)",
      float(np.abs(np.sort(np.sqrt(1.0 / mu5)) / (2 * math.pi) / fd_ - 1).max()), 0.0, rtol=0, atol=1e-6)

# ---------------------------------------------------------------- 2. files, object, show
for ext in ("_modes.csv", "_modes.npz", "_report.txt"):
    check(f"2a file strip{ext} written", 1.0 if os.path.isfile(os.path.join(d, "strip" + ext)) else 0.0, 1.0, rtol=0)
ob = bpy.data.objects.get("PERM_modes_strip")
check("2b mode-shape object exists", 1.0 if ob is not None else 0.0, 1.0, rtol=0)
kb = ob.data.shape_keys.key_blocks
check("2c one shape key per mode (+ Basis)", len(kb), 15, rtol=0)
nv = len(ob.data.vertices)
basis = np.empty(nv * 3); kb[0].data.foreach_get("co", basis); basis = basis.reshape(nv, 3)
k1 = np.empty(nv * 3); kb[1].data.foreach_get("co", k1); k1 = k1.reshape(nv, 3)
dd = k1 - basis
check("2d shape key 1: largest translation = 1 m", float(np.abs(dd).max()), 1.0, rtol=1e-5)
# vertex -> node by position
from scipy.spatial import cKDTree
_, nn = cKDTree(P).query(np.array([ob.matrix_world @ v.co for v in ob.data.vertices]) if False else basis)
check("2e shape key 1 = mode 1 / its largest translation (max difference, m)",
      float(np.abs(dd - U[0][nn] / np.abs(U[0]).max()).max()), 0.0, rtol=0, atol=1e-5)
scn.perm_modal_mode = 3; scn.perm_modal_amp = 0.25; scn.perm_modal_animate = False
call("perm.modal_show")
vals = [k.value for k in kb[1:]]
check("2f 'Show mode shape': key 3 = amplitude, the others 0", 1.0 if (abs(vals[2] - 0.25) < 1e-6 and sum(abs(v) for v in vals) - abs(vals[2]) < 1e-9) else 0.0, 1.0, rtol=0)
scn.perm_modal_animate = True
call("perm.modal_show")
bpy.context.scene.frame_set(13)
check("2g animated: a quarter of the cycle (frame 13 of 48) shows the full amplitude", kb[3].value, 0.25, rtol=1e-4)
scn.perm_modal_mode = 99
call("perm.modal_show", expect=('CANCELLED',))
check("2h list for the panel: one row per mode", len(json.loads(scn["perm_modal_rows"])), 14, rtol=0)

# ---------------------------------------------------------------- 5. the static solver is untouched
s_after = T.solve(o, gravity=True)
check("5a static displacements after the modal run = before (max difference, m)",
      float(np.abs(s_after.results.displacements - u_before).max()), 0.0, rtol=0, atol=1e-14)
w_mid = -float(u_before[np.argmin(np.linalg.norm(s_before.node_coords - np.array([L / 2, 0, 0]), axis=1)), 2])
q = rho * A_ * 9.81
check("5b static midspan deflection under self-weight vs beam theory with shear (m)", w_mid,
      5 * q * L ** 4 / (384 * E * I_) + q * L * L / (8 * kap * G * A_), rtol=0.01)
# Rayleigh: f1 ~ 17.75 / sqrt(deflection in mm) is a rule of thumb; the exact relation for a uniform beam is
# f1 = (pi/2) sqrt(5 g / (384 w)) * ... -> checked through the beam formulas above, not repeated here

# ---------------------------------------------------------------- 3. pads, bars, a second material
T.clear_scene()
E2 = [(i * (ny + 1) + 0, (i + 1) * (ny + 1) + 0) for i in range(nx)] + [(i * (ny + 1) + ny, (i + 1) * (ny + 1) + ny) for i in range(nx)]
o = T.new_mesh("strip2", V, F)
call("perm.add_material", name="concrete", youngs_modulus=E, poissons_ratio=0.2, density=rho)
call("perm.add_material", name="steel", youngs_modulus=200e9, poissons_ratio=0.3, density=7850.0)
call("perm.add_section", name="S", thickness=t)
scn.perm_section_index = 0; scn.perm_material_index = 0
select_faces(o, None); call("perm.assign_material_to_faces"); call("perm.assign_section_to_faces"); T.obj_mode()
call("perm.reset_details")
scn.perm_opt_bearing_pads = True; scn.perm_opt_pad_length = 0.3; scn.perm_opt_pad_width = 0.3
c0 = [i for i, p in enumerate(V) if abs(p[0]) < 1e-9 and abs(abs(p[1]) - 0.25) < 1e-9]
cL = [i for i, p in enumerate(V) if abs(p[0] - L) < 1e-9 and abs(abs(p[1]) - 0.25) < 1e-9]
select_verts(o, c0); call("perm.assign_bc", group_name="A", bc_type='PINNED'); T.obj_mode()
select_verts(o, cL); call("perm.assign_bc", group_name="B", bc_type='ROLLER_X'); T.obj_mode()
call("perm.add_section", name="Bar", thickness=0.01, area=1.0e-3)
scn.perm_material_index = 1; scn.perm_section_index = 1
sec = scn.perm_sections[1]
sec.beam_shape = 'RECT'; sec.dim_b = 0.05; sec.dim_h = 0.10
call("perm.add_element_type", name="Tie", kind='TRUSS_T2')
scn.perm_element_type_index = len(scn.perm_element_types) - 1
select_verts(o, [i for i, p in enumerate(V) if abs(p[1] + b / 2) < 1e-9], 'EDGE')
call("perm.assign_element_type", replace_existing=True); T.obj_mode(); T.activate(o)
call("perm.add_element_type", name="Rib", kind='BEAM_B2')
scn.perm_element_type_index = len(scn.perm_element_types) - 1
select_verts(o, [i for i, p in enumerate(V) if abs(p[1] - b / 2) < 1e-9], 'EDGE')
call("perm.assign_element_type", replace_existing=True); T.obj_mode(); T.activate(o)
scn["perm_last_source"] = o.name; scn.perm_modal_case = "pads"; scn.perm_modal_n = 6
T.activate(o)
call("perm.modal")
z3 = np.load(os.path.join(scn["perm_modal_dir"], "pads_modes.npz"))
m_bars = 7850.0 * L * (1.0e-3 + 0.05 * 0.10)
check("3a strip + truss bars on one edge + beams on the other: mass = shells + rho A L of the bars (kg)", float(z3["mass_kg"]),
      rho * L * b * t + m_bars, rtol=1e-6)
s3 = perm.perm_modal_capture(bpy.context, o)
m_perm = sum((s3.converter.materials[e.material_id].density * (
    (lambda sec: (sec['beam']['A'] if sec.get('beam') else float(sec.get('area', 0.0))))(s3.converter.sections[e.section_id])
    * float(np.linalg.norm(np.diff(s3._get_element_coords(e)[:2], axis=0))) if perm._perm_is_line(e)
    else e.thickness * s3._compute_element_area(s3._get_element_coords(e), e.element_type)))
    for e in s3.converter.elements.values() if not getattr(e, 'viz_only', False))
check("3a' mass = the mass PERM's self-weight uses (kg)", float(z3["mass_kg"]), m_perm, rtol=1e-9)
# pads 0.3 m long: the span between pad centres is L - 0.3; bars add 4.7 % mass and some stiffness
check("3b on four bearing pads: first vertical mode near the beam of span L - 0.3 m (Hz)",
      float(z3["f"][0]), timo(1, L - 0.3) , rtol=0.04)
check("3c no rigid-body mode (first frequency > 1 Hz)", 1.0 if z3["f"][0] > 1.0 else 0.0, 1.0, rtol=0)

# ---------------------------------------------------------------- 4. wrong use
T.clear_scene()
o = T.new_mesh("nomass", V, F)
call("perm.add_material", name="m", youngs_modulus=E, poissons_ratio=0.2, density=0.0)
call("perm.add_section", name="S", thickness=t)
scn.perm_section_index = 0; scn.perm_material_index = 0
select_faces(o, None); call("perm.assign_material_to_faces"); call("perm.assign_section_to_faces"); T.obj_mode()
call("perm.reset_details")
select_verts(o, sup0); call("perm.assign_bc", group_name="A", bc_type='PINNED'); T.obj_mode()
select_verts(o, supL); call("perm.assign_bc", group_name="B", bc_type='ROLLER_X'); T.obj_mode()
scn["perm_last_source"] = o.name; T.activate(o)
call("perm.modal", expect=('CANCELLED',))
T.clear_scene()
scn["perm_last_source"] = ""
call("perm.modal", expect=('CANCELLED',))

bad = [k for k, v in T.LOG.items() for (_, st, _) in v if st == "ERROR" or st.startswith("UNEXPECTED")]
check("operators: no Python error, outcomes as expected", len(bad), 0, rtol=0)
if OUT:
    json.dump(T.CHECKS, open(OUT, "w"), indent=1)
n_bad = sum(1 for c in T.CHECKS if not c['ok'])
print(f"\nRESULT: {'PASS' if n_bad == 0 else 'FAIL'} ({len(T.CHECKS) - n_bad} of {len(T.CHECKS)} checks)")
sys.exit(0 if n_bad == 0 else 1)
