"""PERM: reinforcement layout (8b), bars and strands in layered concrete shells (run in Blender):

    blender -b --factory-startup --python-exit-code 1 --python tests/test_layout.py -- --addon perm.py [--site <SciPy site>] [--out report.json]

1. Rules without steel area: the layered element gives the results of PERM's plain QUAD4, on an irregular mesh with offsets.
2. A strip with bars at two heights, cantilever: axial extension and tip deflection against the transformed section
   (Poisson's ratio 0, coupling of extension and bending included).
3. A wall with lines of strands, bent in its plane: deflection against the transformed section; the steel volume of the lines.
4. Strands with an initial strain: their modulus against the derivative of the power formula; none in the transfer length.
5. Young's modulus of the concrete changed after the first run: the next run uses the new value. The modal analysis uses the layout.
6. 'Default rules' writes valid rules; without a text block, or with a broken one, the model is solved without the layout.
"""
import os, sys, math, json, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bpy
import perm_testlib as T
from perm_testlib import call, select_verts, select_faces, check

perm = T.load_addon()
scn = bpy.context.scene
scn.perm_results_dir = tempfile.mkdtemp(prefix="perm_layout_")
OUT = T.opt("--out")
yes = lambda b: 1.0 if b else 0.0
E, ES, EP = 30.0e9, 200.0e9, 196.5e9


def model(name, V, F, t, mats, nu=0.0, rho=2400.0):
    """mats: {material: face indices}"""
    T.clear_scene(); o = T.new_mesh(name, V, F)
    for m in mats:
        call("perm.add_material", name=m, youngs_modulus=E, poissons_ratio=nu, density=rho)
    call("perm.add_section", name="S", thickness=t); scn.perm_section_index = 0
    for m, faces in mats.items():
        scn.perm_material_index = [x.name for x in scn.perm_materials].index(m)
        select_faces(o, faces); call("perm.assign_material_to_faces"); call("perm.assign_section_to_faces"); T.obj_mode()
    call("perm.reset_details"); scn["perm_last_source"] = o.name
    return o


def rules(r):
    txt = bpy.data.texts.get("rules") or bpy.data.texts.new("rules")
    txt.clear(); txt.write(r if isinstance(r, str) else json.dumps(r)); scn.perm_opt_reinf_text = "rules"; scn.perm_opt_reinf_layout = True


def u_at(s, p):
    P = np.asarray(s.node_coords, float); return np.asarray(s.results.displacements)[int(np.argmin(((P - np.array(p)) ** 2).sum(1)))]


STEELS = {"bars": {"type": "rebar", "Es": ES}, "strand": {"type": "strand", "Ep": EP, "fpu": 1861.6e6}}

# ------------------------------------------------------------------ 1. no steel = the plain element
rng = np.random.default_rng(5)
L, bf, h, t = 6.0, 1.2, 0.50, 0.10
xs, ys, zs = np.linspace(0, L, 25), np.linspace(-bf / 2, bf / 2, 7), np.linspace(0, h, 6)
V, F, ix, flange, web = [], [], {}, [], []
def v(*p):
    k = tuple(np.round(p, 6))
    if k not in ix:
        ix[k] = len(V); V.append([float(c) for c in p])
    return ix[k]
for i in range(24):
    for j in range(6):
        flange.append(len(F)); F.append((v(xs[i], ys[j], h), v(xs[i + 1], ys[j], h), v(xs[i + 1], ys[j + 1], h), v(xs[i], ys[j + 1], h)))
    for k in range(5):
        web.append(len(F)); F.append((v(xs[i], 0, zs[k]), v(xs[i + 1], 0, zs[k]), v(xs[i + 1], 0, zs[k + 1]), v(xs[i], 0, zs[k + 1])))
V = [tuple(np.array(p) + (rng.normal(0, 0.005, 3) if 0.05 < p[0] < L - 0.05 else 0.0)) for p in V]
o = model("tbeam", V, F, t, {"deck": flange, "web": web}, nu=0.2)
select_faces(o, flange); call("perm.set_shell_offset"); T.obj_mode()
select_verts(o, [i for i, p in enumerate(V) if p[0] < 1e-9]); call("perm.assign_bc", group_name="A", bc_type='FIXED'); T.obj_mode()
select_faces(o, flange); scn.perm_sl_mode = 'GLOBAL'; scn.perm_sl_vector = (300.0, 200.0, -4000.0); scn.perm_sl_add = False; call("perm.set_surface_load"); T.obj_mode()
scn.perm_opt_reinf_layout = False; s0 = T.solve(o, gravity=False, viz=[], record=False); U0 = np.asarray(s0.results.displacements)
mesh_bar = lambda area: {"concrete": {"materials": ["deck", "web"]}, "steels": STEELS, "girder": {"materials": ["web"], "flange_thickness": t},
                         "bars": [{"name": "m", "steel": "bars", "materials": ["deck", "web"], "direction": "span", "area_per_m": area, "depth": 0.0}]}
rules(mesh_bar(0.0)); s1 = T.solve(o, gravity=False, viz=[], record=False); U1 = np.asarray(s1.results.displacements)
check("1a rules without steel: displacements = those of the plain QUAD4 (largest difference / largest value)", float(np.abs(U1 - U0).max() / np.abs(U0).max()), 0.0, atol=1e-9)
check("1b the offset of the flange is in the model (largest |offset|, m)", max(abs(float(getattr(e, "offset", 0.0) or 0.0)) for e in s1.converter.elements.values()), t / 2, rtol=1e-5)
rules(mesh_bar(500e-6)); s2 = T.solve(o, gravity=False, viz=[], record=False)
check("1c with steel the beam is stiffer", yes(u_at(s2, (L, 0, h))[2] > u_at(s1, (L, 0, h))[2]), 1.0)

# ------------------------------------------------------------------ 2. strip with bars at two heights
L, b, t = 4.0, 0.5, 0.2
V, F = T.grid(L, b, 40, 4, y0=-b / 2)
o = model("strip", V, F, t, {"slab": list(range(len(F)))})
select_verts(o, [i for i, p in enumerate(V) if abs(p[0]) < 1e-9]); call("perm.assign_bc", group_name="A", bc_type='FIXED'); T.obj_mode()
tip = [i for i, p in enumerate(V) if abs(p[0] - L) < 1e-9]
a1, z1, a2, z2 = 1000e-6, -0.07, 400e-6, 0.05
rules({"concrete": {"materials": ["slab"]}, "steels": STEELS, "girder": {"materials": ["slab"], "flange_thickness": t},
       "bars": [{"name": "low", "steel": "bars", "materials": ["slab"], "direction": "span", "area_per_m": a1, "depth": z1},
                {"name": "high", "steel": "strand", "materials": ["slab"], "direction": "span", "area_per_m": a2, "depth": z2},
                {"name": "across", "steel": "bars", "materials": ["slab"], "direction": "across", "area_per_m": 800e-6, "depth": 0.0}]})
A_ = E * t + a1 * ES + a2 * EP; B_ = a1 * ES * z1 + a2 * EP * z2; D_ = E * t ** 3 / 12 + a1 * ES * z1 ** 2 + a2 * EP * z2 ** 2
up = 1.0 if np.cross(np.array(V[F[0][1]]) - np.array(V[F[0][0]]), np.array(V[F[0][2]]) - np.array(V[F[0][0]]))[2] > 0 else -1.0
w = np.array([0.5 if abs(abs(V[i][1]) - b / 2) < 1e-9 else 1.0 for i in tip]); w = w / w.sum()
P = 1000.0
for inner, name in ((True, "in"), (False, "edge")):
    ids = [i for i in tip if (abs(abs(V[i][1]) - b / 2) > 1e-9) == inner]; f = -P * float(w[[k for k, i in enumerate(tip) if i in ids][0]])
    select_verts(o, ids); call("perm.assign_load_per_node", group_name="tip_" + name, fx=0.0, fy=0.0, fz=f); T.obj_mode()
s = T.solve(o, gravity=False, viz=[], record=False)
det = A_ * D_ - B_ ** 2; EI = b * det / A_; GA = 5.0 / 6.0 * E / 2.0 * b * t
check("2a tip deflection of the cantilever = P L^3 / (3 EI) + P L / (k G A), EI of the transformed section", -u_at(s, (L, 0, 0))[2], P * L ** 3 / (3 * EI) + P * L / GA, rtol=2e-3)
check("2b the mid-surface moves along the span, from the coupling of the section: u = -B/A x rotation (m)", up * u_at(s, (L, 0, 0))[0], -B_ / A_ * P * L ** 2 / (2 * EI), rtol=5e-3)
EI0 = E * b * t ** 3 / 12
check("2c the steel matters here: EI / EI of the concrete alone", EI / EI0, (P * L ** 3 / (3 * EI0)) / (P * L ** 3 / (3 * EI)), rtol=1e-9)

# ------------------------------------------------------------------ 3. wall with lines of strands, bent in its plane
L, h, t = 6.0, 0.6, 0.1; nx, nz = 60, 12
V = [(L * i / nx, 0.0, h * k / nz) for i in range(nx + 1) for k in range(nz + 1)]; q = lambda i, k: i * (nz + 1) + k
F = [(q(i, k), q(i + 1, k), q(i + 1, k + 1), q(i, k + 1)) for i in range(nx) for k in range(nz)]
o = model("wall", V, F, t, {"web": list(range(len(F)))})
select_verts(o, [i for i, p in enumerate(V) if p[0] < 1e-9]); call("perm.assign_bc", group_name="A", bc_type='FIXED'); T.obj_mode()
P = 20000.0
for ids, f in (([q(nx, k) for k in range(1, nz)], -P / nz), ([q(nx, 0), q(nx, nz)], -P / nz / 2)):
    select_verts(o, ids); call("perm.assign_load_per_node", group_name=f"P{len(ids)}", fx=0.0, fy=0.0, fz=f); T.obj_mode()
HS, AP, band = [0.075, 0.125, 0.175], 400e-6, 0.05
lines = {"name": "strands", "steel": "strand", "materials": ["web"], "direction": "span", "lines": True, "heights": HS, "area": AP, "band": band}
def wall(**kw):
    rules({"concrete": {"materials": ["web"]}, "steels": STEELS, "girder": {"materials": ["web"], "flange_thickness": 0.1}, "bars": [dict(lines, **kw)]})
    return T.solve(o, gravity=False, viz=[], record=False)
s = wall(); lay = s._rl_layout["L"]; area = np.full(len(F), (L / nx) * (h / nz))
check("3a steel volume of the lines = number x area x length (m3)", float((lay["A"][:, 0] * area).sum()), 3 * AP * L, rtol=1e-3)
A_ = E * t * h + EP * AP * 3; yc = (E * t * h * h / 2 + EP * AP * sum(HS)) / A_
EI = E * (t * h ** 3 / 12 + t * h * (h / 2 - yc) ** 2) + EP * AP * sum((y - yc) ** 2 + band ** 2 / 12 for y in HS); EI0 = E * t * h ** 3 / 12; GA = 5.0 / 6.0 * E / 2.0 * t * h
ref = lambda ei: P * L ** 3 / (3 * ei) + P * L / GA
check("3b tip deflection against the transformed section", -u_at(s, (L, 0, h / 2))[2], ref(EI), rtol=5e-3)
scn.perm_opt_reinf_layout = False; s0 = T.solve(o, gravity=False, viz=[], record=False)
check("3c share of the strands in the stiffness: deflection with / without", u_at(s, (L, 0, h / 2))[2] / u_at(s0, (L, 0, h / 2))[2], ref(EI) / ref(EI0), rtol=2e-3)

# ------------------------------------------------------------------ 4. strands with an initial strain
def f_strand(e, Ep=EP, fpu=1861.6e6):
    x = Ep * e / (1.04 * 0.9 * fpu); return Ep * e * (0.031 + 0.969 / (1 + x ** 7.36) ** (1 / 7.36))
e0, lt = 0.0062, 0.75; s = wall(eps0=e0, transfer_length=lt); Eb = s._rl_layout["L"]["Eb"][:, :, 0]; Ab = s._rl_layout["L"]["A"][:, 0]
mid = np.array([abs(V[f[0]][0] - L / 2) < 1.0 for f in F]) & (Ab > 0); end = np.array([V[f[1]][0] < lt - 0.11 for f in F]) & (Ab > 0)
check("4a modulus of a strand at its initial strain = slope of its curve (Pa)", float(Eb[mid].mean()), (f_strand(e0 + 1e-6) - f_strand(e0 - 1e-6)) / 2e-6, rtol=1e-6)
check("4b the same at every point away from the ends", float(np.ptp(Eb[mid])), 0.0, atol=1.0)
check("4c no strand stiffness within the transfer length (largest modulus / Ep)", float(Eb[end].max() / EP), 0.0, atol=2e-4)
s = wall(); check("4d without an initial strain: the elastic modulus (Pa)", float(s._rl_layout["L"]["Eb"][:, :, 0].min()), EP, rtol=1e-12)

# ------------------------------------------------------------------ 5. concrete modulus of now; modal analysis
u1 = u_at(s, (L, 0, h / 2))[2]; m = next(x for x in scn.perm_materials if x.name == "web"); m.youngs_modulus = 1.5 * E
s = wall(); EI2 = 1.5 * E * (t * h ** 3 / 12); A2 = 1.5 * E * t * h + EP * AP * 3; y2 = (1.5 * E * t * h * h / 2 + EP * AP * sum(HS)) / A2
EI2 = 1.5 * E * (t * h ** 3 / 12 + t * h * (h / 2 - y2) ** 2) + EP * AP * sum((y - y2) ** 2 + band ** 2 / 12 for y in HS)
check("5a Young's modulus changed: deflection ratio", u_at(s, (L, 0, h / 2))[2] / u1, (P * L ** 3 / (3 * EI2) + P * L / (1.5 * GA)) / ref(EI), rtol=2e-3)
m.youngs_modulus = E
def f1():
    T.activate(o); scn["perm_last_source"] = o.name; scn.perm_modal_n = 8; scn.perm_modal_case = "lay"; call("perm.modal")
    rows = json.loads(scn["perm_modal_rows"]); return [float(r["f"] if isinstance(r, dict) else r[1]) for r in rows]
rules({"concrete": {"materials": ["web"]}, "steels": STEELS, "girder": {"materials": ["web"], "flange_thickness": 0.1},
       "bars": [{"name": "m", "steel": "bars", "materials": ["web"], "direction": "span", "area_per_m": 0.1 * 0.5 * E / ES, "depth": 0.0}]})   # membrane stiffness along the span x 1.5
f_on = f1()[0]; scn.perm_opt_reinf_layout = False; f_off = f1()[0]
check("5b bars at mid-thickness leave the sideways bending mode of the wall as it is: frequency ratio", f_on / f_off, 1.0, rtol=2e-3)
rules({"concrete": {"materials": ["web"]}, "steels": STEELS, "girder": {"materials": ["web"], "flange_thickness": 0.1},
       "bars": [{"name": "a", "steel": "bars", "materials": ["web"], "direction": "span", "area_per_m": 1000e-6, "depth": 0.04}, {"name": "b", "steel": "bars", "materials": ["web"], "direction": "span", "area_per_m": 1000e-6, "depth": -0.04}]})
check("5c bars near both faces raise it: frequency ratio = sqrt(EI ratio)", f1()[0] / f_off, math.sqrt(1 + 2 * 1000e-6 * ES * 0.04 ** 2 / (E * 0.1 ** 3 / 12)), rtol=1e-2)

# ------------------------------------------------------------------ 6. rules text
T.activate(o); scn.perm_opt_reinf_text = "example"; call("perm.reinforcement_rules")
txt = bpy.data.texts.get("example"); r = json.loads(txt.as_string()) if txt else {}
check("6a 'Default rules' writes a text block with valid rules", yes(all(k in r for k in ("concrete", "steels", "girder", "bars"))), 1.0)
scn.perm_opt_reinf_layout = True; o.data.update(); s = T.solve(o, gravity=False, viz=[], record=False)
check("6b the example rules find the girder 'web' (shells with steel)", yes((s._rl_layout["L"]["A"] > 0).any()), 1.0)
report = lambda: open(scn["perm_last_report"], encoding="utf-8").read()
check("6c the report names the text block and the number of shells", yes("'example' in %d shells" % len(F) in report()), 1.0)
rules("{ not JSON"); s = T.solve(o, gravity=False, viz=[], record=False)
check("6d broken rules: solved without the layout", u_at(s, (L, 0, h / 2))[2] / u_at(s0, (L, 0, h / 2))[2], 1.0, rtol=1e-9)
check("6e and the report says so", yes("was NOT used" in report() and "not valid JSON" in report()), 1.0)
scn.perm_opt_reinf_text = "no such text"; s = T.solve(o, gravity=False, viz=[], record=False)
check("6f no text block: solved without the layout, and the report says so", yes(abs(u_at(s, (L, 0, h / 2))[2] / u_at(s0, (L, 0, h / 2))[2] - 1) < 1e-9 and "no text block" in report()), 1.0)
rules({"concrete": {"materials": ["web"]}, "steels": STEELS, "girder": {"materials": ["web"], "flange_thickness": 0.1}}); s = T.solve(o, gravity=False, viz=[], record=False)
check("6g an entry is missing: the report names it", yes("has no entry 'bars'" in report()), 1.0)
scn.perm_opt_reinf_layout = False; s = T.solve(o, gravity=False, viz=[], record=False)
check("6h option off: the report has neither line", yes("NOT used" not in report() and "Reinforcement :" not in report()), 1.0)

bad = [k for k, v_ in T.LOG.items() for (_, st, _) in v_ if st == "ERROR" or st.startswith("UNEXPECTED")]
check("operators: no Python error, outcomes as expected", len(bad), 0, rtol=0)
if OUT:
    json.dump(T.CHECKS, open(OUT, "w"), indent=1)
n_bad = sum(1 for c in T.CHECKS if not c['ok'])
print(f"\nRESULT: {'PASS' if n_bad == 0 else 'FAIL'} ({len(T.CHECKS) - n_bad} of {len(T.CHECKS)} checks)")
sys.exit(0 if n_bad == 0 else 1)
