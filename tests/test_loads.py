"""PERM: load presets (5c) checks (run in Blender):

    blender -b --factory-startup --python-exit-code 1 --python tests/test_loads.py -- --addon perm.py [--site <SciPy site>] [--out report.json]

1. Pedestrian load on a simply supported strip (10 x 2 m): total = pressure x area for the whole surface, half for
   each half pattern (also when the dividing line runs through the middle of a row of faces); the loaded side is the
   right one; the static solve carries that total to the supports; midspan deflection against beam theory.
2. Two-axle truck: total = truck weight; the resultant lies where statics puts it (position for the largest moment);
   each axle carries its share; a tire patch that reaches beyond the surface is cut and keeps its load; a wheel off
   the surface is refused; deflection at midspan against beam theory with the four wheels as two axle loads.
3. 'Replace' on and off; 'Fill in H5'.
4. 'Select walking surface' on a model with a soffit plate under the deck and steel faces above it; clear width.
5. The same on a rotated and moved object.
"""
import os, sys, math, json, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bpy
from mathutils import Matrix
import perm_testlib as T
from perm_testlib import call, select_verts, select_faces, check

perm = T.load_addon()
scn = bpy.context.scene
scn.perm_results_dir = tempfile.mkdtemp(prefix="perm_loads_")
OUT = T.opt("--out")
PSF, KIP = 47.880259, 4448.2216
L, b, t, E, rho = 10.0, 2.0, 0.4, 30.0e9, 2500.0
A_, I_ = b * t, b * t ** 3 / 12.0; G = E / 2.0; kap = 5.0 / 6.0


def strip(name, nx, ny, world=None):
    V, F = T.grid(L, b, nx, ny, y0=-b / 2)
    T.clear_scene()
    o = T.new_mesh(name, V, F)
    if world is not None:
        o.matrix_world = world; bpy.context.view_layer.update()
    call("perm.add_material", name="concrete", youngs_modulus=E, poissons_ratio=0.0, density=rho)
    call("perm.add_section", name="S", thickness=t)
    scn.perm_section_index = 0; scn.perm_material_index = 0
    select_faces(o, None); call("perm.assign_material_to_faces"); call("perm.assign_section_to_faces"); T.obj_mode()
    call("perm.reset_details")
    select_verts(o, [i for i, p in enumerate(V) if abs(p[0]) < 1e-9]); call("perm.assign_bc", group_name="A", bc_type='PINNED'); T.obj_mode()
    select_verts(o, [i for i, p in enumerate(V) if abs(p[0] - L) < 1e-9]); call("perm.assign_bc", group_name="B", bc_type='ROLLER_X'); T.obj_mode()
    scn.perm_mesh_topology = 'QUAD4'; scn.perm_apply_gravity = False
    return o, V, F


def loads(o):
    """(face indices, load vectors, face centres (object frame), areas) of the surface load attribute."""
    T.obj_mode()
    Q = perm._perm_read_face_vectors(o.data, perm.PERM_SURFLOAD_ATTR)
    cen = np.array([p.center[:] for p in o.data.polygons]); ar = np.array([p.area for p in o.data.polygons])
    return Q, cen, ar


def defl_point(P, a, x):
    """Simple beam, point load P at a: deflection at x (bending + shear)."""
    bb = L - a
    if x > a:
        a, bb, x = bb, a, L - x
    return P * bb * x * (L * L - bb * bb - x * x) / (6 * E * I_ * L) + P * bb * x / (L * kap * G * A_)


# ---------------------------------------------------------------- 1. pedestrian load
o, V, F = strip("strip", 40, 8)
q = 90 * PSF
scn.perm_lp_psf = 90.0; scn.perm_lp_replace = True; scn.perm_lp_clear = 0.0
select_faces(o, None)
scn.perm_lp_pattern = 'FULL'; call("perm.load_pedestrian")
Q, cen, ar = loads(o)
check("1a whole surface: total = 90 psf x area (N)", -(Q[:, 2] * ar).sum(), q * L * b, rtol=1e-6)
check("1b whole surface: every face carries 4309.2 Pa down, nothing sideways", float(np.abs(Q - np.array([0, 0, -q])).max()), 0.0, rtol=0, atol=1e-2)
s = T.solve(o, gravity=False)
check("1c static solve: sum of the reactions = the load (N)", float(np.asarray(s.results.reaction_total)[2]), q * L * b, rtol=1e-6)
mid = np.abs(s.node_coords[:, 0] - L / 2) < 1e-6
w = -float(s.results.displacements[mid, 2].mean())
check("1d midspan deflection vs beam theory with shear (m)", w, 5 * q * b * L ** 4 / (384 * E * I_) + q * b * L * L / (8 * kap * G * A_), rtol=0.01)
for pat, side, coord, sign in (('WIDTH_A', "+y", 1, 1), ('WIDTH_B', "-y", 1, -1), ('SPAN_A', "first half", 0, -1), ('SPAN_B', "second half", 0, 1)):
    select_faces(o, None); scn.perm_lp_pattern = pat; call("perm.load_pedestrian")
    Q, cen, ar = loads(o)
    check(f"1e {pat}: total = half (N)", -(Q[:, 2] * ar).sum(), 0.5 * q * L * b, rtol=1e-6)
    c0 = (cen[:, coord] - (L / 2 if coord == 0 else 0.0)) * sign
    check(f"1f {pat}: only the {side} side is loaded (load on the other side, N)", -(Q[c0 < 0, 2] * ar[c0 < 0]).sum(), 0.0, rtol=0, atol=1e-6)
# the dividing line through the middle of a row of faces (5 faces across, 41 along)
o, V, F = strip("odd", 41, 5)
for pat in ('WIDTH_A', 'SPAN_B'):
    select_faces(o, None); scn.perm_lp_pattern = pat; call("perm.load_pedestrian")
    Q, cen, ar = loads(o)
    check(f"1g {pat}, line through a row of faces: total = half (N)", -(Q[:, 2] * ar).sum(), 0.5 * q * L * b, rtol=1e-6)
    cx = -(Q[:, 2] * ar * cen[:, 0]).sum() / -(Q[:, 2] * ar).sum(); cy = -(Q[:, 2] * ar * cen[:, 1]).sum() / -(Q[:, 2] * ar).sum()
    # the cut faces carry half the pressure over their whole area: the resultant sits at the face centre, not at the
    # centre of its loaded half, so the centroid is off by 1/10 of a face at most
    if pat == 'WIDTH_A':
        check("1h WIDTH_A: resultant across (m), exact value b/4", cy, b / 4, rtol=0, atol=0.021)
    else:
        check("1h SPAN_B: resultant along (m), exact value 3L/4", cx, 0.75 * L, rtol=0, atol=0.007)
# part of the surface selected: the load goes on the selection only
o, V, F = strip("strip", 40, 8)
part = [p.index for p in o.data.polygons if abs(p.center[1]) < 0.5]
select_faces(o, part); scn.perm_lp_pattern = 'FULL'; call("perm.load_pedestrian")
Q, cen, ar = loads(o)
check("1i selection 1 m wide: total = 90 psf x 10 m2 (N)", -(Q[:, 2] * ar).sum(), q * L * 1.0, rtol=1e-6)
T.obj_mode(); T.activate(o); T.edit(o, 'FACE'); bpy.ops.mesh.select_all(action='DESELECT'); T.obj_mode(); T.activate(o)
call("perm.load_pedestrian", expect=('CANCELLED',))

# ---------------------------------------------------------------- 2. truck
o, V, F = strip("strip", 80, 16)
select_faces(o, None)
call("perm.truck_h", tons=5.0)
W = 10 * KIP; sp_ = 14 * 0.3048; gauge = 6 * 0.3048
check("2a 'Fill in H5': weight (kN)", scn.perm_lp_truck_w, W / 1e3, rtol=1e-6)
scn.perm_lp_truck_auto = True; scn.perm_lp_truck_side = 0.0; scn.perm_lp_truck_flip = False
call("perm.load_truck")
Q, cen, ar = loads(o)
Fz = -(Q[:, 2] * ar)
check("2b truck: total = 10 kips (N)", Fz.sum(), W, rtol=1e-6)
s_r = L / 2 - 0.5 * 0.2 * sp_; s_f = s_r + sp_
rear = np.abs(cen[:, 0] - s_r) < 1.0; front = np.abs(cen[:, 0] - s_f) < 1.0
check("2c rear axle = 8 kips (N)", Fz[rear].sum(), 0.8 * W, rtol=1e-6)
check("2d front axle = 2 kips (N)", Fz[front].sum(), 0.2 * W, rtol=1e-6)
check("2e nothing outside the two axles (N)", Fz[~(rear | front)].sum(), 0.0, rtol=0, atol=1e-9)
check("2f rear axle position along (m): midspan halfway between it and the resultant", (Fz[rear] * cen[rear, 0]).sum() / Fz[rear].sum(), s_r, rtol=0, atol=0.01)
check("2g front axle position along (m)", (Fz[front] * cen[front, 0]).sum() / Fz[front].sum(), s_f, rtol=0, atol=0.01)
for nm, m_, yw in (("left rear", rear & (cen[:, 1] < 0), -gauge / 2), ("right rear", rear & (cen[:, 1] > 0), gauge / 2)):
    check(f"2h {nm} wheel = 4 kips (N)", Fz[m_].sum(), 0.4 * W, rtol=1e-6)
    # the 20 in patch reaches from 0.660 to 1.168 m; the surface ends at 1.0 m, so the patch is cut there
    check(f"2i {nm} wheel position across (m): centre of the patch cut at the edge", (Fz[m_] * cen[m_, 1]).sum() / Fz[m_].sum(),
          math.copysign(0.5 * (gauge / 2 - 0.254 + 1.0), yw), rtol=0, atol=0.01)
    ext = cen[m_ & (Fz > 0)]
    check(f"2j {nm} tire patch: loaded faces within 10 x 20 in + one face (m)", max(np.ptp(ext[:, 0]) - 0.254, np.ptp(ext[:, 1]) - 0.508), 0.0, rtol=0, atol=0.126)
s = T.solve(o, gravity=False)
check("2k static solve: sum of the reactions = truck weight (N)", float(np.asarray(s.results.reaction_total)[2]), W, rtol=1e-6)
mid = np.abs(s.node_coords[:, 0] - L / 2) < 1e-6
w = -float(s.results.displacements[mid, 2].mean())
check("2l midspan deflection (mean across the width) vs beam theory, two axle loads (m)", w, defl_point(0.8 * W, s_r, L / 2) + defl_point(0.2 * W, s_f, L / 2), rtol=0.02)
# turned round, placed by hand, off to one side
select_faces(o, None); scn.perm_lp_truck_flip = True; call("perm.load_truck")
Q, cen, ar = loads(o); Fz = -(Q[:, 2] * ar)
check("2m turned round: resultant mirrored about midspan (m)", (Fz * cen[:, 0]).sum() / Fz.sum(), L / 2 - 0.5 * 0.2 * sp_, rtol=0, atol=0.01)
select_faces(o, None); scn.perm_lp_truck_flip = False; scn.perm_lp_truck_auto = False; scn.perm_lp_truck_pos = -2.0; scn.perm_lp_truck_side = 0.0
call("perm.load_truck")
Q, cen, ar = loads(o); Fz = -(Q[:, 2] * ar)
check("2n by hand, rear axle 2 m before the middle: resultant (m)", (Fz * cen[:, 0]).sum() / Fz.sum(), L / 2 - 2.0 + 0.2 * sp_, rtol=0, atol=0.01)
# truck 0.2 m off the centreline: the outer tire patch would reach to 1.37 m, the surface ends at 1.0 m
select_faces(o, None); scn.perm_lp_truck_side = 0.2; call("perm.load_truck")
Q, cen, ar = loads(o); Fz = -(Q[:, 2] * ar)
check("2o tire patch cut at the edge of the surface: total still 10 kips (N)", Fz.sum(), W, rtol=1e-6)
check("2p ... and the wheel on that side still carries 4 kips (N)", Fz[rear_ := (np.abs(cen[:, 0] - (L / 2 - 2.0)) < 1.0) & (cen[:, 1] > 0.3)].sum(), 0.4 * W, rtol=1e-6)
select_faces(o, None); scn.perm_lp_truck_side = 3.0
call("perm.load_truck", expect=('CANCELLED',))
scn.perm_lp_truck_side = 0.0; scn.perm_lp_truck_auto = True

# ---------------------------------------------------------------- 3. replace on / off
select_faces(o, None); scn.perm_lp_pattern = 'FULL'; scn.perm_lp_replace = True; call("perm.load_pedestrian")
select_faces(o, None); scn.perm_lp_replace = False; call("perm.load_truck")
Q, cen, ar = loads(o)
check("3a replace off: truck added to the pedestrian load (N)", -(Q[:, 2] * ar).sum(), q * L * b + W, rtol=1e-6)
info = o["perm_surface_load_info"]
check("3b total shown in 5b (N)", -float(info[3]), q * L * b + W, rtol=1e-6)
select_faces(o, None); scn.perm_lp_replace = True; call("perm.load_truck")
Q, cen, ar = loads(o)
check("3c replace on: the truck alone (N)", -(Q[:, 2] * ar).sum(), W, rtol=1e-6)

# ---------------------------------------------------------------- 4. select walking surface
nx, ny = 40, 8
Vt, Ft = T.grid(L, b, nx, ny, y0=-b / 2, z=1.0)                       # deck top
Vs, Fs = T.grid(L, 0.5, nx, 2, y0=-0.25, z=0.4, off=len(Vt))          # soffit plate under it
Vw, Fw = [], []                                                         # vertical web between them
base = len(Vt) + len(Vs)
for i in range(nx + 1):
    Vw += [(L * i / nx, 0.0, 0.4 + 1e-4), (L * i / nx, 0.0, 1.0 - 1e-4)]
for i in range(nx):
    Fw.append((base + 2 * i, base + 2 * i + 2, base + 2 * i + 3, base + 2 * i + 1))
Vr, Fr = T.grid(L, 0.1, nx, 1, y0=0.9, z=2.0, off=base + len(Vw))     # steel rail top above the deck edge
T.clear_scene()
o = T.new_mesh("deck", Vt + Vs + Vw + Vr, Ft + Fs + Fw + Fr)
call("perm.add_material", name="concrete", youngs_modulus=E, poissons_ratio=0.2, density=rho)
call("perm.add_material", name="steel", youngs_modulus=200e9, poissons_ratio=0.3, density=7850.0)
call("perm.add_section", name="S", thickness=0.2)
scn.perm_section_index = 0
n_t, n_s, n_w = len(Ft), len(Fs), len(Fw)
scn.perm_material_index = 0; select_faces(o, list(range(n_t + n_s + n_w))); call("perm.assign_material_to_faces"); call("perm.assign_section_to_faces"); T.obj_mode()
scn.perm_material_index = 1; select_faces(o, list(range(n_t + n_s + n_w, n_t + n_s + n_w + len(Fr)))); call("perm.assign_material_to_faces"); call("perm.assign_section_to_faces"); T.obj_mode()
T.activate(o); scn.perm_lp_clear = 0.0
call("perm.walk_select"); T.obj_mode()
sel = sorted(p.index for p in o.data.polygons if p.select)
under_rail = sorted(p.index for p in o.data.polygons if p.index < n_t)
check("4a walking surface = the deck top faces only: wrongly selected faces", len(set(sel) - set(range(n_t))), 0, rtol=0)
check("4b ... soffit plate, web and steel rail are left out; deck top faces missed", len(set(range(n_t)) - set(sel)), 0, rtol=0)
T.activate(o); scn.perm_lp_clear = 1.0
call("perm.walk_select"); T.obj_mode()
sel = [p for p in o.data.polygons if p.select]
check("4c clear width 1.0 m: selected area (m2)", sum(p.area for p in sel), L * 1.0, rtol=1e-6)
check("4d clear width 1.0 m: all within 0.5 m of the centreline", max(abs(p.center[1]) for p in sel), 0.375, rtol=1e-6)
T.activate(o); T.edit(o, 'FACE'); scn.perm_lp_pattern = 'FULL'; scn.perm_lp_replace = True
call("perm.load_pedestrian")
Q, cen, ar = loads(o)
check("4e pedestrian load on that selection (N)", -(Q[:, 2] * ar).sum(), q * L * 1.0, rtol=1e-6)

# ---------------------------------------------------------------- 5. rotated and moved object
Mw = Matrix.Translation((3.0, -2.0, 1.5)) @ Matrix.Rotation(math.radians(30.0), 4, 'Z')
o, V, F = strip("turned", 80, 16, world=Mw)
select_faces(o, None); scn.perm_lp_clear = 0.0; scn.perm_lp_pattern = 'SPAN_A'; call("perm.load_pedestrian")
Q, cen, ar = loads(o)
check("5a rotated object, half length: total (N)", -(Q[:, 2] * ar).sum(), 0.5 * q * L * b, rtol=1e-6)
check("5b rotated object: the load is vertical (largest horizontal component, Pa)", float(np.abs(Q[:, :2]).max()), 0.0, rtol=0, atol=1e-6)
side = cen[:, 0] < L / 2
check("5c rotated object: one half of the length only (share on one side)", max(-(Q[side, 2] * ar[side]).sum(), -(Q[~side, 2] * ar[~side]).sum()) / (0.5 * q * L * b), 1.0, rtol=1e-6)
select_faces(o, None); scn.perm_lp_truck_auto = True; call("perm.load_truck")
Q, cen, ar = loads(o); Fz = -(Q[:, 2] * ar)
check("5d rotated object, truck: total (N)", Fz.sum(), W, rtol=1e-6)
check("5e rotated object, truck: resultant is 0.1 x axle spacing from midspan (m)", abs((Fz * cen[:, 0]).sum() / Fz.sum() - L / 2), 0.1 * sp_, rtol=0, atol=0.01)
check("5f rotated object, truck: resultant on the centreline (m)", (Fz * cen[:, 1]).sum() / Fz.sum(), 0.0, rtol=0, atol=0.005)
s = T.solve(o, gravity=False)
check("5g rotated object: reactions = truck weight (N)", float(np.asarray(s.results.reaction_total)[2]), W, rtol=1e-6)

bad = [k for k, v in T.LOG.items() for (_, st, _) in v if st == "ERROR" or st.startswith("UNEXPECTED")]
check("operators: no Python error, outcomes as expected", len(bad), 0, rtol=0)
if OUT:
    json.dump(T.CHECKS, open(OUT, "w"), indent=1)
n_bad = sum(1 for c in T.CHECKS if not c['ok'])
print(f"\nRESULT: {'PASS' if n_bad == 0 else 'FAIL'} ({len(T.CHECKS) - n_bad} of {len(T.CHECKS)} checks)")
sys.exit(0 if n_bad == 0 else 1)
