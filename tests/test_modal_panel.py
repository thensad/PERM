"""PERM: panel 'PERM Modal Analysis' checks (run in Blender):

    blender -b --factory-startup --python-exit-code 1 --python tests/test_modal_panel.py -- --addon perm.py [--site <SciPy site>] [--out report.json]

1. The list of the panel after a modal run; the mode-shape object waits hidden; the model stays the model.
2. Play a mode: the vertices move by amplitude x sin(2 pi t / T) of the computed shape (all three directions, a rotated
   object); colours: attribute of the largest movement, nodes of the material; every setting acts at once; Stop puts the
   scene back; the same after the file was saved and opened again while a mode was shown.
3. Frequency response against an independent direct solution of (K + i w C - w^2 M) u = F with the same modal damping,
   all finite modes included; symmetry (hammer and response exchanged); velocity and displacement from the same curve.
4. Simply supported strip: resonance at midspan against the closed form 1 / (2 zeta M1), M1 = half the mass; half-power
   width = 2 zeta f; per-mode damping.
5. Points from selections, files, peaks, warnings; wrong use ends with a message.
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
TMP = tempfile.mkdtemp(prefix="perm_mpanel_"); scn.perm_results_dir = TMP
OUT = T.opt("--out")
yes = lambda b: 1.0 if b else 0.0
L, b, t, E, rho = 10.0, 1.0, 0.4, 30.0e9, 2500.0


def strip(nx, ny, matrix=None, name="strip"):
    T.clear_scene()
    V, F = T.grid(L, b, nx, ny, y0=-b / 2); o = T.new_mesh(name, V, F)
    if matrix is not None:
        o.matrix_world = matrix; bpy.context.view_layer.update()
    call("perm.add_material", name="concrete", youngs_modulus=E, poissons_ratio=0.0, density=rho)
    call("perm.add_section", name="S", thickness=t)
    scn.perm_section_index = 0; scn.perm_material_index = 0
    select_faces(o, None); call("perm.assign_material_to_faces"); call("perm.assign_section_to_faces"); T.obj_mode()
    call("perm.reset_details")
    s0 = [i for i, p in enumerate(V) if abs(p[0]) < 1e-9]; sL = [i for i, p in enumerate(V) if abs(p[0] - L) < 1e-9]
    select_verts(o, s0); call("perm.assign_bc", group_name="A", bc_type='PINNED'); T.obj_mode()
    select_verts(o, sL); call("perm.assign_bc", group_name="B", bc_type='ROLLER_X'); T.obj_mode()
    scn.perm_mesh_topology = 'QUAD4'; scn["perm_last_source"] = o.name; T.activate(o)
    return o, V


def moved(ob):
    """World positions of the evaluated mesh minus the positions at rest."""
    dg = bpy.context.evaluated_depsgraph_get(); e = ob.evaluated_get(dg); me = e.to_mesh(); n = len(me.vertices)
    a = np.empty(n * 3); me.vertices.foreach_get("co", a); e.to_mesh_clear()
    r = np.empty(n * 3); ob.data.shape_keys.key_blocks[0].data.foreach_get("co", r)
    return (a - r).reshape(n, 3) @ np.array(ob.matrix_world.to_3x3()).T


# ---------------------------------------------------------------- 1. the list
R = Matrix.Translation((3.0, -2.0, 1.5)) @ Matrix.Rotation(math.radians(30), 4, 'Z')
o, V = strip(40, 4, R)
check("1a no mode yet: Play ends with a message", yes(call("perm.mode_play", expect=('CANCELLED',)) is not None), 1.0, rtol=0)
call("perm.mode_step", expect=('CANCELLED',)); call("perm.mode_stop", expect=('CANCELLED',)); call("perm.mode_reload", expect=('CANCELLED',))
scn.perm_modal_case = "p"; scn.perm_modal_n = 10
call("perm.modal")
z = np.load(os.path.join(scn["perm_modal_dir"], "p_modes.npz")); f, P, U = z["f"], z["P"], z["U"]
check("1b list of the panel: one row per mode", len(scn.perm_mode_items), 10, rtol=0)
check("1c frequencies of the list = the computed ones (max rel. difference)", max(abs(it.freq / f[i] - 1) for i, it in enumerate(scn.perm_mode_items)), 0.0, rtol=0, atol=1e-4)
ob = bpy.data.objects["PERM_modes_p"]
check("1d the mode-shape object waits hidden, the model is visible", yes(ob.hide_get() and o.visible_get()), 1.0, rtol=0)
diag = float(np.linalg.norm(P.max(0) - P.min(0)))
check("1e largest movement preset near 2 % of the model size (m)", scn.perm_modal_amp, 0.02 * diag, rtol=0.3)
ob.hide_set(False); bpy.context.view_layer.objects.active = ob
check("1f mode-shape object active: the panel still names the model", yes(perm._perm_resolve_source(bpy.context) is o), 1.0, rtol=0)
ob.hide_set(True); T.activate(o)
scn.perm_mode_items.clear(); call("perm.mode_reload")
check("1g the list is filled again from the results stored in the file", len(scn.perm_mode_items), 10, rtol=0)

# ---------------------------------------------------------------- 2. animation
from scipy.spatial import cKDTree
rest_w = np.array([ob.matrix_world @ v.co for v in ob.data.vertices]); _, nn = cKDTree(P).query(rest_w)
scn.frame_start, scn.frame_end = 5, 77; scn.frame_set(33); scn.sync_mode = 'NONE'; scn.render.fps = 24; scn.render.fps_base = 1.0
before = dict(frame=(scn.frame_start, scn.frame_end, scn.frame_current), sync=scn.sync_mode, vis={x.name: x.visible_get() for x in scn.objects}, act=bpy.context.view_layer.objects.active.name)
scn.perm_modal_amp = 0.25; scn.perm_mode_period = 2.0; scn.perm_mode_index = 0
call("perm.mode_play")
check("2a one cycle = 2 s x 24 frames: frames 1 to 48", yes((scn.frame_start, scn.frame_end) == (1, 48)), 1.0, rtol=0)
check("2b the model is hidden, the moving copy visible", yes(ob.visible_get() and not o.visible_get()), 1.0, rtol=0)
for j in (0, 4):
    scn.perm_mode_index = j                                # as a click in the list while a mode is shown
    u = U[j][nn].astype(float); u = u / np.sqrt((u * u).sum(1).max())
    worst = 0.0
    for fr in (1, 5, 13, 20, 25, 37, 44):
        scn.frame_set(fr); worst = max(worst, float(np.abs(moved(ob) - 0.25 * math.sin(2 * math.pi * (fr - 1) / 48) * u).max()))
    check(f"2c mode {j+1}: movement = 0.25 m x sin(2 pi t/T) x shape, 7 frames, rotated object (max difference, m)", worst, 0.0, rtol=0, atol=2e-6)
sk = ob.data.shape_keys
dr = [d for d in sk.animation_data.drivers]
check("2d one driver, a 'simple expression' (works with scripts switched off)", yes(len(dr) == 1 and dr[0].driver.is_simple_expression and dr[0].driver.is_valid), 1.0, rtol=0)
env = np.empty(len(ob.data.vertices), np.float32); ob.data.attributes["perm_mode_env"].data.foreach_get("value", env)
u4 = U[4][nn]; m4 = np.sqrt((u4 * u4).sum(1))
check("2e colour attribute = movement of each point / the largest (max difference)", float(np.abs(env - m4 / m4.max()).max()), 0.0, rtol=0, atol=1e-5)
nt = ob.material_slots[0].material.node_tree
check("2f material: colour scale ends at the amplitude (m)", nt.nodes["PERM_mode_amp"].inputs[1].default_value, 0.25, rtol=1e-5)
scn.perm_modal_amp = 0.10; scn.perm_mode_period = 1.0; scn.perm_mode_colors = 'STEADY'
scn.frame_set(7)
check("2g settings act at once: 24 frames, 0.10 m at a quarter of the cycle", float(np.sqrt((moved(ob) ** 2).sum(1)).max()) if scn.frame_end == 24 else -1.0, 0.10, rtol=1e-5)
check("2h steady colours switched on in the material", perm._perm_mode_socket(nt.nodes["PERM_mode_steady"].inputs, "Factor_Float").default_value, 1.0, rtol=0)
scn.perm_mode_colors = 'NONE'; check("2i texture only: colour strength 0", nt.nodes["PERM_mode_strength"].inputs[1].default_value, 0.0, rtol=0)
scn.perm_mode_colors = 'MOVE'
scn.perm_mode_index = 9; call("perm.mode_step", step=1); check("2j after the last mode comes the first", scn.perm_mode_index, 0, rtol=0)
call("perm.mode_step", step=-1); check("2k before the first comes the last", scn.perm_mode_index, 9, rtol=0)
call("perm.mode_stop")
after = dict(frame=(scn.frame_start, scn.frame_end, scn.frame_current), sync=scn.sync_mode, vis={x.name: x.visible_get() for x in scn.objects}, act=bpy.context.view_layer.objects.active.name)
check("2l Stop: frames, playback, visibility and active object as before", yes(before == after), 1.0, rtol=0)
scn.frame_set(13); check("2m Stop: no movement left (m)", float(np.abs(moved(ob)).max()), 0.0, rtol=0, atol=0)
scn.frame_set(33)
# saved while a mode is shown, opened again, stopped
call("perm.mode_play"); blend = os.path.join(TMP, "shown.blend"); bpy.ops.wm.save_as_mainfile(filepath=blend); bpy.ops.wm.open_mainfile(filepath=blend)
scn = bpy.context.scene; ob = bpy.data.objects["PERM_modes_p"]; o = bpy.data.objects["strip"]
check("2n file saved while a mode moves: still moving after opening", yes(bool(scn.get("perm_mode_state")) and len(ob.data.shape_keys.animation_data.drivers) == 1), 1.0, rtol=0)
call("perm.mode_stop")
check("2o ... and Stop restores the scene", yes((scn.frame_start, scn.frame_end, scn.frame_current) == (5, 77, 33) and o.visible_get() and not ob.visible_get()), 1.0, rtol=0)
call("perm.mode_play"); scn.perm_modal_n = 4; T.activate(o); call("perm.modal")
check("2p a new modal run while a mode is shown: the animation ends, the scene is restored", yes(not scn.get("perm_mode_state") and scn.frame_end == 77 and o.visible_get()), 1.0, rtol=0)
# perm.modal_show still works after the panel was used
call("perm.mode_play"); scn.perm_modal_mode = 2; scn.perm_modal_amp = 0.2; scn.perm_modal_animate = False; call("perm.modal_show")
kb = bpy.data.objects["PERM_modes_p"].data.shape_keys.key_blocks
check("2q perm.modal_show still sets the chosen key", kb[2].value, 0.2, rtol=1e-6)

# ---------------------------------------------------------------- 3. frequency response against a direct solution
o, V = strip(8, 2, name="small")
s = perm.perm_modal_capture(bpy.context, o); K, M, free, total = perm.perm_modal_matrices(s, log=lambda *a: None)
K, M = K.toarray(), M.toarray(); K = 0.5 * (K + K.T); n = len(K)
import scipy.linalg as sla
mu, X = sla.eigh(M, K); ok = mu > 1e-12 * mu.max(); w = 1.0 / np.sqrt(mu[ok]); X = X[:, ok]
X = X / np.sqrt(np.einsum("ij,ij->j", X, M @ X)); o_ = np.argsort(w); w, X = w[o_], X[:, o_]
rng = np.random.default_rng(3); zeta = rng.uniform(0.005, 0.05, len(w))
C = (M @ X) @ np.diag(2 * zeta * w) @ (M @ X).T
D = s.DOFS_PER_NODE; pos = {d: i for i, d in enumerate(free)}
nd = lambda x, y: int(np.argmin(np.linalg.norm(s.node_coords - np.array([x, y, 0.0]), axis=1)))
i_in, i_out = pos[nd(3.75, -0.5) * D + 2], [pos[nd(6.25, 0.5) * D + 2], pos[nd(5.0, 0.0) * D + 2], pos[nd(3.75, -0.5) * D + 2]]
fr = np.linspace(0.5, 1.5 * w[7] / (2 * np.pi), 60)
Hd = np.zeros((3, len(fr)), complex); F = np.zeros(n); F[i_in] = 1.0
for k, q in enumerate(2 * np.pi * fr):
    Hd[:, k] = -q * q * np.linalg.solve(K + 1j * q * C - q * q * M, F)[i_out]
Hm = perm.perm_frf_compute(w / (2 * np.pi), zeta, X[i_in], X[i_out].T, fr, 'ACC')
check(f"3a accelerance by superposition of all {len(w)} finite modes = direct solution (max difference / largest value)", float(np.abs(Hm - Hd).max() / np.abs(Hd).max()), 0.0, rtol=0, atol=1e-7)
Hr = perm.perm_frf_compute(w / (2 * np.pi), zeta, X[i_out[0]], X[[i_in]].T, fr, 'ACC')
check("3b hammer and response exchanged: same curve (Maxwell-Betti)", float(np.abs(Hr[0] - Hm[0]).max() / np.abs(Hm[0]).max()), 0.0, rtol=0, atol=1e-12)
q = 2 * np.pi * fr
Hv, Hu = (perm.perm_frf_compute(w / (2 * np.pi), zeta, X[i_in], X[i_out].T, fr, k) for k in ('VEL', 'DIS'))
check("3c mobility x i w = accelerance; receptance x -w^2 = accelerance", float(max(np.abs(Hv * 1j * q - Hm).max(), np.abs(-Hu * q * q - Hm).max()) / np.abs(Hm).max()), 0.0, rtol=0, atol=1e-12)
us = np.linalg.solve(K, F)[i_out]
check("3d receptance at 0 Hz = static flexibility K^-1 (max rel. difference)", float(np.abs(perm.perm_frf_compute(w / (2 * np.pi), zeta, X[i_in], X[i_out].T, np.array([0.0]), 'DIS')[:, 0].real / us - 1).max()), 0.0, rtol=0, atol=1e-6)

pk = perm.perm_frf_peaks(np.array([9.0, 9.9, 10.0, 10.1, 11.0]), np.array([0.1, 0.8, 1.0, 0.7, 0.1]), [9.99, 10.4], [0.02, 0.02], [0.0, 1.0], [1.0, 1.0])
check("3e a peak is given to the mode that makes it, not to a nearer one that the hit does not excite", pk[0][2], 2, rtol=0)
pk = perm.perm_frf_peaks(np.array([9.0, 9.9, 10.0, 10.1, 11.0]), np.array([0.1, 0.11, 0.12, 0.11, 0.1]), [2.0, 10.0], [0.02, 0.02], [1.0, 0.01], [1.0, 0.1])
check("3f a small peak on the tail of a strong mode is given to the mode that makes it", pk[0][2], 2, rtol=0)

# ---------------------------------------------------------------- 4. closed form, through the commands of the panel
o, V = strip(100, 8, name="beam")
scn.perm_modal_case = "beam"; scn.perm_modal_n = 14; scn["perm_frf_points"] = ""
call("perm.frf", expect=('CANCELLED',))                    # no hammer point yet
call("perm.modal"); fb = np.load(os.path.join(scn["perm_modal_dir"], "beam_modes.npz"))["f"]
mid = int(np.argmin([math.hypot(p[0] - L / 2, p[1]) for p in V])); q4 = int(np.argmin([math.hypot(p[0] - L / 4, p[1]) for p in V]))
select_verts(o, []); T.obj_mode(); call("perm.frf_point", kind='HIT', expect=('CANCELLED',))
select_verts(o, [mid]); call("perm.frf_point", kind='HIT')
check("4a the command leaves the model in Edit Mode as it was", yes(o.mode == 'EDIT'), 1.0, rtol=0); T.obj_mode()
pt = json.loads(scn["perm_frf_points"])["hit"]
check("4b hammer point = the selected vertex (distance, m)", float(np.linalg.norm(np.array(pt) - np.array(V[mid]))), 0.0, rtol=0, atol=1e-6)
scn.perm_frf_zeta = 1.5; scn.perm_frf_zeta_modes = ""; scn.perm_frf_hi = 0.0; scn.perm_frf_lo = 0.0; scn.perm_frf_quantity = 'ACC'; scn.perm_frf_case = "mid"
call("perm.frf"); sm = json.loads(scn["perm_frf_summary"]); d = scn["perm_frf_dir"]
a = np.genfromtxt(os.path.join(d, "mid_frf.csv"), delimiter=",", skip_header=1); fr, mag = a[:, 0], a[:, 1]
mtot = rho * L * b * t; near = np.abs(fr - fb[0]) < 0.2 * fb[0]; k = np.where(near)[0][int(np.argmax(mag[near]))]
check("4c first resonance at midspan = 1 / (2 zeta M1), M1 = half the mass (m/s2 per N)", mag[k], 1.0 / (2 * 0.015 * mtot / 2), rtol=0.01)
check("4d ... at the first natural frequency (Hz)", fr[k], fb[0], rtol=1e-3)
hp = mag[k] / math.sqrt(2); lo = np.interp(hp, mag[:k + 1][np.argmin(mag[:k + 1]):], fr[:k + 1][np.argmin(mag[:k + 1]):])
seg = slice(k, k + int(np.argmax(mag[k:] < hp)) + 1); up = np.interp(-hp, -mag[seg], fr[seg])
check("4e half-power width = 2 zeta f (Hz)", up - lo, 2 * 0.015 * fb[0], rtol=0.02)
check("4f curve ends at the highest computed mode; the report warns about the modes left out", yes(abs(fr[-1] - fb[-1]) < 1e-3 and "left out" in sm["warning"]), 1.0, rtol=0)
check("4g first peak of the list: at mode 1", yes(sm["peaks"][0][0][2] == 1 and abs(sm["peaks"][0][0][0] - fb[0]) < 0.01), 1.0, rtol=0)
scn.perm_frf_zeta_modes = "1:3.0"; call("perm.frf"); a2 = np.genfromtxt(os.path.join(d, "mid_frf.csv"), delimiter=",", skip_header=1)
check("4h twice the damping of mode 1: half the peak", float(a2[np.abs(a2[:, 0] - fb[0]) < 0.05 * fb[0], 1].max() / mag[k]), 0.5, rtol=0.01)
# ---------------------------------------------------------------- 5. points, files, wrong use
select_verts(o, [q4]); call("perm.frf_point", kind='RESP'); select_verts(o, [mid]); call("perm.frf_point", kind='RESP'); T.obj_mode()
scn.perm_frf_case = "two"; scn.perm_frf_hi = 40.0; scn.perm_frf_zeta_modes = ""; call("perm.frf"); d = scn["perm_frf_dir"]; sm = json.loads(scn["perm_frf_summary"])
h = open(os.path.join(d, "two_frf.csv")).readline().strip().split(",")
check("5a two response points: frequency + 3 columns each", len(h), 7, rtol=0)
import xml.etree.ElementTree as ET
root = ET.parse(os.path.join(d, "two_frf.svg")).getroot(); npl = len(root.findall("{http://www.w3.org/2000/svg}polyline"))
check("5b SVG file is valid XML with two curves", npl, 2, rtol=0)
check("5c report and summary written", yes(all(os.path.isfile(os.path.join(d, "two" + x)) for x in ("_report.txt", "_summary.json"))), 1.0, rtol=0)
perm._PERM_FRF_CACHE.clear(); dd = perm._perm_frf_data(scn)
check("5d curves read back from the files after a restart: 2 x number of frequencies", dd["mag"].shape[0] * 1.0 if dd["mag"].shape[1] == len(dd["fr"]) else -1, 2, rtol=0)
check("5e linear scale: ticks and range without error", yes(perm._perm_frf_axes(dd, False)[3] > dd["mag"].max()), 1.0, rtol=0)
for _ in range(6):
    select_verts(o, [q4]); call("perm.frf_point", kind='RESP')
call("perm.frf_point", kind='RESP', expect=('CANCELLED',)); T.obj_mode()          # a ninth point
call("perm.frf_point", kind='REMOVE'); check("5f remove the last response point", len(json.loads(scn["perm_frf_points"])["resp"]), 7, rtol=0)
scn.perm_frf_zeta_modes = "abc"; call("perm.frf", expect=('CANCELLED',)); scn.perm_frf_zeta_modes = ""
scn.perm_frf_lo = 50.0; call("perm.frf", expect=('CANCELLED',)); scn.perm_frf_lo = 0.0
p = json.loads(scn["perm_frf_points"]); p["hit"] = [99.0, 0.0, 0.0]; scn["perm_frf_points"] = json.dumps(p); call("perm.frf", expect=('CANCELLED',))
call("perm.frf_point", kind='CLEAR'); call("perm.frf", expect=('CANCELLED',))
scn.perm_modal_shapes = False; T.activate(o); call("perm.modal"); call("perm.mode_play", expect=('CANCELLED',)); scn.perm_modal_shapes = True
call("perm.modal_folder", which='MODAL'); call("perm.modal_folder", which='FRF')
perm.unregister(); check("5g the add-on unregisters cleanly", yes(not hasattr(bpy.types.Scene, "perm_mode_items") and not hasattr(bpy.types.Scene, "perm_frf_show")), 1.0, rtol=0)
perm.register(); check("5h ... and registers again", yes(hasattr(bpy.types.Scene, "perm_mode_items")), 1.0, rtol=0)

bad = [k for k, v in T.LOG.items() for (_, st, _) in v if st == "ERROR" or st.startswith("UNEXPECTED")]
check("operators: no Python error, outcomes as expected", len(bad), 0, rtol=0)
if bad:
    print("BAD:", {k: [x for x in T.LOG[k] if x[1] == "ERROR" or x[1].startswith("UNEXPECTED")] for k in set(bad)})
if OUT:
    json.dump(T.CHECKS, open(OUT, "w"), indent=1)
n_bad = sum(1 for c in T.CHECKS if not c['ok'])
print(f"\nRESULT: {'PASS' if n_bad == 0 else 'FAIL'} ({len(T.CHECKS) - n_bad} of {len(T.CHECKS)} checks)")
sys.exit(0 if n_bad == 0 else 1)
