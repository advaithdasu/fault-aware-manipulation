"""Build the sealed 2-pin connector as two USD files.

    python -m study.cell.connector_assets --out assets/connector

Only the plug body and the header with its cavity collide. The seal, latch arm, pins and wires are
visual, and the latch is a force rule in env.py. The plug's origin is on its front face and the
header's is on the cavity floor, so a fully mated plug sits at the header's origin.

Needs manifold3d and trimesh, which aren't project dependencies; the USD files are checked in.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np

MM = 1e-3

# 0.3 mm of clearance a side
CAVITY = (13.0, 9.0, 1.8)          # x, y, corner radius (mm)
PLUG = (12.4, 8.4, 1.5)
SHROUD = (16.6, 12.6, 3.2)
SHROUD_H = 16.0                    # cavity depth
LEAD_IN = 1.2                      # depth of the cavity's chamfer
PLUG_CHAMFER = 0.8
PLUG_MATE_H = 17.0
REAR = (14.0, 10.0, 2.4)
PLUG_H = 40.0

BLACK = (0.035, 0.035, 0.04)
RED = (0.75, 0.07, 0.05)
YELLOW = (0.95, 0.78, 0.08)
HOUSING = (0.16, 0.17, 0.19)
GOLD = (0.85, 0.65, 0.25)
WIRE_RED = (0.8, 0.05, 0.04)
WIRE_BLACK = (0.05, 0.05, 0.05)


def rrect(w, h, r, segs=24):
    from manifold3d import CrossSection, JoinType

    return CrossSection.square((w - 2 * r, h - 2 * r), center=True).offset(r, JoinType.Round, quality=segs)


def prism(sec, z0, z1, scale_top=(1.0, 1.0)):
    from manifold3d import Manifold

    return Manifold.extrude(sec, z1 - z0, scale_top=scale_top).translate((0, 0, z0))


def tapered(dims_bottom, dims_top, z0, z1):
    """A rounded-rect prism that changes size with height (a chamfer)."""
    wb, hb, rb = dims_bottom
    wt, ht, _ = dims_top
    return prism(rrect(wb, hb, rb), z0, z1, scale_top=(wt / wb, ht / hb))


def to_trimesh(m):
    import trimesh

    g = m.to_mesh()
    v = np.asarray(g.vert_properties)[:, :3] * MM
    return trimesh.Trimesh(v, np.asarray(g.tri_verts), process=True)


def header_parts():
    import trimesh

    cw, ch, cr = CAVITY
    base = prism(rrect(SHROUD[0] + 3, SHROUD[1] + 3, 3.5), -3.0, 0.0)
    shroud = prism(rrect(*SHROUD), 0.0, SHROUD_H)
    cavity = prism(rrect(*CAVITY), 0.0, SHROUD_H - LEAD_IN)
    lead_in = tapered(CAVITY, (cw + 1.6, ch + 1.6, cr), SHROUD_H - LEAD_IN - 1e-3, SHROUD_H + 1e-3)
    collision = to_trimesh(base + shroud - cavity - lead_in)

    visuals = [("shroud", collision.copy(), BLACK)]
    housing = to_trimesh(prism(rrect(56.0, 42.0, 4.0), -18.0, -0.2))
    visuals.append(("housing", housing, HOUSING))
    for i, x in enumerate((-3.0, 3.0)):
        pin = trimesh.creation.cylinder(radius=0.6 * MM, height=9.0 * MM, sections=20)
        pin.apply_translation((x * MM, 0, 4.5 * MM))
        visuals.append((f"pin{i}", pin, GOLD))
    ramp = trimesh.creation.box(extents=(6.0 * MM, 0.8 * MM, 2.0 * MM))
    ramp.apply_translation((0, (SHROUD[1] / 2 + 0.4) * MM, 12.0 * MM))
    visuals.append(("latch_ramp", ramp, BLACK))
    for i, (x, y) in enumerate([(-24, -17), (24, -17), (-24, 17), (24, 17)]):
        screw = trimesh.creation.cylinder(radius=1.6 * MM, height=0.8 * MM, sections=20)
        screw.apply_translation((x * MM, y * MM, 0.2 * MM))
        visuals.append((f"screw{i}", screw, (0.7, 0.7, 0.72)))
    return collision, visuals


def _tube(points, radius, sections=12):
    """A wire along a polyline, as overlapping cylinders (visual only)."""
    import trimesh

    parts = []
    for a, b in itertools.pairwise(points):
        parts.append(trimesh.creation.cylinder(radius=radius, segment=np.array([a, b]), sections=sections))
        ball = trimesh.creation.icosphere(subdivisions=1, radius=radius)
        ball.apply_translation(b)
        parts.append(ball)
    return trimesh.util.concatenate(parts)


def plug_parts():
    pw, ph, pr = PLUG
    tip = tapered((pw - 2 * PLUG_CHAMFER, ph - 2 * PLUG_CHAMFER, max(pr - PLUG_CHAMFER, 0.3)), PLUG, 0.0, PLUG_CHAMFER)
    mate = prism(rrect(*PLUG), PLUG_CHAMFER - 1e-3, PLUG_MATE_H)
    rear = prism(rrect(*REAR), PLUG_MATE_H - 1e-3, PLUG_H)
    collision = to_trimesh(tip + mate + rear)

    visuals = []
    face = to_trimesh(tip + prism(rrect(*PLUG), PLUG_CHAMFER - 1e-3, 9.0))
    visuals.append(("terminal_block", face, RED))
    seal = prism(rrect(*PLUG), 9.0 - 1e-3, 14.0)
    for z in (9.3, 11.0, 12.7):
        seal = seal + prism(rrect(pw + 0.4, ph + 0.4, pr + 0.2), z, z + 1.2)
    visuals.append(("seal", to_trimesh(seal), YELLOW))
    body = prism(rrect(*PLUG), 14.0 - 1e-3, PLUG_MATE_H) + prism(rrect(*REAR), PLUG_MATE_H - 1e-3, PLUG_H)
    # latch arm on the +y face
    y_in = SHROUD[1] / 2 + 0.3
    arm = prism(rrect(6.0, 1.0, 0.3), 13.0, 34.0).translate((0, y_in + 0.5, 0))
    bridge = prism(rrect(6.0, y_in + 1.0 - REAR[1] / 2 + 0.4, 0.3), 30.0, 34.0).translate(
        (0, (REAR[1] / 2 - 0.4 + y_in + 1.0) / 2, 0))
    hook = prism(rrect(6.0, 1.4, 0.3), 13.0, 14.2).translate((0, y_in + 0.3, 0))
    visuals.append(("body", to_trimesh(body + arm + bridge + hook), BLACK))
    cap = to_trimesh(prism(rrect(REAR[0] - 3, REAR[1] - 2.5, 1.5), PLUG_H - 1e-3, PLUG_H + 1.5))
    visuals.append(("wire_seal", cap, BLACK))
    # wires bend away along -x, between the gripper fingers
    for name, y, color in (("wire_red", -2.0, WIRE_RED), ("wire_black", 2.0, WIRE_BLACK)):
        pts = [(0.0, y, PLUG_H + 1.0), (0.0, y, PLUG_H + 5.0)]
        for a in np.linspace(0, np.pi / 2, 7)[1:]:
            pts.append((-6.0 * (1 - np.cos(a)), y, PLUG_H + 5.0 + 6.0 * np.sin(a)))
        for s in np.linspace(0, 1, 8)[1:]:
            pts.append((-6.0 - 70.0 * s, y, PLUG_H + 11.0 - 10.0 * s ** 2))
        visuals.append((name, _tube(np.array(pts) * MM, 0.9 * MM), color))
    return collision, visuals


def write_usd(path, root_name, collision, visuals, fixed, mass):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())
    holder = f"/Root/{root_name}"
    body_path = f"{holder}/{root_name}" if fixed else holder
    UsdGeom.Xform.Define(stage, holder)
    body = UsdGeom.Xform.Define(stage, body_path).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdPhysics.MassAPI.Apply(body).CreateMassAttr(mass)
    if fixed:
        joint = UsdPhysics.FixedJoint.Define(stage, f"{holder}/FixedJoint")
        joint.CreateBody1Rel().SetTargets([Sdf.Path(body_path)])
        UsdPhysics.ArticulationRootAPI.Apply(joint.GetPrim())
    else:
        UsdPhysics.ArticulationRootAPI.Apply(body)

    def mesh(prim_path, m, smooth=True):
        import trimesh

        if smooth:
            m = trimesh.graph.smooth_shade(m, angle=np.radians(35))
        g = UsdGeom.Mesh.Define(stage, prim_path)
        g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(m.vertices, dtype=np.float32)))
        g.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(m.faces)))
        g.CreateFaceVertexIndicesAttr(Vt.IntArray(np.asarray(m.faces, dtype=np.int32).ravel().tolist()))
        g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(m.vertex_normals, dtype=np.float32)))
        g.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        g.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        lo, hi = m.bounds
        g.CreateExtentAttr([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
        return g

    col = mesh(f"{body_path}/collision", collision, smooth=False)
    col.CreatePurposeAttr(UsdGeom.Tokens.guide)      # physics only; the visuals below are what renders
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr("sdf")
    # PhysX schemas by name: pxr.PhysxSchema only loads inside Isaac Sim
    p = col.GetPrim()
    for api in ("PhysxCollisionAPI", "PhysxSDFMeshCollisionAPI"):
        p.AddAppliedSchema(api)
    p.CreateAttribute("physxSDFMeshCollision:sdfResolution", Sdf.ValueTypeNames.Int).Set(256)
    p.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.005)
    p.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)

    UsdGeom.Scope.Define(stage, f"{holder}/Looks")
    for name, m, color in visuals:
        mat = UsdShade.Material.Define(stage, f"{holder}/Looks/{name}")
        sh = UsdShade.Shader.Define(stage, f"{holder}/Looks/{name}/shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        metal = name.startswith(("pin", "screw"))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.9 if metal else 0.0)
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35 if metal else 0.55)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        g = mesh(f"{body_path}/visual_{name}", m)
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/connector")
    a = ap.parse_args()
    out = Path(a.out)
    col, vis = header_parts()
    write_usd(out / "header.usd", "header", col, vis, fixed=True, mass=0.05)
    print(f"header: collision {len(col.faces)} faces, watertight {col.is_watertight}, bounds mm {np.round(col.bounds / MM, 2).tolist()}")
    col, vis = plug_parts()
    write_usd(out / "plug.usd", "plug", col, vis, fixed=False, mass=0.019)
    print(f"plug: collision {len(col.faces)} faces, watertight {col.is_watertight}, bounds mm {np.round(col.bounds / MM, 2).tolist()}")


if __name__ == "__main__":
    main()
