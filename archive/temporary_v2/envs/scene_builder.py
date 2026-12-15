"""Compose both source robot models and a free payload into a portable MJCF scene."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
G1_SOURCE = (ROOT.parent / "external/GR00T-WholeBodyControl/decoupled_wbc/control"
             / "robot_model/model_data/g1/scene_29dof_activated3dex.xml")
GO2_SOURCE = ROOT / "assets/go2/xmls/scene_go2.xml"
SCENE = ROOT / "assets/scene_coop.xml"
DECK_TIME_CONSTANT = 0.08721363815366788
DECK_DAMPING_RATIO = 1.2029873795160184
DECK_CONTACT_MARGIN = 0.03517347985284895


def attach_robot(world, path, root_name, prefix, position):
    robot = mj.MjSpec.from_file(str(path))
    # Resolve from the source XML (including its compiler meshdir) before attachment.
    for mesh in robot.meshes:
        mesh.file = str((path.parent / robot.meshdir / mesh.file).resolve())
    robot.meshdir = ""
    # Skyboxes belong to the source worlds, not to the attached robots.
    for texture in list(robot.textures):
        if texture.type == mj.mjtTexture.mjTEXTURE_SKYBOX:
            robot.delete(texture)
    for key in list(robot.keys):
        robot.delete(key)
    root = robot.body(root_name)
    root.pos = position
    for joint in root.joints:
        if joint.type == mj.mjtJoint.mjJNT_FREE and not joint.name:
            joint.name = "floating_base_joint"
    return world.worldbody.add_frame().attach_body(root, prefix, "")


def home_pose(model):
    pose = model.qpos0.copy()
    for side in ("left", "right"):
        for joint, angle in (("hip_pitch", -0.1), ("knee", 0.3), ("ankle_pitch", -0.2)):
            pose[model.joint(f"g1_{side}_{joint}_joint").qposadr] = angle
    for leg in ("FL", "FR", "RL", "RR"):
        angles = (-0.1 if leg.endswith("L") else 0.1, 0.9, -1.8)
        for joint, angle in zip(("hip", "thigh", "calf"), angles, strict=True):
            pose[model.joint(f"go2_{leg}_{joint}_joint").qposadr] = angle
    return pose


def build_scene(output=SCENE):
    world = mj.MjSpec.from_string("""
    <mujoco model="cooperative_transport">
      <compiler angle="radian"/>
      <option timestep="0.005" integrator="implicitfast" gravity="0 0 -9.81"
              cone="elliptic" impratio="100"/>
      <statistic center="0.5 0 0.6" extent="2.2"/>
      <worldbody>
        <light pos="0 0 3" dir="0 0 -1" directional="true"/>
        <geom name="floor" type="plane" size="4 4 0.05" rgba=".30 .33 .35 1" friction="1 .005 .0001"/>
      </worldbody>
    </mujoco>""")
    world.copy_during_attach = True
    attach_robot(world, G1_SOURCE, "pelvis", "g1_", [0, 0, 0.79])
    trunk = attach_robot(world, GO2_SOURCE, "base_link", "go2_", [1.1, -0.35, 0.35])
    # The source calls the trunk base_link. A welded child gives the fixture its own inertia.
    # Saddle-local X runs along trunk-local +Y after the quarter turn.
    saddle = trunk.add_body(name="go2_saddle", pos=[0, 0, 0.057],
                            quat=[np.sqrt(0.5), 0, 0, np.sqrt(0.5)])
    rubber = dict(type=mj.mjtGeom.mjGEOM_BOX, friction=[1.4, 0.015, 0.005],
                  condim=4, rgba=[0.16, 0.37, 0.4, 1])
    saddle.add_geom(name="go2_saddle_deck", pos=[0, 0, 0.008],
                    size=[0.16, 0.075, 0.008], mass=0.16, priority=1,
                    solref=[DECK_TIME_CONSTANT, DECK_DAMPING_RATIO],
                    margin=DECK_CONTACT_MARGIN, **rubber)
    for side, y in (("left", 0.069), ("right", -0.069)):
        saddle.add_geom(name=f"go2_saddle_rail_{side}", pos=[0, y, 0.034],
                        size=[0.16, 0.006, 0.018], mass=0.02, **rubber)

    pedestal = world.worldbody.add_body(name="pedestal", pos=[0.45, 0, 0.255])
    pedestal.add_geom(name="pedestal_top", type=mj.mjtGeom.mjGEOM_BOX, size=[0.08, 0.16, 0.255],
                      condim=4, friction=[1.2, 0.01, 0.005], rgba=[0.40, 0.41, 0.46, 1])
    # The local long axis runs across the staging area, leaving both robot spawns clear.
    payload = world.worldbody.add_body(name="payload", pos=[0.45, 0, 0.55],
                                       quat=[np.sqrt(0.5), 0, 0, np.sqrt(0.5)])
    payload.add_freejoint(name="payload_free")
    payload.add_geom(name="payload_box", type=mj.mjtGeom.mjGEOM_BOX, size=[0.55, 0.04, 0.04],
                     mass=1.5, friction=[1.2, 0.01, 0.005], condim=4, rgba=[0.9, 0.52, 0.15, 1])
    for side in ("left", "right"):
        world.add_equality(name=f"grasp_{side}_weld", type=mj.mjtEq.mjEQ_WELD,
                           objtype=mj.mjtObj.mjOBJ_BODY,
                           name1=f"g1_{side}_wrist_yaw_link", name2="payload",
                           active=False, solref=[0.023, 1], solimp=[0.85, 0.95, 0.015, 0.5, 2],
                           data=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.45, 0])
    world.add_key(name="home", qpos=home_pose(world.compile()))
    xml = ET.fromstring(world.to_xml())
    # Preserve the tuned contact values through MuJoCo's six-digit XML export.
    deck = xml.find(".//geom[@name='go2_saddle_deck']")
    deck.set("solref", f"{DECK_TIME_CONSTANT!r} {DECK_DAMPING_RATIO!r}")
    deck.set("margin", repr(DECK_CONTACT_MARGIN))
    for mesh in xml.findall("./asset/mesh"):
        mesh.set("file", os.path.relpath(mesh.attrib["file"], output.parent))
    # Validate the serialized scene in its final directory before replacing an earlier build.
    with NamedTemporaryFile(dir=output.parent, suffix=".xml", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        ET.ElementTree(xml).write(staged, encoding="utf-8")
        mj.MjModel.from_xml_path(str(staged))
        staged.chmod(0o644)
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    return output


if __name__ == "__main__":
    print(build_scene())
