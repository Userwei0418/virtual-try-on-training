"""Render a repeatable, clothed multi-identity upper-body source pool with Blender + CC0 MPFB assets."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector
from bl_ext.user_default.mpfb.services.humanservice import HumanService
from bl_ext.user_default.mpfb.services.targetservice import TargetService

SEED = 20261205
ASSET_HOME = "https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html"
POSES = ("neutral", "left_sweep", "right_sweep", "left_cross", "right_cross", "double_cross", "raise")
PALETTE = [(0.07, .28, .58), (.63, .10, .045), (.57, .40, .075), (.12, .49, .22),
           (.22, .09, .36), (.64, .62, .50), (.15, .41, .48), (.68, .15, .32)]


def add_asset(assets, base, kind, name, role):
    files = list((assets / kind / name).glob("*.mhclo"))
    if not files:
        raise FileNotFoundError(f"{kind}/{name}")
    return HumanService.add_mhclo_asset(str(files[0]), base, asset_type=role, material_type="GAMEENGINE")


def point_at(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def orient(bone, direction):
    rotation = bone.matrix.to_quaternion()
    begin = rotation @ Vector((0, 1, 0))
    desired = begin.rotation_difference(Vector(direction).normalized()) @ rotation
    matrix = desired.to_matrix().to_4x4()
    matrix.translation = bone.head
    bone.matrix = matrix
    bpy.context.view_layer.update()


def relative_arms(rig, pose, motion, crossing=1.):
    for limb in ("left", "right"):
        side = "l" if limb == "left" else "r"
        sign = 1 if side == "l" else -1
        upper = rig.pose.bones[f"upperarm_{side}"]
        lower = rig.pose.bones[f"lowerarm_{side}"]
        upper.matrix_basis.identity()
        lower.matrix_basis.identity()
        bpy.context.view_layer.update()
        if pose == "raise":
            orient(upper, (sign * .67, -.1, -.48 + .6 * motion))
            orient(lower, (sign * .33, -.32, .88))
        elif pose in (f"{limb}_cross", "double_cross"):
            upper_down = Vector((sign * .28, -.06, -.96))
            upper_cross = Vector((sign * .26, -.42, -.7 + .26 * motion))
            lower_down = Vector((sign * .06, -.14, -.98))
            lower_cross = Vector((-sign * .88, -.39 if side == "l" else -.20, .31 + .36 * motion))
            orient(upper, upper_down.lerp(upper_cross, crossing))
            orient(lower, lower_down.lerp(lower_cross, crossing))
        else:
            orient(upper, (sign * (.28 + .1 * motion), -.06, -.96))
            orient(lower, (sign * .06, -.14, -.98))


def light(name, xyz, energy, tint, target):
    bpy.ops.object.light_add(type="AREA", location=xyz)
    obj = bpy.context.object
    obj.name = name
    obj.data.energy = energy
    obj.data.color = tint
    obj.data.shape = "DISK"
    obj.data.size = 2.0
    point_at(obj, target)
    return obj


def tint_clothes(clothes, tint, striped):
    for material in clothes.data.materials:
        tree = material.node_tree
        shader = next((node for node in tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
        if shader is None:
            continue
        color = shader.inputs["Base Color"]
        old = color.links[0].from_socket if color.is_linked else None
        mix = tree.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = .65
        mix.inputs[1].default_value = (*tint, 1)
        mix.inputs[2].default_value = (1, 1, 1, 1)
        if old:
            tree.links.new(old, mix.inputs[2])
        tree.links.new(mix.outputs[0], color)
        if striped:
            texture = tree.nodes.new("ShaderNodeTexWave")
            texture.bands_direction = "Z"
            texture.inputs["Scale"].default_value = 2.3
            accent = tree.nodes.new("ShaderNodeMixRGB")
            tree.links.new(texture.outputs["Fac"], accent.inputs[0])
            accent.inputs[2].default_value = (.34, .37, .42, 1)
            tree.links.new(mix.outputs[0], accent.inputs[1])
            tree.links.new(accent.outputs[0], color)


def setup_scene(assets, actor, rng):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    macro = TargetService.get_default_macro_info_dict()
    archetypes = ("african", "asian", "caucasian")
    tone = archetypes[(actor // 2) % 3]
    macro["race"] = {name: (.90 if name == tone else .05) for name in archetypes}
    female = actor % 2 == 0
    style = "female" if female else "male"
    macro.update(gender=rng.uniform(.04, .24) if female else rng.uniform(.77, .96),
                 age=rng.uniform(.39, .73), muscle=rng.uniform(.32, .78),
                 weight=rng.uniform(.28, .78), height=rng.uniform(.29, .71))
    base = HumanService.create_human(macro_detail_dict=macro)
    skin = next((assets / "skins").rglob(f"young_{tone}_{style}.mhmat"))
    HumanService.set_character_skin(str(skin), base, skin_type="GAMEENGINE")
    rig = HumanService.add_builtin_rig(base, "game_engine")
    for kind, item, role in [
        ("eyes", "low-poly", "Eyes"), ("eyebrows", "eyebrow001", "Eyebrows"),
        ("hair", (["ponytail01", "afro01", "short03", "short02"] if female
                  else ["short01", "short02", "short03", "short04"])[(actor // 2) % 4], "Hair")
    ]:
        add_asset(assets, base, kind, item, role)
    outfits = (["female_casualsuit01", "female_casualsuit02", "female_sportsuit01", "female_elegantsuit01"]
               if female else ["male_casualsuit01", "male_casualsuit03", "male_casualsuit04", "male_casualsuit06"])
    outfit = outfits[(actor // 2) % len(outfits)]
    clothes = add_asset(assets, base, "clothes", outfit, "Clothes")
    tint_clothes(clothes, PALETTE[actor % len(PALETTE)], actor % 7 == 4)
    height = (rig.matrix_world @ rig.pose.bones["head"].tail).z
    chest = (rig.matrix_world @ rig.pose.bones["spine_03"].head).z
    if not .9 < height < 2.3:
        raise RuntimeError(f"Unexpected human height: {height}")

    scene.world.color = (.17, .18, .19)
    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, .92, height * .7), rotation=(math.pi / 2, 0, 0))
    wall = bpy.context.object
    surface = bpy.data.materials.new("Matte wall")
    surface.diffuse_color = (*rng.choice([(.27,.25,.22),(.25,.29,.30),(.34,.34,.31),(.20,.23,.28)]), 1)
    wall.data.materials.append(surface)
    light("Softbox", (-1.5,-2.0,height+1), 330, (1,.89,.79), (0,0,chest))
    light("Fill", (1.5,-1.5,height+.15), 115, (.78,.89,1), (0,0,chest))
    distance = 1.27 + rng.uniform(-.08, .10)
    bpy.ops.object.camera_add(location=(0, -distance, height - .13))
    camera = bpy.context.object
    center_z = height - .54
    point_at(camera, (0, 0, center_z))
    camera.data.type = "PERSP"
    camera.data.lens = 32
    camera.data.sensor_fit = "VERTICAL"
    camera.data.sensor_height = 36
    scene.camera = camera
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 48
    scene.render.resolution_x, scene.render.resolution_y = 576, 864
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 94
    return scene, rig, outfit, height


def render(args):
    source = args.output / "source_pool.jsonl"
    args.output.mkdir(parents=True, exist_ok=True)
    completed = {json.loads(line)["sample_id"] for line in source.read_text().splitlines()} if source.exists() else set()
    for actor in range(args.first, args.first + args.actors):
        if args.frames < 1:
            continue
        rng = random.Random(SEED + actor)
        scene, rig, outfit, height = setup_scene(args.assets, actor, rng)
        temporal = actor >= 100
        split = "temporal_test" if temporal else "val" if actor % 10 == 9 else "train"
        for index in range(args.frames):
            sample = f"persp_{actor:03d}_{index:03d}"
            path = args.output / f"{sample}.jpg"
            if sample in completed and path.is_file():
                continue
            sweep = index / max(args.frames - 1, 1)
            pose = POSES[index % len(POSES)]
            yaw = 45 * math.sin(2 * math.pi * sweep)
            motion = rng.uniform(.1, .9)
            crossing = 1.
            if temporal:
                pose = "left_cross"
                keyframes = (0., -42., 0., 42., 12.)
                position = min(sweep * 4, 3.99999)
                segment = int(position)
                blend = position - segment
                blend = blend * blend * (3 - 2 * blend)
                yaw = keyframes[segment] * (1 - blend) + keyframes[segment+1] * blend
                motion = min(1, max(0, (sweep - .61) / .31))
                crossing = motion * motion * (3 - 2 * motion)
            rig.rotation_euler.z = math.radians(yaw)
            relative_arms(rig, pose, motion, crossing)
            camera = scene.camera
            camera.data.shift_x = .018 * math.sin(sweep * 6) if temporal else rng.uniform(-.047,.047)
            camera.data.shift_y = .016 * math.cos(sweep * 5) if temporal else rng.uniform(-.038,.038)
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            row = {"sample_id": sample, "file": path.name, "identity": f"mpfb_{actor:03d}",
                   "source": ASSET_HOME, "license": "CC0-1.0", "split": split, "seed": SEED + actor,
                   "source_kind": "perspective_cg", "camera_projection": "PERSP", "lens_mm": 32,
                   "yaw_degrees": yaw, "pose_family": pose, "outfit": outfit, "height_m": height}
            with source.open("a") as stream:
                stream.write(json.dumps(row) + "\n")


parser = argparse.ArgumentParser()
parser.add_argument("--assets", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--first", type=int, default=0)
parser.add_argument("--actors", type=int, default=20)
parser.add_argument("--frames", type=int, default=34)
render(parser.parse_args(sys.argv[sys.argv.index("--") + 1:]))
