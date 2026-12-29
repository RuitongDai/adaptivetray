"""Run with python tests/check_fixed_tray.py in the Isaac Sim environment."""

from isaaclab.app import AppLauncher


def check(ctx):
    import xml.etree.ElementTree as ET

    import torch
    from isaaclab.assets import ArticulationCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.utils import configclass
    from isaaclab.utils.math import quat_error_magnitude, subtract_frame_transforms
    from pxr import UsdPhysics

    from adaptivetray.assets.robots.f4 import F4_CFG, F4_FIXED_TRAY_CFG, F4_FIXED_TRAY_URDF
    from adaptivetray.assets.robots.fixed_tray_constraint import get_right_hand_anchor

    @configclass
    class Scene(InteractiveSceneCfg):
        robot: ArticulationCfg = F4_FIXED_TRAY_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=F4_FIXED_TRAY_CFG.spawn.replace(fix_base=True),
        )

    assert F4_CFG.spawn.func != F4_FIXED_TRAY_CFG.spawn.func
    scene = InteractiveScene(Scene(num_envs=2, env_spacing=2.5, replicate_physics=True))
    bot = scene["robot"]
    ctx.reset()
    assert len(bot.joint_names) == 28
    links = ET.parse(F4_FIXED_TRAY_URDF).findall("link")
    masses = {link.get("name"): float(link.find("inertial/mass").get("value")) for link in links}
    actual = bot.root_physx_view.get_masses()
    expected = actual.new_tensor([masses[name] for name in bot.body_names])
    torch.testing.assert_close(actual, expected.expand_as(actual))
    for path in scene.env_prim_paths:
        root = ctx.stage.GetPrimAtPath(f"{path}/Robot")
        joint = UsdPhysics.FixedJoint(root.GetChild("right_tray_closure"))
        tray = root.GetChild("tray_link")
        assert joint.GetExcludeFromArticulationAttr().Get()
        assert joint.GetBody0Rel().GetTargets() == [root.GetChild("right_hand_base_link").GetPath()]
        assert joint.GetBody1Rel().GetTargets() == [tray.GetPath()]
        targets = UsdPhysics.FilteredPairsAPI(tray).GetFilteredPairsRel().GetTargets()
        for side in ("left", "right"):
            for part in ("hand_base", "index_distal", "thumb_touch"):
                assert root.GetChild(f"{side}_{part}_link").GetPath() in targets
        assert root.GetChild("torso_link").GetPath() not in targets

    q = bot.data.default_joint_pos
    tray_id = bot.body_names.index("tray_link")
    palm_id = bot.body_names.index("right_hand_base_link")
    p, r = [q.new_tensor(v).expand(scene.num_envs, -1) for v in get_right_hand_anchor()]
    dt = ctx.get_physics_dt()
    with torch.inference_mode():
        for _ in range(2):
            bot.write_joint_state_to_sim(q, bot.data.default_joint_vel)
            scene.reset()
            bot.set_joint_position_target(q)
            ctx.forward()
            scene.update(dt)
            errors = []
            for step in range(401):
                if step:
                    scene.write_data_to_sim()
                    ctx.step(render=False)
                    scene.update(dt)
                tray = bot.data.body_link_state_w[:, tray_id]
                palm = bot.data.body_link_state_w[:, palm_id]
                pos, rot = subtract_frame_transforms(tray[:, :3], tray[:, 3:7], palm[:, :3], palm[:, 3:7])
                errors.append(torch.stack(((pos - p).norm(dim=-1) * 1000, torch.rad2deg(quat_error_magnitude(rot, r)))))
            mm, degrees = torch.stack(errors).amax(dim=(0, 2)).tolist()
            print(f"Peak grasp errors over 2 s: {mm:.4f} mm, {degrees:.4f} degrees", flush=True)
            print("Final tray pose (xyz, wxyz)", tray[0, :7].tolist(), flush=True)
            assert mm < 1.0 and degrees < 0.5
    print("PASS fixed tray", flush=True)


if __name__ == "__main__":
    import traceback

    app = AppLauncher(headless=True).app
    import isaaclab.sim as sim

    ctx = sim.SimulationContext(sim.SimulationCfg(device="cuda:0", dt=0.005))
    try:
        check(ctx)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        ctx.clear_all_callbacks()
        ctx.clear_instance()
        app.close()
