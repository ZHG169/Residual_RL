"""Block insertion environment (Johannink et al., ICRA 2019, Sec. IV-A).

Observation (paper: "end effector position, the end effector forces and torques
in relation to the x-, y- and z-axes, all block positions, and the goal position"):
    ee_pos(3) | ee_force(3) | ee_torque(3) | held_block(3) | left_block(3) | right_block(3) | goal(3)
Positions are relative to the goal and divided by POS_SCALE; the goal itself is in metres.

Action: Cartesian displacement of the mocap target, in [-1, 1]^3 scaled by
`action_scale` metres per control step.

Reward (Eq. 6):  r = -||x_g - x_t||_2 - lambda * (|theta_l| + |theta_r|)
with x_t the held block position and theta the standing blocks' tilt about y.

Environment variation (Sec. V-B): at every reset each standing block is rotated
about the vertical axis by an angle ~ U[-r, r].
Control noise / bias (Sec. V-C) is applied by `ControlNoiseWrapper`, outside the
env, so that it acts on the final (residual + hand-engineered) command.
"""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

ASSET = Path(__file__).parent / "assets" / "block_insert.xml"

# Observed positions are expressed relative to the goal in units of POS_SCALE
# metres: the task needs mm precision, which raw coordinates (~0.01 differences)
# hide from the networks.
POS_SCALE = 0.02
FORCE_SCALE = 10.0
TORQUE_SCALE = 1.0

# Scene variants.  The paper gives none of the numbers; it only states that the blocks have 3 DOF each.
#   friction      sliding friction of every contact (None = value in block_insert.xml, 0.6)
#   chamfer       size of the standing blocks' angled top corner [m] (None = 1 cm)
#   blocks_3dof   standing blocks slide in x, y and topple about y only (Sec. IV-A)
#   max_lead      how far the commanded target may run ahead of the hand, per axis [m] (None = unlimited)
# v1: a rotated block jams under the held block instead of being pushed aside, and the blocked hand
#     winds the target up to 10 cm ahead, pressing with ~250 N.
# v3: v2 with the block shape measured in the simulation picture of Fig. 2 (pixel ratios, approximate): height is
#     3.5 x width and the whole top is slanted, falling to the right on both blocks (not mirrored).
#   width         width in x of the standing blocks, held block and palm [m] (None = 4 cm)
#   slant         height difference across the slanted top [m]; replaces the chamfer
# v4: v3 with standing blocks that cannot slide but can still tilt and topple, so that pushing one tilts it and Eq. 6
#     can see it.  Departs from Sec. IV-A ("can slide in x- and y-direction").
#   stops         radius of the round rails around the base of each standing block [m]; only that block touches them
#     A block lifted by 3 mm gets over the rails and then slides (test 30), hence v5.
# v5: v3 with standing blocks that have no translation at all, only two hinges.  Same departure from Sec. IV-A as v4.
#   hinged        each standing block turns about its left bottom edge (tipping left) or its right one (tipping right),
#                 never both at once: that would lift it off the table (see _physics_step)
SCENES = {
    "v1": dict(friction=None, chamfer=None, blocks_3dof=False, max_lead=None),
    "v2": dict(friction=0.3, chamfer=0.003, blocks_3dof=True, max_lead=0.01),
    "v3": dict(friction=0.3, chamfer=None, blocks_3dof=True, max_lead=0.01, width=0.0286, slant=0.0143),
    "v4": dict(friction=0.3, chamfer=None, blocks_3dof=True, max_lead=0.01, width=0.0286, slant=0.0143,
               stops=0.003),
    "v5": dict(friction=0.3, chamfer=None, blocks_3dof=False, max_lead=0.01, width=0.0286, slant=0.0143, hinged=True),
}
STANDING = ("left_block", "right_block")


def _tilt_about_y(quat: np.ndarray) -> float:
    """Angle of the block's z-axis from vertical, projected on the x-z plane."""
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, quat)
    z_axis = mat.reshape(3, 3)[:, 2]
    return float(np.arctan2(z_axis[0], z_axis[2]))


class BlockInsertEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 25}

    def __init__(
        self,
        max_episode_steps: int = 100,
        frame_skip: int = 20,
        action_scale: float = 0.01,
        tilt_penalty: float = 0.1,  # lambda in Eq. 6 (not given in the paper)
        move_penalty: float = 0.0,  # mu in Eq. 7 (real-robot reward, not given in the paper); 0 = Eq. 6
        target_mode: str = "accumulate",  # "accumulate": target = previous target + u; "hand": target = hand + u
        block_rotation_range: float = 0.0,  # r in U[-r, r] (Sec. V-B)
        init_xy_noise: float = 0.02,
        success_dist: float = 0.01,
        success_tilt: float = 0.1,
        success_move: float = 0.02,
        render_mode: str | None = None,
        scene: str = "v1",
        block_gap: float = 0.003,  # free space on each side of the held block [m] (not given in the paper)
    ):
        self.scene = SCENES[scene]
        self.model = self._load_model()
        self._apply_scene()
        self.data = mujoco.MjData(self.model)
        self.max_episode_steps = max_episode_steps
        self.frame_skip = frame_skip
        self.action_scale = action_scale
        self.tilt_penalty = tilt_penalty
        self.move_penalty = move_penalty
        assert target_mode in ("accumulate", "hand")
        self.target_mode = target_mode
        self.block_rotation_range = block_rotation_range
        self.init_xy_noise = init_xy_noise
        self.success_dist = success_dist
        self.success_tilt = success_tilt
        self.success_move = success_move
        self.render_mode = render_mode
        self.metadata = {**self.metadata, "render_fps": int(round(1.0 / self.dt))}

        m = self.model
        self._goal = m.site("goal").pos.copy()
        self._mocap_id = m.body("mocap").mocapid[0]
        self._hand_id = m.body("hand").id
        self._blocks = {}
        self._hinged, self._hinges = self.scene.get("hinged", False), []
        for name in STANDING:
            j = m.joint(f"{name}_l" if self._hinged else name).id
            self._blocks[name] = (m.jnt_qposadr[j], m.body(name).pos.copy())
            self._blocks[name][1][0] = np.sign(m.body(name).pos[0]) * (self.scene.get("width", 0.04) + block_gap)
            if self._hinged:
                m.body_pos[m.body(name).id] = self._blocks[name][1]
                self._hinges.append((m.jnt_qposadr[j], j))
        if "stops" in self.scene:
            self._place_stops()
        self._sid = {n: m.site(n).id for n in ("ft", "held_block", "left_block", "right_block")}
        self._fsensor = m.sensor("ee_force").adr[0]
        self._tsensor = m.sensor("ee_torque").adr[0]
        # held block centre relative to the hand body origin
        self._held_offset = m.body("held_block").pos.copy()

        self.workspace_low = self._goal + np.array([-0.1, -0.1, -0.01])
        self.workspace_high = self._goal + np.array([0.1, 0.1, 0.2])

        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(21,), dtype=np.float32)

        self._viewer = None
        self._renderer = None
        self._steps = 0

    # ------------------------------------------------- robot (overridden by SawyerBlockInsertEnv)
    def _load_model(self) -> mujoco.MjModel:
        return self._compile(mujoco.MjSpec.from_file(str(ASSET)))

    def _compile(self, spec: mujoco.MjSpec) -> mujoco.MjModel:
        c = self.scene["chamfer"]
        if c is not None:
            for name in STANDING:
                mesh = spec.mesh(name)
                v = np.array(mesh.uservert).reshape(-1, 3)
                v[4:8][np.isclose(np.abs(v[4:8, 0]), 0.01), 0] *= (0.02 - c) / 0.01  # inner edge of the top face
                v[8:, 2] = 0.05 - c  # top edge of the inner face
                mesh.uservert = v.flatten()
        if "slant" in self.scene:
            h = self.scene["width"] / 2
            top = {-h: 0.05, h: 0.05 - self.scene["slant"]}
            for name in STANDING:
                spec.mesh(name).uservert = [c for x in (-h, h) for y in (-0.04, 0.04) for z in (-0.05, top[x])
                                            for c in (x, y, z)]
            for name in ("held_block", "palm"):
                g = spec.geom(name)
                g.size = [h, *g.size[1:]]
        if self.scene.get("hinged"):
            for name in STANDING:
                spec.delete(spec.joint(name))
                for side, x, lim in (("l", -1, [-1.8, 0.0]), ("r", 1, [0.0, 1.8])):
                    spec.body(name).add_joint(name=f"{name}_{side}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0],
                                              pos=[x * self.scene["width"] / 2, 0, -0.05], range=lim, limited=True,
                                              solref_limit=[0.004, 1], solimp_limit=[0.95, 0.99, 0.001, 0.5, 2])
        if "stops" in self.scene:
            for name in STANDING:
                for i in range(4):
                    stop = f"{name}_stop{i}"
                    spec.worldbody.add_geom(name=stop, type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[self.scene["stops"], 0.05, 0],
                                            contype=0, conaffinity=0, rgba=[0, 0, 0, 0])
                    spec.add_pair(name=stop, geomname1=stop, geomname2=name, condim=1,
                                  solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
        return spec.compile()

    def _place_stops(self):
        """Lay the rails on the table top, touching the bottom edges of the (unrotated) standing blocks."""
        m, rad = self.model, self.scene["stops"]
        for name, (_, pos) in self._blocks.items():
            for i, (x, y) in enumerate([(-1, 0), (1, 0), (0, -1), (0, 1)]):
                g = m.geom(f"{name}_stop{i}").id
                m.geom_sameframe[g] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE  # else MuJoCo ignores the new pose
                m.geom_pos[g] = [pos[0] + x * (self.scene["width"] / 2 + rad), pos[1] + y * (0.04 + rad), pos[2] - 0.05]
                m.geom_quat[g] = [np.sqrt(0.5), np.sqrt(0.5), 0, 0] if x else [np.sqrt(0.5), 0, np.sqrt(0.5), 0]

    def _apply_scene(self):
        m = self.model
        if self.scene["friction"] is not None:
            m.geom_friction[:, 0] = self.scene["friction"]
        if self.scene["blocks_3dof"]:
            for name in STANDING:
                adr = m.jnt_dofadr[m.joint(name).id]
                m.dof_armature[[adr + 3, adr + 5]] = 1e3  # huge inertia: no rotation about the block's x and z

    def _place_hand(self):
        """Put the hand at the mocap target after a reset."""
        adr = self.model.jnt_qposadr[self.model.joint("hand").id]
        self.data.qpos[adr : adr + 3] = self.data.mocap_pos[self._mocap_id]
        self.data.qpos[adr + 3 : adr + 7] = [1, 0, 0, 0]

    def _advance(self):
        """Simulate one control step towards the mocap target."""
        self._physics_step(self.frame_skip)

    def _physics_step(self, n: int = 1):
        if not self._hinged:
            mujoco.mj_step(self.model, self.data, nstep=n)
            return
        for _ in range(n):
            for adr, jnt in self._hinges:
                left, right = -self.data.qpos[adr], self.data.qpos[adr + 1]
                lock = max(left, right) > 1e-3  # [rad]
                self.model.jnt_range[jnt, 0] = 0.0 if lock and right > left else -1.8
                self.model.jnt_range[jnt + 1, 1] = 0.0 if lock and left >= right else 1.8
            mujoco.mj_step(self.model, self.data)

    @property
    def dt(self) -> float:
        return self.model.opt.timestep * self.frame_skip

    # ------------------------------------------------------------------ state
    @property
    def goal(self) -> np.ndarray:
        return self._goal.copy()

    def ee_pos(self) -> np.ndarray:
        """Position of the held block (= controlled point, x_t in Eq. 6)."""
        return self.data.site_xpos[self._sid["held_block"]].copy()

    def block_tilts(self) -> tuple[float, float]:
        if self._hinged:
            return tuple(float(self.data.qpos[adr] + self.data.qpos[adr + 1]) for adr, _ in self._blocks.values())
        return tuple(
            _tilt_about_y(self.data.qpos[adr + 3 : adr + 7]) for adr, _ in self._blocks.values()
        )

    def hand_rotation(self) -> float:
        """Rotation of the hand away from its commanded (upright) orientation [rad]."""
        return float(2.0 * np.arccos(min(1.0, abs(self.data.xquat[self._hand_id][0]))))

    def block_displacements(self) -> tuple[float, float]:
        return tuple(
            float(np.linalg.norm((self.data.body(n).xpos if self._hinged else self.data.qpos[adr : adr + 2])[:2] - init[:2]))
            for n, (adr, init) in self._blocks.items()
        )

    def _get_obs(self) -> np.ndarray:
        d = self.data
        force = d.sensordata[self._fsensor : self._fsensor + 3]
        torque = d.sensordata[self._tsensor : self._tsensor + 3]
        rel = lambda name: (d.site_xpos[self._sid[name]] - self._goal) / POS_SCALE  # noqa: E731
        obs = np.concatenate(
            [
                rel("ft"),
                force / FORCE_SCALE,
                torque / TORQUE_SCALE,
                rel("held_block"),
                rel("left_block"),
                rel("right_block"),
                self._goal,
            ]
        )
        return obs.astype(np.float32)

    def _info(self) -> dict:
        dist = float(np.linalg.norm(self._goal - self.ee_pos()))
        tl, tr = self.block_tilts()
        ml, mr = self.block_displacements()
        success = (
            dist < self.success_dist
            and max(abs(tl), abs(tr)) < self.success_tilt
            and max(ml, mr) < self.success_move
        )
        return {
            "dist": dist,
            "tilt_left": tl,
            "tilt_right": tr,
            "move_left": ml,
            "move_right": mr,
            "hand_rot": self.hand_rotation(),
            "is_success": bool(success),
        }

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)

        r = self.block_rotation_range
        for name, (adr, init) in self._blocks.items():
            yaw = self.np_random.uniform(-r, r) if r > 0 else 0.0
            if self._hinged:
                m.body_quat[m.body(name).id] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
                continue
            d.qpos[adr : adr + 3] = init
            d.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]

        start = self._goal + np.array([0.0, 0.0, 0.12])
        start[:2] += self.np_random.uniform(-self.init_xy_noise, self.init_xy_noise, size=2)
        d.mocap_pos[self._mocap_id] = start - self._held_offset
        d.mocap_quat[self._mocap_id] = [1, 0, 0, 0]
        self._place_hand()
        mujoco.mj_forward(m, d)
        # let the standing blocks settle
        self._physics_step(50)
        self._steps = 0
        return self._get_obs(), self._info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        d = self.data
        if self.target_mode == "hand":  # impedance-like: the command is an offset from where the hand is, nothing winds up
            target = self.ee_pos() - self._held_offset + action * self.action_scale
        else:
            target = d.mocap_pos[self._mocap_id] + action * self.action_scale
        lo = self.workspace_low - self._held_offset
        hi = self.workspace_high - self._held_offset
        target = np.clip(target, lo, hi)
        lead = self.scene["max_lead"]
        if lead is not None:
            hand = self.ee_pos() - self._held_offset
            target = np.clip(target, hand - lead, hand + lead)
        d.mocap_pos[self._mocap_id] = target
        self._advance()
        self._steps += 1

        info = self._info()
        reward = -info["dist"] - self.tilt_penalty * (abs(info["tilt_left"]) + abs(info["tilt_right"]))
        if self.move_penalty:  # Eq. 7: -mu ||X_g - X_t||_2, horizontal displacement of both standing blocks stacked
            reward -= self.move_penalty * float(np.hypot(info["move_left"], info["move_right"]))
        truncated = self._steps >= self.max_episode_steps
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), float(reward), False, truncated, info

    def render(self):
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer

                self._viewer = viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = self._goal + np.array([0, 0, 0.04])
        cam.distance, cam.azimuth, cam.elevation = 0.45, 90.0, -20.0
        self._renderer.update_scene(self.data, cam)
        return self._renderer.render()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
