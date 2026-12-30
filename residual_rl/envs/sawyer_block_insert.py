"""Block insertion with a 7-DoF Sawyer arm (Johannink et al., Sec. IV-A: "a simulated Sawyer robot
arm with seven degrees of freedom and a parallel gripper", "Cartesian-space position controller").

Same task, action, observation and reward as `BlockInsertEnv`; only what moves the hand differs:
    Cartesian target -> inverse kinematics -> joint position motors (with force limits).
The arm is `rethink_robotics_sawyer` from MuJoCo Menagerie with its original motor gains.  It has no
gripper, so the hand of block_insert.xml is mounted on its flange.
"""

import mujoco
import numpy as np

from .block_insert import ASSET, BlockInsertEnv

ARM = ASSET.parent / "rethink_robotics_sawyer" / "sawyer.xml"
HOME = np.array([0.0, -1.18, 0.0, 2.18, 0.0, 0.57, 3.3161])  # keyframe "home" of the Menagerie model
JOINTS = [f"arm_right_j{i}" for i in range(7)]
FLANGE_TO_HAND = 0.072  # hand origin below the flange [m]: the palm top touches the flange


def build_spec() -> mujoco.MjSpec:
    """Replace the free-floating hand of block_insert.xml by one mounted on the arm."""
    arm_model = mujoco.MjModel.from_xml_path(str(ARM))
    d = mujoco.MjData(arm_model)
    d.qpos[:] = HOME
    mujoco.mj_kinematics(arm_model, d)
    link, flange = d.body("right_l6"), d.site("attachment_site")
    hand_pos = flange.xpos + np.array([0.0, 0.0, -FLANGE_TO_HAND])
    # pose in the last link that makes the hand upright (identity) at HOME
    link_mat = link.xmat.reshape(3, 3)
    mount_quat = np.zeros(4)
    mujoco.mju_mat2Quat(mount_quat, link_mat.T.flatten())
    mount_pos = link_mat.T @ (hand_pos - link.xpos)

    scene = mujoco.MjSpec.from_file(str(ASSET))
    start = np.array(scene.site("goal").pos) + np.array([0.0, 0.0, 0.12])
    scene.delete(scene.body("hand"))
    for e in [*scene.equalities, *scene.excludes, *scene.sensors]:
        scene.delete(e)

    hand = mujoco.MjSpec.from_file(str(ASSET))
    hand.delete(hand.joint("hand"))
    hand.body("hand").pos = [0, 0, 0]
    arm = mujoco.MjSpec.from_file(str(ARM))
    for k in list(arm.keys):
        arm.delete(k)
    arm.option.cone, arm.option.impratio = scene.option.cone, scene.option.impratio
    for b in arm.bodies:
        b.gravcomp = 1.0  # the real arm compensates its own weight
    arm.body("right_l6").add_frame(pos=mount_pos, quat=mount_quat).attach_body(hand.body("hand"), "tool_", "")
    # HOME is the pose above the goal, so the workspace is around it
    scene.worldbody.add_frame(pos=start - hand_pos).attach_body(arm.body("base"), "arm_", "")

    for x in [*scene.excludes, *scene.sensors]:  # copies attached with the hand
        scene.delete(x)
    for x in [*scene.bodies, *scene.geoms, *scene.sites]:
        x.name = x.name.removeprefix("arm_tool_")
    scene.add_exclude(bodyname1="hand", bodyname2="ft_link")
    for name, kind in (("ee_force", mujoco.mjtSensor.mjSENS_FORCE), ("ee_torque", mujoco.mjtSensor.mjSENS_TORQUE)):
        scene.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="ft")
    return scene


class SawyerBlockInsertEnv(BlockInsertEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        m = self.model
        ids = [m.joint(j).id for j in JOINTS]
        self._qadr, self._dadr = m.jnt_qposadr[ids], m.jnt_dofadr[ids]
        self._act = np.array([next(a for a in range(m.nu) if m.actuator_trnid[a, 0] == j) for j in ids])
        # The motors apply kp * (ctrl - q) - kd * qvel: following a moving target they trail it by kd / kp seconds.
        # Feeding the target velocity forward by that time removes the lag without touching the gains.
        self._lead = m.actuator_biasprm[self._act, 2] / m.actuator_biasprm[self._act, 1]
        self._ik = mujoco.MjData(m)  # kinematics of the commanded pose, separate from the simulated state
        self._q_target = HOME.copy()

    def _load_model(self) -> mujoco.MjModel:
        return self._compile(build_spec())

    def _solve_ik(self, q: np.ndarray, iterations: int) -> np.ndarray:
        """Joint angles that put the hand upright at the mocap target, starting from q (damped least squares)."""
        m, k = self.model, self._ik
        k.qpos[self._qadr] = q
        jac, err, inv = np.zeros((6, m.nv)), np.zeros(6), np.zeros(4)
        for _ in range(iterations):
            mujoco.mj_kinematics(m, k)
            mujoco.mj_comPos(m, k)
            err[:3] = self.data.mocap_pos[self._mocap_id] - k.xpos[self._hand_id]
            mujoco.mju_negQuat(inv, k.xquat[self._hand_id])
            mujoco.mju_quat2Vel(err[3:], inv, 1.0)
            mujoco.mj_jacBody(m, k, jac[:3], jac[3:], self._hand_id)
            j = jac[:, self._dadr]
            k.qpos[self._qadr] += j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), err)
        return k.qpos[self._qadr].copy()

    def _place_hand(self):
        self._q_target = self._solve_ik(HOME, iterations=30)
        self.data.qpos[self._qadr] = self._q_target
        self.data.ctrl[self._act] = self._q_target

    def _advance(self):
        m, d = self.model, self.data
        start, self._q_target = self._q_target, self._solve_ik(self._q_target, iterations=5)
        lead = self._lead * (self._q_target - start) / self.dt
        for i in range(self.frame_skip):
            d.ctrl[self._act] = start + (self._q_target - start) * (i + 1) / self.frame_skip + lead
            self._physics_step()
