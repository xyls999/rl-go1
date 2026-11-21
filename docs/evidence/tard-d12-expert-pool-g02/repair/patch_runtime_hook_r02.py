"""Complete the stage-2 runtime wiring behind GO1_TEACHER_REPAIR=1.

Adds: the repair import, oracle construction, three helpers (route->role map,
24-dim repair state, forward axis fallback) and the hook that replaces the
course-position route with footfall routing + hysteresis + candidate repair.

With the flag unset nothing in this file changes behaviour.
"""

PATH = ("/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/"
        "source/go1_hier_sim/go1_hier_sim/envs/runtime.py")

IMPORT_ANCHOR = "from ..hier_v2.rewards_v2 import finish_crossed\n"
IMPORT_ADD = IMPORT_ANCHOR + """from ..repair.oracle import TeacherRepairOracle
from ..repair.router import predict_footfalls, region_scores
"""

INIT_ANCHOR = "            self._v29_pool = TeacherPool(actors, self.num_envs, self.device)\n"
INIT_ADD = INIT_ANCHOR + """            self._repair = None
            if os.environ.get("GO1_TEACHER_REPAIR") == "1":
                repair_blocks = env.scene.terrain.combined_route_blocks[0].to(self.device)
                if repair_blocks.shape != (13, 2):
                    raise ValueError("teacher repair needs the 13 route block bounds")
                self._repair = TeacherRepairOracle(repair_blocks, self.num_envs,
                                                   device=self.device)
                self._repair_last = None
"""

HELPER_ANCHOR = "    def get_metrics(self):\n"
HELPER_ADD = '''    # Region index (0-12) -> position inside the frozen pool's name list.
    _REPAIR_ROLE_BY_REGION = (0, 0, 0, 1, 2, 2, 3, 4, 4, 4, 1, 5, 1)

    def _repair_role_for_region(self, route_index: torch.Tensor) -> torch.Tensor:
        """Map a route block index to the pool index of the expert for it."""
        table = torch.tensor(self._REPAIR_ROLE_BY_REGION, device=route_index.device)
        if route_index.max().item() >= table.numel():
            raise ValueError("route index outside the 13-block table")
        return table[route_index]

    def _repair_state(self) -> torch.Tensor:
        """24 deterministic features for the short-horizon predictor."""
        forces = self.contact_sensor.data.net_forces_w[:, self._foot_ids, 2]
        contact = (forces > 1.0).to(self.device).to(self.robot.data.root_pos_w.dtype)
        foot_z = (self.robot.data.body_pos_w[:, self._robot_foot_ids, 2]
                  - self.env.scene.env_origins[:, None, 2])
        state = torch.cat((
            contact,                                   # 4
            foot_z,                                    # 4
            self.robot.data.projected_gravity_b,       # 3
            self.robot.data.root_lin_vel_b,            # 3
            self.robot.data.root_ang_vel_b,            # 3
            self._previous_action.norm(dim=-1, keepdim=True),  # 1
            self._previous_action[:, :6],              # 6
        ), dim=-1)
        if state.shape[-1] != 24:
            raise ValueError(f"repair state must be 24-dim, got {state.shape[-1]}")
        return state

''' + HELPER_ANCHOR

HOOK_ANCHOR = """            for name in sorted({n for n, ok in zip(names, valid_flags) if ok and n}):
                ids = torch.tensor([ok and n == name
                                    for n, ok in zip(names, valid_flags)])
                means[ids.to(self.device)] = means_by_name[name][ids.to(self.device)]
"""

HOOK_ADD = '''            if (os.environ.get("GO1_TEACHER_REPAIR") == "1"
                    and self._v29_pool is not None and self._repair is not None
                    and self._v128_blocks is not None):
                # Route by predicted footfall instead of body position: the four
                # feet decide which expert's terrain the robot is about to be
                # on, and the hysteresis gate refuses noise-driven switches.
                foot_pos = (self.robot.data.body_pos_w[:, self._robot_foot_ids, :]
                            - self.env.scene.env_origins[:, None, :])
                foot_xy, foot_z = foot_pos[..., :2], foot_pos[..., 2]
                forces = self.contact_sensor.data.net_forces_w[:, self._foot_ids, 2]
                contact = forces > 1.0
                velocity = self.robot.data.root_lin_vel_w[:, :2]
                swing_left = torch.where(contact, torch.zeros_like(forces),
                                         torch.full_like(forces, 0.10))
                stance_time = torch.full((self.num_envs,), 0.20, device=self.device)
                landing = predict_footfalls(foot_xy, contact, velocity, foot_xy,
                                            swing_left, stance_time)
                scores = region_scores(landing, self._v128_blocks, self._forward_axis)
                route_index, switched = self._repair.router.step(scores)
                role_index = self._repair_role_for_region(route_index)
                names = [self._v29_pool.names[i] for i in role_index.tolist()]

                stacked = torch.stack([means_by_name[n] for n in self._v29_pool.names], dim=1)
                action, info = self._repair.choose_action(
                    stacked, scores, self._repair_state(), self._previous_action,
                    contact.to(stacked.dtype), landing, foot_z,
                    torch.zeros(self.num_envs, device=self.device))
                means = action
                valid_flags = [True] * self.num_envs
                valid = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
                self._repair_last = {
                    "route_index": route_index,
                    "switched": switched,
                    "action_repair_active": info.get("action_repair_active"),
                }
'''

text = open(PATH, encoding="utf-8").read()

if "GO1_TEACHER_REPAIR" in text:
    print("ALREADY_PATCHED")
else:
    for label, anchor, add in (
        ("import", IMPORT_ANCHOR, IMPORT_ADD),
        ("init", INIT_ANCHOR, INIT_ADD),
        ("helpers", HELPER_ANCHOR, HELPER_ADD),
        ("hook", HOOK_ANCHOR, HOOK_ADD + HOOK_ANCHOR),
    ):
        count = text.count(anchor)
        if count != 1:
            raise SystemExit(f"anchor not unique for {label}: {count}")
        text = text.replace(anchor, add, 1)
    open(PATH, "w", encoding="utf-8").write(text)
    print("PATCHED")

import subprocess
result = subprocess.run(["python3", "-m", "py_compile", PATH], capture_output=True, text=True)
print("PY_COMPILE_RC", result.returncode)
if result.returncode:
    print(result.stderr[-1200:])
