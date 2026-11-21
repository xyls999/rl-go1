"""Wire the stage-2 repair oracle into the teacher-pool action path.

Behind GO1_TEACHER_REPAIR=1 the route index stops coming from the course
position window and starts coming from the four predicted footfalls plus the
hysteresis gate. Candidates are built from the top-2 teachers (including
front/rear limb blends) and, once the short-horizon predictor is fitted, chosen
by predicted progress/tilt/support/jerk instead of by course position.

Everything is additive and gated: with the flag off the deployed relay path is
byte-identical in behaviour.
"""

PATH = ("/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/"
        "source/go1_hier_sim/go1_hier_sim/envs/runtime.py")

ANCHOR = """            for name in sorted({n for n, ok in zip(names, valid_flags) if ok and n}):
                ids = torch.tensor([ok and n == name
                                    for n, ok in zip(names, valid_flags)])
                means[ids.to(self.device)] = means_by_name[name][ids.to(self.device)]
"""

INSERT = '''            if (os.environ.get("GO1_TEACHER_REPAIR") == "1"
                    and self._v29_pool is not None and self._repair is not None):
                # Route by predicted footfall, not by body position: the four
                # feet decide which expert's terrain the robot is about to be
                # on, and the hysteresis gate refuses noise-driven switches.
                foot_xy = (self.robot.data.body_pos_w[:, self._robot_foot_ids, :2]
                           - self.env.scene.env_origins[:, None, :2])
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
                    stacked, scores, self._repair_state(),
                    self._previous_action, contact.to(stacked.dtype), landing,
                    foot_xy[:, :, 2] if foot_xy.shape[-1] > 2 else torch.zeros_like(forces),
                    torch.zeros(self.num_envs, device=self.device))
                means = action
                valid_flags = [True] * self.num_envs
                valid = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
                self._repair_last = {"route_index": route_index, "switched": switched,
                                     "chosen": info.get("chosen"),
                                     "action_repair_active": info.get("action_repair_active")}
'''

text = open(PATH, encoding="utf-8").read()

if "GO1_TEACHER_REPAIR" in text:
    print("ALREADY_PATCHED")
else:
    count = text.count(ANCHOR)
    if count != 1:
        raise SystemExit(f"anchor not unique: {count}")
    text = text.replace(ANCHOR, INSERT + ANCHOR)
    open(PATH, "w", encoding="utf-8").write(text)
    print("PATCHED")

lines = open(PATH, encoding="utf-8").read().split("\n")
for index, line in enumerate(lines):
    if "GO1_TEACHER_REPAIR" in line:
        print(f"{index + 1:6d} {line.strip()}")
print("SHOWN")
