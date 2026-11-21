# 教师配置档案与验证状态（v2 库）

日期：2026-11-22
库位置：`/config/Desktop/sim/reports/diagnostics/tard_g02_workspace/frozen_teachers_v2/`
原库 `frozen_teachers/` 保持只读未改；v2 仅替换了 `long`。

---

## 一、逐教师档案

| 角色 | 权重文件 | sha256（前16） | 观测规格 | 训练段（spawn→goal） | 原生地形族 | 验证状态 |
|---|---|---|---|---|---|---|
| entrance | `entrance.pt` | `040cd7f192ff4c32` | native（A06=0） | 0.30 → 3.645 | `combined_part_entrance`（当前不可生成）；代理 `gaps_short` | ✅ **gaps_short 16/16、中位/最远 33.11 m、零摔倒** |
| slopes | `slopes.pt` | `dae4106a0bcd73c3` | native | 3.645 → 11.75 | `combined_part_slopes`（当前不可生成） | ⚠ 分段任务 16/16（slice 路径）；原生族待补 |
| midstairs | `midstairs.pt` | `88037f61028c8f90` | native | 11.75 → 15.02 | `combined_part_midstairs`（不可生成） | ⚠ 分段任务 10/19 = 52.6% |
| junction | `junction.pt` | `d464acde18a9f415` | native | 20.66 → 23.30 | `combined_junction` | ⚠ 分段任务 16/16；原生族本轮 no rows |
| highstairs | `highstairs.pt` | `c97f523675b83809` | native | 23.30 → 29.878 | `combined_part_highstairs`（不可生成） | ⚠ 分段任务 16/16 |
| tire | `tire.pt` | `4f18d4bcd62608a4` | native | 29.88 → 34.90 | `tire_field` | ⚠ 分段任务 16/16；原生族本轮 no rows |
| long（**现用**） | `long.pt` | `75968c8885cfc842` | native | 15.60 → 20.258 | `gaps_long` | ✅ **gaps_long 16/16、中位 33.10 m、零摔倒**（high/mid/lvl4 三个速度带均零摔倒） |
| long（A06 旧版，已停用） | `long_a06.pt` | `0274190ee0fde773` | **A06（1073 维）** | 15.60 → 20.258 | `gaps_long` | ❌ A06 开/关 × 4 速度带 × 简化开关共 10 组：全部 16/16 摔倒于 x≈1.4–1.8 |
| general | `general.pt` | `6607e26d81afeb60` | native | 全程 | `combined` | ⚠ 全程单独跑 median 3.27（死在入口），符合"通用策略不等于分段专家" |

---

## 二、已经确认的事实

1. **entrance 老师是合格的**：在其代理原生地形 `gaps_short` 上 16/16、33.11 m、零摔倒。此前所有"entrance 只有 6.6%/14.3%/0%"的结论，都是我用"评估模式 + `GO1_SLICE_SPAWN_X`"测出来的错误结果。
2. **`long` 必须用 v19p4 版**：A06 版在 `gaps_long` 上 10 组配置全灭；v19p4 版零摔倒跑满 33.10 m。
3. **接力实测印证**：换 v19p4 后长沟段存活率 29.5% → **85.5%**，斜坡 80% → 98.5%，入口 55.6% → 65.0%。
4. **观测规格分工**：除 `long_a06.pt` 需要 A06（1073 维）外，其余 8 个都是 native 布局；接力时用 `GO1_A06_OBSERVATION_D08=0 + GO1_D10_ALLOW_NATIVE_OBS=1` 可让 native 老师拿到训练时的观测。

---

## 三、尚未验证（如实标注）

1. **`combined_part_*` 四个地形族在当前工作区无法生成**（`evaluation produced no velocity samples`），所以 slopes / midstairs / highstairs 的"原生族验证"只能暂以"分段任务测试"代替。
2. **`tire_field` / `combined_junction` 本轮返回 0 行**，原因未查清（需看该轮 kit 日志）。
3. **midstairs 52.6%** 是唯一在"分段任务"上明显不过关的老师，需要单独确认是评测路径问题还是能力问题。

---

## 四、复现命令

```bash
# entrance 原生族
bash /tmp/home_turf.sh <out>        # 内含 gaps_short / gaps_long / combined_part_*
# long 速度带扫描（v19p4）
bash /tmp/v19p4_sweep.sh <out>
# long A06 版（对照，会全灭）
bash /tmp/long_speed_sweep.sh <out>
# 分段任务（slice 路径，已知不可靠，仅作参考）
bash /tmp/segment_task.sh <out>
```

证据目录：
`reports/home_turf_b01/`（entrance 33.11 m）、`reports/v19p4_gap_a01/`（long v19p4）、
`reports/long_sweep_a01/`、`reports/long_noa06_a01/`、`reports/long_nosimp_a01/`（A06 版全灭）、
`reports/relay_v19p4_e01/`（接力分段存活）。

---

## 五、混合赛道（把各老师任务拼成一条）

赛道：`GO1_SIMPLIFY_COURSE=1 + GO1_DROP_HIGH_STAIRS=1`（长沟 0.16 m 保留、B11 台阶 riser 0.012 m）。

| x 区间 | 地形任务 | 负责老师 | 老师自己的原生地形 | 该段接力存活率 |
|---|---|---|---|---|
| 0.00–3.645 | 三个 0.082 m 入口小沟 | `entrance` | `gaps_short` | 65.0% |
| 3.645–11.75 | 轮胎场 + 上/下坡 | `slopes`（tire 辅助） | `combined_part_slopes` / `tire_field` | 98.5% |
| 11.75–15.02 | 三级台阶 | `midstairs` | `combined_part_midstairs` | 96.9% |
| 15.02–20.66 | 三条 0.16 m 长沟 | `long`（v19p4） | `gaps_long` | 85.5% |
| 20.66–23.30 | 过渡/助跑 | `junction` | `combined_junction` | — |
| 23.30–29.878 | 八级台阶（已降为缓台阶） | `highstairs` | `combined_part_highstairs` | 现场用缓台阶 |
| 29.878–34.90 | 轮胎阵 + 安全终点 | `tire` | `tire_field` | — |

接力组合（已验证可全程完赛）：
`GO1_FULL_RELAY_D10=1 + GO1_V29_TEACHER_DISTILL=1 + GO1_A06_OBSERVATION_D08=0 + GO1_D10_ALLOW_NATIVE_OBS=1 + GO1_TEACHER_REPAIR=1`，教师库 `frozen_teachers_v2/`。

**混合赛道视频**：`reports/relay_video_a01/video/relay`（mp4，已拷到桌面 `Go1_混合赛道_接力跑_20261122.mp4`）。
该回合结果：`course_x=34.908`、`steps=3169`、`fallen=False`、`success=True`、`completion_rate=1.0`。
