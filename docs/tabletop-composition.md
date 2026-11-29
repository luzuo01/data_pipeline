# 组合式桌面任务采集

用现有 `POST /v1/jobs` 接口提交中文 `instruction`，把 `execute` 设为 `true`，并省略 `task_ids`。入口会尝试把受支持的桌面操作绑定到已登记资产。组合任务的发布条件是仿真实测通过，且 LeRobot 官方读取器通过。用 `GET /v1/jobs/{id}` 查询状态和发布回执。

## 登记资产和技能

- 使用 GenieSimAssets 的标准资产目录登记 `Aligned.usda`、`item.py` 和 `description.py`。在资产旁新增 `composition.json`，填写 `asset_id`、相对于资产根的 `usd` 路径、`aliases` 和初始桌面中心 `initial_xy_m`。可抓物体登记 `grasp`，必要时用 `grasp.yaw_offsets_deg` 约束沿资产抓取轴的候选角度。托架登记 `placement_slot.origin_m`，需保持静止的部件登记 `stationary_parts`。有可动部件的资产用 `parts` 指明原生关节、执行端及部件坐标系。已有药瓶和天平使用 `pipeline/interaction_assets` 内的补充配置。
- 在 `pipeline/interaction_skills` 登记名称相同的 JSON 描述和 Python 实现。描述声明需要的机器人能力、适用部件和证据。实现通过 `validate_asset(stage, root, binding)` 检查资产契约，通过 `execute(executor, params)` 执行，通过 `audit(samples, binding, index)` 从原生物理记录验收。管线首次遇到新的技能绑定时，先在同版资产和机器人上试跑单技能。通过后记录版本范围，后续匹配作业复用回执。
- 用 `python install_composition_demo.py --assets /path/to/GenieSimAssets` 登记示例移液枪和托架。使用带 OpenUSD 的环境运行。示例资产包含实体把手、活塞关节、回位弹簧和静态托架，用于机械按压与复位。

## 提交示例

在服务器的项目目录运行以下指令，Worker 环境沿用采集手册。选择项目已配置的采集槽位。

```bash
.venv/bin/python natural_backend.py --execute \
  '用 G2 右臂，把药瓶移到 PX224/E 右侧的台面上，直立放稳，天平门保持原位。'

.venv/bin/python natural_backend.py --execute \
  '用 G2 右臂把桌上的移液枪放到移液枪支架上，再按压活塞并松开，让活塞复位。'
```

`qualifying_skills` 表示正在核验新技能和资产绑定。`qualification_jobs` 列出单技能试跑，`composed_skill_certificates` 列出通过的回执。场景编译结果记录在 `scene_preflight`，原生尝试目录记录在作业的 `attempts`。查看其中的 `evidence/skill-execution.jsonl` 可区分不可达、实际行程不足和未复位。成功回合的 `independent-task-geometry.json` 记录桌面支撑、门状态或活塞行程的验收结果。

当前组合支持把单个刚性物体放在参考件右侧的桌面、把物体放在已标注的托位，以及在托位上执行登记的机械操作。固定设备接触需要对应几何和可测证据，场景变化范围由登记的初始区域和管线的可达性检查约束。
