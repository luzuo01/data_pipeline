# 提交器材、技能和订单

在本服务器打开 shell 后执行 `cd /home/vipuser/data_pipeline && source scripts/server-env.sh`。分别在两个这样的 shell 中启动 `python platform_api.py serve` 和 `python platform_api.py work`。

服务和 worker 使用相同的 `GENIE_PROJECT_ROOT`，指向本次部署的 fork。服务器需要 GenieSimAssets、G2 校准文件、采集镜像、Docker socket、模型服务，以及可运行 USD、FFmpeg 和 LeRobot v3 读取器的环境。作业通过 `platform_api.py serve` 接收，由 `platform_api.py work` 执行。

### 登记一次

1. 原生技能开发者提交同名的 JSON 描述和 Python 实现。使用部署账户执行 `python register_skill_plugin.py 包目录/动作名.json`。Python 将以采集服务账户权限执行，此入口用于该账户信任的插件。注册文件存入部署的 `var/plugins`，同名同内容可以重复提交。同名不同实现须使用新名称。
2. 描述使用 `id`、`part_kind`、`asset_role`、`binding_fields`、`requires`、`parameters`、`precondition`、`success`、`failures`、`description`。可选 `criteria` 声明参数的单位和范围。控制、验收入口分别为 `execute(executor, params)` 和 `audit(samples, binding, index)`。后者须返回含 `passed` 的字典。`validate_asset(stage, root, binding)` 检查可操作部件并返回错误描述或 None。查看内置示例 [press_plunger](../pipeline/interaction_skills/press_plunger.py) 及其 [描述](../pipeline/interaction_skills/press_plunger.json)。
3. 可选的 `tracked_parts(binding, index)` 提供相对部件路径。`device_sensor(binding, index)` 创建观测回调，每个物理 tick 读取刚体姿态和仿真时间，返回可序列化的设备状态。状态随回合归档在 `object-physics-120hz.jsonl`。任务订单的目标值只传给控制器和验收器。
4. 普通用户准备 `assets.json`（登记规格数组，每项含 USD 文件名）和 `recipe.json`（名称和步骤）。例如组合已有动作可提交 `{"name":"连续按压两次","steps":[{"action":"press_plunger","repeat":2,"limits_mm":{"stroke":4,"reset":1,"drift":3}}]}`。执行 `python submit_pack.py --url http://127.0.0.1:8786 register 包目录 refs.json` 保存器材和技能编号。已有编号可直接写入 refs.json，此时无需重新登记。

### 每批提交

订单含 `instruction` 和 `order`。后者含 `layouts` 和 `per_layout`。使用 `"placement":null` 表示工件已就位，从空手初态执行配方中的动作。默认流程先放置工件，后续动作顺序继承同一回合的物理状态。`parameters` 覆盖配方中同名的数值验收参数。中文规范句式由器材别名、配方名和参数组成，例如“用 G2 右臂在清洗仪上执行确认时间并启动超声（minutes=1）”。

执行 `python submit_pack.py --url http://127.0.0.1:8786 submit refs.json order-1.json`，按返回的 status_url 查询。批量只换订单文件。生产回执记录布局、条数和试跑结果。每个已导出的回合在 `provenance/episode_XXXXXX/multiview.mp4` 保存同步拼接视频，镜头顺序在 `export_receipt.json` 的对应 sources 项。具体物理判据见该回合的 `independent-task-geometry.json`。

接触类技能可以通过 `executor.geometry.gripper_contact_vertices(arm)` 读取当前手部碰撞网格凸包上的真实顶点。返回形状为 (N, 3) 的世界坐标，单位为米。
