# ChemLab 药瓶称重采集试验

`weigh_medicine_vial` 使用 Genie Sim 的任务加载、`StructuredPlanner`、`SkillExecutor`、RobotAPI 和 cuRobo。场景 `0` 使用 XPR204E 的顶部滑门、场景 `1` 使用 OHAUS PX224/E 的左侧滑门。两套场景都使用无位置驱动的滑门和筒形刚体药瓶。

## 资产库登记

使用带 OpenUSD Python 绑定的环境，将团队的 ChemLab `delivery_wrist` 交付包导入运行时资产库。包中需包含 `evidence/xpr/scene.usda`、`evidence/px/scene.usda` 和 `assets/` 下的源资产契约及来源记录。

```bash
python install_chemlab_assets.py --bundle /path/to/delivery_wrist \
  --assets "$PWD/GenieSimAssets" --project "$PWD"
```

工具在 `objects/chemlab/` 安装带碰撞几何的 USD、登记元数据及来源记录。已登记的实验服务器可以直接使用现有资产库。Git 仓库包含场景配置和导入脚本。ChemLab-Assets 的资产按 CC BY-NC 4.0 许可取得，导入时保留归属和来源。

| 资产 ID | 内容 |
| --- | --- |
| `chemlab_mt_xpr204e` | XPR204E 混合重建，顶部滑门 |
| `chemlab_ohaus_px224e` | PX224/E，左侧滑门 |
| `chemlab_medicine_vial` | 80 g 模拟药瓶 |

## 启动

按 [采集手册](../PIPELINE.md) 配置 Linux Worker 的上游仿真目录、OpenUSD Python 绑定和 Docker 环境。Worker 使用有权访问输出目录和 Docker 的仿真账号运行。按 [平台接口](platform.md) 启动服务后提交原始任务描述。

```bash
curl -fsS http://127.0.0.1:8786/v1/jobs \
  -H 'Content-Type: application/json' \
  --data '{"instruction":"用 G2 右臂，把桌上的药瓶放到 XPR204E 分析天平的秤盘上称重。","execute":true}'
```

通过响应中的 `status_url` 轮询。成功时返回已验收的 LeRobot v3.0 数据集路径和原始录像路径。

XPR204E 自动选择已注册的源场景 `0`，PX224/E 对应源场景 `1`。准备阶段为选中的 USD 场景生成内容哈希，并用这个场景快照执行和验收。启动器可通过 `GENIE_PROJECT_ROOT` 指向服务器上的独立检出。

XPR204E 在抓取前用 cuRobo 联合检查抓取、抬升、搬运和入舱。计划使用 G2 实际腕关节耦合限位，并暂时在规划器中预估带瓶的碰撞体。抓取后由物理仿真测量瓶子相对夹爪的变换，重算入舱轨迹。释放时用原生夹爪位置控制小幅开爪，cuRobo 预检空手的首段退出。夹爪抬升到瓶盖上方后，按实测碰撞体边界确认净空，再收窄夹爪并完成出舱。接近、持瓶运动和撤手的关节目标通过原生轨迹控制发送。

PX224/E 用右臂打开左侧滑门，从药瓶侧面抓取，经左前角外侧低速运到舱口。在舱口重新测量药瓶与夹爪的相对位姿，更新瓶盖和瓶身碰撞体，再由 cuRobo 检查入舱高度、手腕朝向和秤盘落点。药瓶释放后，夹爪抬升、收窄，再沿侧面退出并关门。`skill-execution.jsonl` 记录舱口药瓶倾角和释放后的物理位姿，可与称重判定一同检查。

试跑证据保存在 `/data/by/genie_sim/collection-runs/<label>/evidence/`。`balance-verdict.json` 记录秤盘接触力换算的读数、物体位姿和最后的门开度。完整采集结果由 `acceptance.json` 标记，并附有原生 `state.json`、三路同步视频和实际关节控制记录。
