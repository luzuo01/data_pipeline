# 超声面板技能提交样例

本目录用于追溯早期简化模型实验。正式器材来源与模型核对记录见[电池实验室原始器材](../battery-lab-source/README.md)。

从服务器的 fork 工作目录运行以下命令。API、worker 和提交终端都先执行 `source scripts/server-env.sh`。普通用户引用自己的登记回执即可重复下单。

```bash
sample="$(pwd)/examples/ultrasonic-timer"
# 在 fork 的根目录执行后续命令，也可将 sample 指向解包后的绝对路径。
python register_skill_plugin.py "$sample/operate_encoder_timer.json"
python submit_pack.py register "$sample" refs.json
python submit_pack.py submit refs.json "$sample/order-1.json"
python submit_pack.py submit refs.json "$sample/order-3.json"
```

两个订单使用同一资产、配方和控制代码。首单目标为 1 分钟，第二单目标为 3 分钟、10 个布局。设备初始已通电待机，烧杯已放在篮内。资产由实验室既有演示 USD 派生。旋钮采用有限转角、弹簧轴向行程和可接触的凸耳，三分钟样例的负向转角范围扩展至 55 度。计时器是该样例的仿真设备模型，输入为物理引擎测得的旋钮、滑座和设备基座姿态。每 15 度为一档，回弹和按下使用不同阈值。这个模型用于记录面板状态，不测量真实设备的声场或清洗效果。

独立验收读取同一回合 120 Hz 日志，要求按顺序观测到待机初态、目标待确认、按下确认后仍待机、回弹、再次按压后运行。动作序列、模拟帧或测试用例的结果都不能替代合格回合的轨迹与视频。数据是否交付以具体作业回执为准。

控制器从当前碰撞网格计算接触位置，从拨片和旋钮轴的相对位置计算力臂。技能按实测角速度和上一段操作的耗时预估自由转动量，分段推进至目标档位。在同一次接近中执行确认、松手、再按压，逐步检查设备状态。

从平台根目录运行 `PYTHONPATH=. .venv/bin/python examples/ultrasonic-timer/verify_delivery.py 数据集目录 --minutes 3 --layouts 10` 可核对已下载的批次。先解压数据包。脚本查阅 LeRobot 官方读取回执，逐帧解码合成视频，并在每个回合归档的 120 Hz 物理日志中定位五个状态。布局按设备实测初始平移和朝向去重。1 分钟首单改用 `--minutes 1 --layouts 1`。
