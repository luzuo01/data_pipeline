# 用 G2 右臂完成一次超声清洗

本目录用于追溯早期简化模型实验。正式器材来源与模型核对记录见[电池实验室原始器材](../battery-lab-source/README.md)。

一个回合使用同一台清洗仪、同一件铝合金圆柱工件和同一张桌面。工件从桌面起步。夹爪把工件放入网篮后松开，转动并按下右旋钮确认时长，等待旋钮回弹后再次按压启动。设备计时结束后，右臂从篮内取回同一工件，放在桌面的交接位置并松开。交接位置随清洗仪的位置和朝向一起确定。

| 文件 | 提交内容 |
| --- | --- |
| `assets.json`、`cleaner.usda`、`cleaning_part.usda` | 清洗仪、网篮、旋钮的关节与碰撞体，以及待清洗工件 |
| `clean_metal_part_to_expiry.json` 和同名 Python 文件 | 新设备动作、120 Hz 设备观测和独立验收。描述中的 `handoff` 要求设备操作结束后取件交接 |
| `recipe.json` | 配方引用已登记的设备动作 |
| `order-1.json` | 1 分钟、1 种布局、1 条 |
| `order-3.json` | 3 分钟、10 种布局、每种 1 条 |

在平台部署目录运行以下命令。将 `pack` 指向提交材料的目录，将 `url` 指向正在运行的服务。原生插件由有权登记插件的部署账户登记一次；已有资产、技能与配方编号可以直接复用。

```bash
pack=/path/to/examples/ultrasonic-metal-part
url=http://127.0.0.1:8786
python register_skill_plugin.py "$pack/clean_metal_part_to_expiry.json"
python submit_pack.py --url "$url" register "$pack" refs.json
python submit_pack.py --url "$url" submit refs.json "$pack/order-1.json"
```

查询提交回执中的 `status_url`。单条通过后，复用同一个 `refs.json` 提交批量订单。

```bash
python submit_pack.py --url "$url" submit refs.json "$pack/order-3.json"
```

核对单条时，在同一回合的设备观测中检查时间确认时仍待机、旋钮回弹、第二次按压启动，以及计满规定的仿真时间。在工件测量中检查工件已入篮、清洗期间仍在篮内，最后在交接位松爪并稳定支承。正式交付以作业回执中的合格数和布局数为准。每条合格轨迹附 LeRobot 数据、各相机视频和同步拼接视频。
