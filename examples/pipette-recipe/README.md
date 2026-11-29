# 组合已有技能，连续按压移液枪两次

`recipe.json` 通过 `repeat` 组合平台内置的 `press_plunger`。每次按压读取同一段连续仿真的行程、回弹和侧向漂移。此订单从移液枪已放在架中的初态开始。验收范围是机械活塞动作。

在已登记相同器材、配方的服务上，从 fork 根目录提交 `python submit_pack.py --url "$url" submit "$example/refs.json" "$example/order.json"`。其中 `example` 是本目录的绝对路径，`url` 是 API 地址。

首次部署时可依次 POST 到 `/v1/production/adopt`，分别发送 `{"asset_id":"chemlab_demo_pipette"}` 和 `{"asset_id":"chemlab_demo_pipette_rack"}`。将回执中的 `asset_id` 分别填入 `refs.json` 的 `workpiece` 和 `reference`。向 `/v1/production/skills` POST 本目录的 `recipe.json`，将回执中的 `version` 填入 `refs.json` 的 `skill`。

本样例的订单和场景已在服务器用冻结版本完成编译。是否已交付数据以该版本的作业回执为准。
