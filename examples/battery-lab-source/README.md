# 电池实验室原始器材

本组以 battery-lab-mujoco 提交 5e78313990d96a51dfb51b79bd70224e90088526 为准。持有源仓库访问权限的用户可运行以下命令，提取原始 MJCF、引用的网格、贴图与来源说明。source-manifest.json 列出从 Git 读取的文件及其 SHA-256。

```sh
python export_sources.py /path/to/battery-lab-mujoco battery-lab-inputs.tar.gz
```

超声使用 cleaner_demo.xml。uc_beaker 与七个 uc_disc 刚体一起进入可提起的 uc_basket。设备以 uc_contact_right 为右旋钮接触点，uc_turn_right 与 uc_slide_right 均沿局部 Y 轴，uc_table_handoff 定义原始交接位。天平使用 instruments/balance.xml，移液枪使用 instruments/pipette_demo.xml 引入的 pipette.xml。

model-verification.json 记录服务器上的文件校验与 MuJoCo 模型加载结果。平台的 G2、Isaac 物理执行和 LeRobot 导出仍需以这组源资产重新验收。
