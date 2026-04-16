import mujoco
import mujoco_viewer

model = mujoco.MjModel.from_xml_path("hello.xml")
data = mujoco.MjData(model)

# 创建查看器
viewer = mujoco_viewer.MujocoViewer(model, data)

# 模拟循环
while data.time < 10:
    mujoco.mj_step(model, data)
    viewer.render()  # 渲染当前帧

viewer.close()