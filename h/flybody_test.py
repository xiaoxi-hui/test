import numpy as np
import mujoco_viewer
from flybody.fly_envs import walk_imitation

# 创建环境
env = walk_imitation()
model = env.physics.model.ptr
data = env.physics.data.ptr

# 可视化
viewer = mujoco_viewer.MujocoViewer(model, data)

# 重置环境
#timestep = env.reset()


# 运行200步
for _ in range(200):
    action = np.random.normal(size=59)  # 59 is the walking action dimension.
    timestep = env.step(action)
    viewer.render()
    


