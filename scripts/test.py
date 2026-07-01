import gym
import cv2
import numpy as np

# 创建Space Invaders游戏环境
env = gym.make("SpaceInvaders-v0")

# 重置环境，获取初始观察（状态）
observation = env.reset()

# 进行几步交互（这里简单示例只进行一步交互，你可以根据需要扩展循环次数等）
action = env.action_space.sample()  # 随机选择一个动作（这里只是简单示例，实际可替换为智能决策的动作）
observation, reward, done, info = env.step(action)

# 获取当前游戏画面（环境的渲染画面）
img = env.render(mode='rgb_array')

# 将画面从RGB格式转换为BGR格式（因为OpenCV默认使用BGR格式保存图像）
img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

# 保存图像
cv2.imwrite('space_invaders_frame.jpg', img_bgr)

# 关闭环境
env.close()