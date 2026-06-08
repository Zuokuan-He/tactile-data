# 相机帧数据
# # view_pkl.py
# import pickle
# import numpy as np
# import cv2

# with open("episode_20251213_161619.pkl", "rb") as f:
#     data = pickle.load(f)

# print(data.keys())
# print("num steps:", len(data["steps"]))
# print("first step keys:", data["steps"][0].keys())

# jpeg_bytes = data["steps"][0]["obs"]["camera"]["global"]["jpeg"]

# img = cv2.imdecode(
#     np.frombuffer(jpeg_bytes, dtype=np.uint8),
#     cv2.IMREAD_COLOR
# )

# print(img)
# print(img.shape)





# 夹爪数据
# # view_pkl.py
# import pickle
# import numpy as np

# with open("episode_20260604_204957.pkl", "rb") as f:
#     data = pickle.load(f)

# steps = data["steps"]

# print("num steps:", len(steps))
# print("-" * 60)

# # 打印前 N 个 step 的 hand（你可以改成全部）
# N = 200
# print(N)

# for i in range(N):
#     step = steps[i]

#     t = step["t"]

#     action_hand = step["action"]["hand"]
#     obs_hand = step["obs"]["state"]["hand"]

#     print(f"[{i:03d}] t={t:.3f}")
#     print(f"  action.hand = {np.round(action_hand, 4)}")
#     print(f"  obs.hand    = {np.round(obs_hand, 4)}")

#     # 可选：看误差
#     diff = action_hand - obs_hand
#     print(f"  diff        = {np.round(diff, 4)}")
#     print("-" * 60)

# print(N)

# # 夹爪数据可视化
# import pickle
# import numpy as np
# import matplotlib.pyplot as plt

# PKL_PATH = "/home/landau/basket_Data_0203/basket_Data_0203/episode_20260203_204233.pkl"
# # PKL_PATH = "/home/landau/Apple_0_255/apple0116/episode_20260116_164936.pkl"

# with open(PKL_PATH, "rb") as f:
#     episode = pickle.load(f)

# steps = episode["steps"]
# N = len(steps)

# t = np.arange(N)

# action_hand = np.array([s["action"]["hand_gripper"] for s in steps])
# obs_hand = np.array([s["obs"]["state"]["hand"] for s in steps])

# # ===== Figure 1 =====
# fig1 = plt.figure()
# plt.plot(t, action_hand[:, 0])
# plt.title("action.hand[0] (left gripper command)")
# plt.xlabel("frame")
# plt.ylabel("value")
# plt.grid(True)

# # ===== Figure 2 =====
# fig2 = plt.figure()
# plt.plot(t, action_hand[:, 1])
# plt.title("action.hand[1] (right gripper command)")
# plt.xlabel("frame")
# plt.ylabel("value")
# plt.grid(True)

# # ===== Figure 3 =====
# fig3 = plt.figure()
# plt.plot(t, obs_hand[:, 0])
# plt.title("obs.hand[0] (left gripper state)")
# plt.xlabel("frame")
# plt.ylabel("value")
# plt.grid(True)

# # ===== Figure 4 =====
# fig4 = plt.figure()
# plt.plot(t, obs_hand[:, 1])
# plt.title("obs.hand[1] (right gripper state)")
# plt.xlabel("frame")
# plt.ylabel("value")
# plt.grid(True)

# # ⚠️ 关键：只在最后调用一次conda activate polymetis-local
# plt.show()

import pickle
import cv2
import numpy as np
import time

PKL_PATH = "/home/landau/0604pinggai/episode_20260605_161126.pkl"
PLAY_HZ = 30

with open(PKL_PATH, "rb") as f:
    episode = pickle.load(f)

steps = episode["steps"]
dt = 1.0 / PLAY_HZ

print(f"Total frames: {len(steps)}")

for step in steps:
    for cam in ( "right","global","left"):
        cam_data = step["obs"]["camera"].get(cam, None)
        if cam_data is None:
            continue

        jpeg = cam_data["jpeg"]
        if jpeg is None:
            continue

        img = cv2.imdecode(
            np.frombuffer(jpeg, dtype=np.uint8),
            cv2.IMREAD_COLOR
        )
        if img is None:
            continue

        cv2.imshow(cam, img)

    key = cv2.waitKey(int(dt * 1000))
    if key & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
