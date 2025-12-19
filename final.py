import mujoco
import mujoco.viewer
import time
import numpy as np
import math

# ---------------- 調參區域 (User-Tunable) ----------------
MODEL_PATH = 'C:\\Users\\asus\\Downloads\\mujoco_course\\crazydog_urdf\\urdf\\scene.xml'

NUM_MOTOR = 6 
simulation_dt = 0.002  # 建議 500Hz，物理較穩定

# 1. 基礎姿勢 (讓大腿小腿保持僵硬)
# 這裡把輪子的 Kp/Kd 設為 0，因為我們會手動計算輪子扭力
base_target_dof_pos = np.array([1.27, -2.127, 0.0, 1.27, -2.127, 0.0])
base_kps = np.array([80.0, 80.0, 0.0, 80.0, 80.0, 0.0])  # 大腿小腿要硬 (Stiff)
base_kds = np.array([3.0, 3.0, 0.0, 3.0, 3.0, 0.0])      # 阻尼
base_target_dof_vel = np.zeros(NUM_MOTOR)

# 2. 平衡控制器參數 (Balance Controller)
# 如果機器人倒下卻反應太慢 -> 加大 Kp
# 如果機器人瘋狂震盪 -> 加大 Kd 或 減小 Kp
# balance_kp = 35.0  # 根據傾角給扭力 (P term)
# balance_kd = 1.2   # 根據角速度給阻尼 (D term)

balance_kp = 10.0  # 先改小一點
balance_kd = 0.5   # 先改小一點
# ------------------------------------------------

def pd_control(target_q, q, kp, target_dq, dq, kd):
    return (target_q - q) * kp + (target_dq - dq) * kd

def get_pitch_from_quat(quat):
    """從四元數計算 Pitch 角度 (簡化版，假設無大幅度 Roll/Yaw)"""
    w, x, y, z = quat
    # Pitch 是繞 Y 軸旋轉，公式依據旋轉矩陣推導
    t2 = +2.0 * (w * y - z * x)
    t2 = +1.0 if t2 > +1.0 else t2
    t2 = -1.0 if t2 < -1.0 else t2
    pitch = math.asin(t2)
    return pitch 

# Load model
model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    # 確保初始狀態正確
    mujoco.mj_step(model, data)
    viewer.sync()
    
    while viewer.is_running():
        step_start = time.time()

        # --- 1. 獲取感測器數據 ---
        q_sensed = data.sensordata[:NUM_MOTOR].copy()
        dq_sensed = data.sensordata[NUM_MOTOR:NUM_MOTOR + NUM_MOTOR].copy()
        
        # 獲取 Base Link 的姿態 (假設 XML 裡的 IMU 或是直接讀取 root body)
        # 這裡直接讀取 qpos 的前幾個值 (Freejoint: pos x3, quat x4)
        base_quat = data.qpos[3:7] 
        base_pitch = get_pitch_from_quat(base_quat)
        
        # 獲取 Base Link 的角速度 (Freejoint vel: lin x3, ang x3)
        # MuJoCo 的 qvel順序是 [vx, vy, vz, wx, wy, wz] (在 local frame)
        base_pitch_vel = data.qvel[4] # y-axis angular velocity

        # --- 2. 計算平衡扭力 (核心算法) ---
        # 公式： Torque = -(Angle * Kp + AngularVel * Kd)
        # 負號的意思是：如果身體向前傾 (+Pitch)，輪子要向前轉 (-Torque 或 +Torque 視馬達方向)
        # 這裡假設你的輪子 axis="0 1 0"，向前轉通常需要負扭力(或正扭力，需測試)
        
        # *** 重要 Debug *** : 如果機器人加速倒下，請把下面的負號拿掉
        wheel_torque = (base_pitch * balance_kp + base_pitch_vel * balance_kd)

        # --- 3. 計算關節控制力 ---
        tau = pd_control(base_target_dof_pos, q_sensed, base_kps, 
                         base_target_dof_vel, dq_sensed, base_kds)
        
        # --- 4. 覆蓋輪子的扭力 ---
        # 假設 Index 2 和 5 是輪子 (L_wheel, R_wheel)
        tau[2] = wheel_torque
        tau[5] = wheel_torque

        # --- 5. 執行模擬 ---
        data.ctrl[:NUM_MOTOR] = tau
        model.opt.timestep = simulation_dt
        mujoco.mj_step(model, data)
        viewer.sync()

        # 時間同步
        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)