# nav — 舵轮底盘导航工具包

纯 Python 的 **A\* 全局规划 + acados MPC 路径跟踪**，主逻辑 `import` 即用，**不依赖 ROS**。

```
你的目标点 (x, y, yaw)
        ↓
   A* 栅格规划 + 路径平滑（拉直 → 圆弧倒角 → 重采样）
        ↓
   速度剖面 v(s)（按曲率 / 通道宽度限速）
        ↓
   acados MPC 跟踪 → 每帧输出 (vx, vy, wz)
```

三阶段状态机：`平移(TRACK)` → `原地自转(ALIGN)` → `到点(ARRIVED)`。
底盘车头锁死（`ω ≡ 0`），靠四轮独立转向角 `α` 实现全向移动。

---

## 一、安装

```bash
pip install numpy scipy pyyaml casadi acados_template
```

首次运行会在**当前工作目录**生成 `c_generated_code/` 和 `mpc_ocp.json`（acados 编译求解器，约 1.4 s），之后走缓存。

> `c_generated_code/` 与工作目录绑定，建议固定在同一目录启动主逻辑，否则每次换目录都会重编。

---

## 二、最小用法

```python
from nav import Navigation

# ① 初始化（约 1.4 s，程序启动时做一次）
nav = Navigation(map_yaml='maps/rc2027.yaml')

# ② 设目标 —— 只在目标变化时调，不要每帧调（见 §五）
ok = nav.set_goal(x, y, yaw, pose=(cur_x, cur_y, cur_yaw))
if not ok:
    print('不可达：', nav.last_error)

# ③ 每帧喂位姿、取速度
cmd = nav.update(cur_x, cur_y, cur_yaw)
if cmd is None:
    print('到达并停稳')          # nav.phase == 'ARRIVED'
else:
    vx, vy, wz = cmd
    send_to_chassis(vx, vy, wz)
```

`update()` 返回的 **`(vx, vy)` 是世界系速度**，`wz` 是角速度（车头锁死时通常为 0）。

---

## 三、参数

### 车体与静态膨胀

| 参数 | 默认 | 含义 |
|---|---|---|
| `car_length` / `car_width` | 0.60 / 0.60 m | 车体外廓 |
| `car_sweep_radius` | 0.424 m | 外接圆 = `hypot(L,W)/2` |
| `inscribed_radius` | 0.45 m | 小于此距离 → 不可通行（`LETHAL`） |
| `inflation_radius` | 0.90 m | 大于此距离 → 无代价 |

`inscribed_radius` 是「车体最坏朝向下的外接圆半径」，**不是车宽一半**。设大了会把连通区域切碎导致 A\* 无解，设小了车体会侵入障碍——换场地要重新标定。

### 速度

| 参数 | 默认 | 含义 |
|---|---|---|
| `ref_speed` / `speed_wide` | 4.0 m/s | 直道最高速 |
| `speed_min` | 1.20 m/s | 弯道速度下限 |
| `lat_acc_max` | 7.0 m/s² | 横向加速度上限 |
| `k_steer_limit` | 3.4 | `v <= k·R` |
| `dalpha_max` | 6.0 rad/s | 转向速率上限，**必须与 MPC 的 `dα` 约束一致** |
| `dv_max` | 3.0 m/s² | 制动能力，**必须与 MPC 的 `dv` 约束一致** |
| `speed_lookahead` | 2.4 m | 取 `[s, s+它]` 区间内的最小限速 |

### 路径平滑

| 参数 | 默认 | 含义 |
|---|---|---|
| `smooth_loss` | 0.03 m | 允许比原路径再贴墙多少 |
| `smooth_radius` | 0.35 m | 圆弧半径，放不下时自动缩 |
| `smooth_adaptive` | 0.58 m | 折点余量小于它就不倒角（窄区保护） |

平滑失败时**整条回退 A\* 原样**。没有开关，永远开启。

### MPC

| 参数 | 默认 | 含义 |
|---|---|---|
| `mpc_dt` | 0.01 s | **必须等于主逻辑的实际调用周期** |
| `mpc_horizon` | 175 | 预测 1.75 s |
| `v_max` | 5.0 m/s | 输出限幅 |

改 `W` / `dα` / `n_horizon` 后必须重编 acados：

```bash
rm -rf c_generated_code mpc_ocp.json
python3 -c "from nav import Navigation; Navigation('maps/rc2027.yaml')"
```

---

## 四、接口

### `Navigation(map_yaml, **参数)`

构造参数见 §三。

### `set_goal(x, y, yaw, pose=None, is_replan=False) -> bool`

规划到目标。`False` = 不可达，原因见 `nav.last_error`。

- `pose` 省略时用上次 `update()` 的位姿
- `is_replan=True` 表示「障碍挡路触发的重规划」，**不是新任务**——不重置速度状态、不触发起步对齐窗口

### `update(x, y, yaw) -> (vx, vy, wz) | None`

喂位姿拿速度。返回 `None` = 已到达并停稳。单帧约 1.3 ms。

`update()` 内部可能在障碍挡路时**同步触发重规划**（A\* + 平滑 70~150 ms 阻塞），这段时间控制输出冻结。

### `cancel() -> None`

放弃当前目标，回到 `IDLE`。

### 只读属性

| 属性 | 说明 |
|---|---|
| `nav.phase` | `IDLE` / `TRACK` / `ALIGN` / `ARRIVED` |
| `nav.blocked` | 是否被障碍堵死 |
| `nav.last_error` | 最近一次 `set_goal` 失败原因 |
| `nav.last_lateral` | 横向偏差 [m]，正 = 偏左 |
| `nav.path_version` | 每次规划 +1，可用来检测重规划 |
| `nav.path` / `nav.raw_path` | 平滑后 / A\* 原始路径 |

---

## 五、⚠ 与主逻辑对接的三条铁律

这三条都是实车上踩过的坑。

### ① 不要每帧调 `set_goal`

`set_goal` 是「新任务」语义，每次调用都会：

```python
self.mpc.last_aug_state = np.zeros(3)    # v / α / ω 全部清零
self.mpc.startup_hold = (...)            # 触发 0.10 m/s 的起步对齐窗口
self._phase = TRACK
```

`v` 被清零后受 `dv = 3.0 m/s²` 约束，每步只能加速 `3.0 × dt`。若每帧都调，速度永远爬不上去：

| 调用方式 | 实测稳态速度（dt=0.01） |
|---|---|
| 只设一次 | **2.07 m/s** |
| 每 100 帧重设 | 1.04 m/s |
| 每 20 帧重设 | 0.32 m/s |
| **每帧重设** | **0.03 m/s** ← 超龟速 |

正确写法：

```python
if goal != self._last_goal:
    nav.set_goal(*goal, pose=pose)
    self._last_goal = goal
```

### ② `mpc_dt` 必须等于实际调用周期

MPC 内部模型是 `x_{k+1} = x_k + v·dt`。`dt` 与实际周期不符时，速度会被系统性缩放：

| 设定 | 实际周期 | 稳态速度 |
|---|---|---|
| `mpc_dt=0.01` | 10 ms（100 Hz） | 2.07 m/s ✓ |
| `mpc_dt=0.01` | 50 ms（20 Hz） | 1.77 m/s |
| `mpc_dt=0.01` | 100 ms（10 Hz） | 1.29 m/s |

按 `dt = 1/实际频率` 传参。`asyncio.sleep()` 不保证精度，**建议实测一次循环周期**。

### ③ `ref_speed` 在新版里只是兜底

旧版（11.9）的车速由 `ref_speed` 直接决定；**新版改成由速度剖面 `v(s)` 决定**，`ref_speed` 只在剖面缺失时兜底。所以：

- 想让车跑快，调构造参数 `ref_speed`（= `speed_wide`），不是运行时改 `nav.ref_speed`
- 若发现车速恒等于某个小值，先打印 `nav.mpc.speed_profile is not None`

---

## 六、动态避障

```python
nav.enable_dynamic_obstacles = True     # 关掉后 set_scan / set_obstacle_points 直接 return
```

```python
def on_scan(msg):
    nav.set_scan(msg)        # sensor_msgs/LaserScan，车体系
```

**⚠ `set_scan()` 会忽略 `msg.frame_id`**，一律当作数据已在车体系。雷达不装在车体正中心时必须先做外参变换。

| 参数 | 默认 | 作用 |
|---|---|---|
| `dynamic_inflate_radius` | 0.40 m | 障碍周围按 `LETHAL` 处理的半径 |
| `block_threshold` | 0.30 m | 障碍距剩余路径多近才触发重规划 |
| `replan_interval` | 0.25 s | 最快重规划间隔 |
| `dyn_stop_gap` | 0.10 m | 净间隙 ≤ 此值 → 速度 0 |
| `dyn_full_gap` | 2.00 m | 净间隙 ≥ 此值 → 不限速 |

**约束：`block_threshold` 必须小于 `dynamic_inflate_radius`**，否则 A\* 刚绕开又判挡路，会陷入反复重规划。

没有雷达时可用 `nav.set_obstacle_points([(x,y), ...])` 注入世界坐标点。

---

## 七、坐标系

| 项 | 约定 |
|---|---|
| 世界系 | `map`，右手系，x 东、y 北 |
| 车体系 | x 前、y 左 |
| 角度 | 弧度，`atan2` 约定 |
| 输出 | `(vx, vy)` **世界系**速度 + `wz` 角速度 |

---

## 八、已知限制

1. **窄通道无法平滑** —— 通道余量小于外接圆时，那段保留 A\* 原折线。
2. **`inscribed_radius` 与场地绑定** —— 换场地必须重新标定。
3. **重规划同步阻塞** —— `update()` 里直接跑 A\*，70~150 ms 控制冻结。
4. **`α` 是纯积分** —— MPC 里的 `α` 是模型预测值，不是实测舵角，实车滞后/打滑会漂移。

---

## 九、目录

```
nav/
  navigation.py      主逻辑：规划、限速、状态机、动态避障
  astar.py           栅格 A*
  path_smooth.py     平滑：拉直 → 倒角 → 重采样
  map.py             nav2 格式地图加载与膨胀
  grid.py            栅格索引/坐标转换
  mpc_core/
    mpc_acados.py    MPC 建模与求解
    linear.py        路径参数化
maps/                地图（.yaml + .pgm）
  rc2027             比赛场地
  debug_arena_10m/20m  带 10 cm 围栏，实车调试推荐
  debug_empty_10m    纯空白，看无障碍时的行为
tests/
  check_names.py     语法 + 未定义名称检查
```

---

## 十、自检

```bash
python3 tests/check_names.py
python3 -c "from nav.map import load_map; load_map('maps/rc2027.yaml')"
```
