# kxd_ops

天机 Marvin M6S Lite 的大小脑运行时，用来把瓦片拆装串成可检查、可局部恢复的技能链。

大脑负责任务理解、工艺复用、子任务分解、执行检查和异常恢复。小脑把感知、规划、控制分成三组工具。执行器先核对工具名、参数、末端配置和现场令牌，再决定下发；越界直接拦截，超时则回退并停住后续运动。

子任务下发和状态回传的字段是固定的：

- 下发：`task_id`、`subtask_id`、`skill_id`、`arm`、`end_effector`、`goal`、`preconditions`、`constraints`、`completion`、`params`、`depends_on`
- 回传：`phase`、`success`、`status`、`error_code`、`message`、`observations`、`pose_error`、`elapsed_s`、`recovery`、`tool_trace`、`errors`

换机械臂或末端只改 `configs/station_m6s_lite.yaml` 的 `arms`。左臂当前是大寰 RGD 旋转电爪，右臂是 RS00 电钻。控制工具如果写错末端，会被 `ee_mismatch` 拦住。

## 和现有程序的关系

感知仍是机器人上的 `kexuedao_deploy_20261111`：

```bash
cd /home/ubuntu/ganzhi/kexuedao_deploy_20261111
./start_vision.sh
```

控制器只有一条 UDP。拆螺丝的规划和执行就是机器人上的 `grasp_drill.py`，它运行期间自己占着这条连接。大脑不要再开第二个 SDK 连接；本地模型如果要看孔，走 HTTP 问工作站上的 vLLM，不占 UDP。MarvinPlatform 和 `robot_node` 也不能同时开。

```bash
cd /home/ubuntu/marvin/XRoboToolkit/XRoboToolkit-Teleop-Sample-Python
source scripts/marvin_env.sh
python scripts/hardware/grasp_drill.py --allow-large-move --execute
```

`configs/processes/tile_replace.yaml` 是原来的 15 段技能排练，不是上面整段程序的真机接管入口。需要按示教点分段时，使用 `--staged-tile`。

### 分段拆装与单 UDP

```bash
PYTHONPATH=src python3 -m kxd_ops run --staged-tile --mode plan
PYTHONPATH=src python3 -m kxd_ops run --staged-tile --mode simulate --output outputs/staged-tile-simulate
```

`--staged-tile` 以原有拆卸表和从真机核对过的工艺顺序为基础。托盘回程走 11 个点，在第 9 点释放；上孔预拧后先由右钻拧紧，再抓取下孔螺钉。上下各自走「持钉接近 → 确认入孔 → 预拧两圈 → 验证」，不同孔位不共用完成凭据。左爪只有在持钉、偏差方向已转换到工具坐标系、且允许纠偏时，才单次移动 2 mm；每次移动后都必须获取新观测。不确认入孔就不旋转。通信结果不明或预拧后缺少有效证据时，阻断下游，不盲目再转两圈。仿真内置上孔一次对位偏差，可在 `result.json` 里检查 `seat_screw_upper` 的 `corrections` 及工具调用顺序。

真机适配分两层：

- `remote/tile_stage_runner.py` 是放在机器人端的单段调用器。它只按配置调用已核对的驱动，按机器人用户加互斥锁；它自身不连 SDK。锁只约束经该调用器启动的段，不约束手工启动的整段脚本、MarvinPlatform 或 `robot_node`。切换到分段执行时，不能同时运行这些 UDP 客户端。
- `scripts/audit_tile_sources.py` 静态提取两个现场脚本的示教数据，生成 `robot-source/tile_source_profile.json`，不导入或运行原程序。已将调用器、数据和 `tile_station_check.py` 只读检查部署到 `/home/ubuntu/kxd_ops/tile_staged_v2`。新驱动仍需绑定单段运动和现场验收；`tile_station_check.py` 不是运动驱动，不应填入 `robot.tile_stage_driver`。
- 当前现场脚本 `play_left_arm.py` 跳过 1–20 点，且原旋转和进给合在一起，用绝对 4200° 目标，不能当作入孔后相对预拧两圈。左相机 `workbench` 给的是工作台孔位；`grasp` 的 `held` 只能辅助确认持钉，不能确认已入目标孔。2026-12-10 真机感知检查中，左臂与头部话题存在，右臂话题缺失。

驱动接口：接收 `--request <JSON>`，以 `KXD_STAGE ` 开头回传一行 JSON。`describe` 按选中瓦片返回 `stages`（阶段 ID 到已实现操作的列表），不得上使能。`inspect` 返回最新 `observation_id` 和 `done`、`ready`；上/下孔同时返回 `hole`。纠偏还须提供 `safe_to_correct` 和标定后的 `offset_tool_mm`，预拧前检查 `seated`、完成后检查 `verified_turns`。`apply`/`correct` 用 `after` 绑定上一帧，驱动须再次核对目标、现场及当前关节、行程和速度边界。预拧圈数和入孔状态必须来自测量或设备反馈，不能由指令成功退出或 Qwen 文本直接代替。`inspect` 应读取 ROS 新结果/设备反馈，不能拿旧图代替；Qwen3.8-Flash-Next 仍是大脑的异常判断候选，不替代入孔互锁。

从工作站先运行只读真机检查。`ready: false` 时，下面的 `&&` 不会启动执行。配置驱动并绑定完所有阶段后，同一命令才会开始分段拆装（以第一块为例）：

```bash
cd /home/ubuntu/kxd/kxd_ops
read -rsp '机器人 SSH 密码: ' M6S_SSH_PASSWORD; printf '\n'
export M6S_SSH_PASSWORD
PYTHONPATH=src python3 -m kxd_ops tile-check --tile-index 1 &&
  PYTHONPATH=src python3 -m kxd_ops run --staged-tile --mode execute \
    --instruction '拆卸并安装第1块瓦片' --output outputs/staged-tile-live
unset M6S_SSH_PASSWORD
```

需要从机器人侧诊断三路 ROS 话题时，登录机器人后运行：

```bash
cd /home/ubuntu/ganzhi/kexuedao_deploy_20261111 && ./start_vision.sh
cd /home/ubuntu/marvin/XRoboToolkit/XRoboToolkit-Teleop-Sample-Python
source /opt/ros/humble/setup.bash
source scripts/marvin_env.sh
python /home/ubuntu/kxd_ops/tile_staged_v2/tile_station_check.py --vision
python /home/ubuntu/kxd_ops/tile_staged_v2/tile_station_check.py --sample-left workbench
```

运行时终端会打印当前阶段和回报。`Ctrl+C` 停止调度并关闭当前运动的心跳；机器人端调用器在收到 EOF 或连续 3 秒没有心跳时请求终止当前驱动。驱动不得把运动进程留在后台，收到 `SIGTERM` 要停末端并释放 SDK。软件请求不等于控制器已经停稳，须当场确认；紧急情况使用硬件急停。

### 只测安装第 21 点及以后

`--install-from-21` 使用同一大小脑分层调度，但不执行拆卸、取放瓦片和安装第 1–20 点。现场须已放好待装瓦片。工艺从左臂第 21 点开始，处理上孔左爪预拧，走第 22–24 点，再由右臂拧紧上孔；之后才处理下孔并让右臂回观察位。不会启动 `play_left_arm.py`。

```bash
cd /home/ubuntu/kxd/kxd_ops
PYTHONPATH=src python3 -m kxd_ops run --install-from-21 --mode simulate \
  --instruction '从第21点测试安装第1块瓦片' --output outputs/install-from-21-simulate
```

工作站真机入口（当前只会完成只读预检，驱动尚未绑定）：

```bash
cd /home/ubuntu/kxd/kxd_ops
(
  read -rsp '机器人 SSH 密码: ' M6S_SSH_PASSWORD; printf '\n'
  export M6S_SSH_PASSWORD
  PYTHONPATH=src python3 -m kxd_ops tile-check --install-from-21 --tile-index 1 &&
    PYTHONPATH=src python3 -m kxd_ops run --install-from-21 --mode execute \
      --instruction '从第21点测试安装第1块瓦片' --output outputs/install-from-21-live
)
```

机器人端使用上面的感知和话题诊断命令，无需另起 UDP 控制程序。安装入口不要求拆卸或取放瓦片的绑定；以 `unbound_operations` 中的阶段为准。仍需绑定安装所用的单段运动、入孔/预拧验收，并确认左右腕感知在线。

### `play_left_arm_right.py` 安装视觉闭环

`--install-right` 为另一条固定工艺，使用 `robot-source/install_right_profile.json` 记录的现场脚本版本和示教数据。不会启动原安装程序。第 21 点之后先抓 4 号螺钉并通过 40 mm 检查，再到左腕瓦片观察位。工作站保存左腕编号结果图 `left-tile-candidates-*.jpg` 并请操作员选编号（`0` 重新识别，`q` 退出）。不从指令取瓦片编号，也不默认第 1 块。选定实体后，依次处理上孔、第 22–24 点、右臂上孔、1 号螺钉下孔、左臂让位和右臂下孔。右腕和下孔复识必须关联到同一实体，不按各自的结果编号重新选择。

- 抓取：第 4/1 号螺钉各自沿原路径调整、竖直抬升 40 mm 后才用左腕拍照。明确空夹才回同一抓取位，重抓并抬回原检查点。看不清则停止，不按空夹处理。
- 塞入：左爪用左腕图，右钻用右腕图。明确未塞入才允许无旋转轴向退出；退出到安全间隙后，逐次取新图并按已标定的原孔轴/新观测修姿，再试插、重新拍摄。右钻还需要实际量测的轴夹角和横向偏差，图像判定不能直接代替同轴。视觉模型只给确认/否定/不确定，不给坐标或轨迹。
- 每段最多 2 次重抓或复插、最多 3 步修姿；遮挡、过期图像、目标不一致、越界或运动结果不明均停止。原右钻程序在孔外 17/18 mm 等待人工 `TURN`，然后边转边进给；**这些旧点不是已入槽位**，不作为放行条件。

```bash
cd /home/ubuntu/kxd/kxd_ops
PYTHONPATH=src python3 -m kxd_ops run --install-right --mode simulate \
  --instruction '按左腕感知选择瓦片后安装' --output outputs/install-right-simulate
PYTHONPATH=src python3 -m kxd_ops install-vision-check --kind grasp --image /path/to/checkpoint.jpg
```

后一个命令把现有 JPEG 发给工作站配置的 Qwen3.8-Flash-Next，不触发相机、不动机械臂。`--kind` 可用 `grasp`、`left_seat`、`right_seat` 或 `alignment_view`。

整套真机入口：机器人端启动 `./start_vision.sh`，并确认两只腕部相机的话题在线。工作站部署并启动：

```bash
cd /home/ubuntu/kxd/kxd_ops
bash scripts/deploy_install_right_point21.sh --full
(
  read -rsp '机器人 SSH 密码: ' M6S_SSH_PASSWORD; printf '\n'
  export M6S_SSH_PASSWORD
  PYTHONPATH=src python3 -m kxd_ops tile-check --install-right &&
  PYTHONPATH=src python3 -m kxd_ops run --install-right --mode execute \
    --instruction '按左腕感知选择瓦片后安装' --output outputs/install-right-live
)
```

完整驱动复用经摘要校验的原脚本示教、运动学和末端常量，不调用原脚本的 `main`，不使用原脚本的 `TURN` 或人工编号循环。新驱动按第 21 点后的阶段获得单一 UDP 控制权，显式执行抓钉、预拧和右钻动作；右钻的未通电试入深度不超过旧脚本的最深进给点。出现目标不唯一、图像无效、同轴/退出条件不满足、通信不确定或设备保护时停止。两个腕部相机曾验证话题上线；实际工位的塞入画面、标定误差与拧紧结果尚未据此验收。

只调试第 21 点的真机接管时，在工作站执行：

```bash
cd /home/ubuntu/kxd/kxd_ops
bash scripts/deploy_install_right_point21.sh
(
  read -rsp '机器人 SSH 密码: ' M6S_SSH_PASSWORD; printf '\n'
  export M6S_SSH_PASSWORD
  PYTHONPATH=src python3 -m kxd_ops tile-check --install-right-point21 &&
  PYTHONPATH=src python3 -m kxd_ops run --install-right-point21 --mode execute \
    --instruction '仅验证左臂第21点' --output outputs/install-right-point21-live
)
```

部署不运动；第二段命令只动左臂到第 21 点，不改夹爪、不抓钉、不动右臂。退出原整段程序或其他控制器 UDP 客户端，现场确认起点附近的路径净空。驱动要求左爪已初始化、空夹并接近原第 21 点开爪状态（4° / 1000），任一关节距示教点超过 20° 会拒绝；若已在点位误差范围内，直接报告到位而不重复移动。`Ctrl+C` 取消调度及运动心跳。停止或拒绝的具体状态可在 `outputs/install-right-point21-live/result.json` 查看。

选砖协议：选择前的 `tile_index` 为 `null`。`right_install_select_tile` 的 `inspect` 回传左腕本次检测的 `observation_id`、`fresh_frame`、`at_rest`、编号标注图 `annotated_jpeg_b64` 和 `candidates`（每项有 `index`、这一实体可跨相机关联的 `target_id`，可附 `label`）。选择后每个请求携带 `tile_index`、`target_id`、`selection_observation_id`。驱动不得把 `tile_index` 直接当右腕的列表索引；跨相机和下孔复识必须回传同一 `target_id` 及 `target_matched: true`，无法建立对应关系则停止。

驱动补充协议：所有新阶段使用 `right_install_` 前缀。视觉 `inspect` 回传 `camera`（`left`/`right`）、`tile_index`、`hole`、`pose_phase`（`lift_40` / `at_insert` / `withdrawn` / `aligned`）、递增的 `frame_number`、`fresh_frame`、`at_rest`、`target_locked`、`jpeg_b64` 和 `observation_id`；抓取还须回传 `screw` 和实测 `at_lift_40`。`retry_grasp`、`retract`、`align_pose`、`reinsert` 各自只执行一个已审核动作并重新验证 `after`、当前位置和现场条件，且要求相应 `safe_to_*`。`geometry` 中的 `feed_axis_inward_base` 和 `retract_delta_base_mm` 必须同轴反向，且 `retract_holds_orientation` 必须为真。退出后检查 `axially_clear`；修姿、复插要校验绝对包络和带单位的修正量（`adjustment_mm`/`adjustment_deg`，上限均为 2），并报告 `alignment_ready`。右钻同轴由小脑根据同一标定基座坐标系的 `target_axis_inward_base`、`tool_axis_inward_base`、`target_point_base_mm` 和 `tip_point_base_mm` 计算：角度 ≤2°、横偏 ≤1 mm，这些是调度门槛，尚未现场验收。开始旋转必须重新核验 `vision_after` 对应的入孔观测仍适用于当下机械臂、目标和末端状态，不能盲目复用成功凭据。

## 运行

默认是规划。它使用仿真工位核对整条技能链，不连接机器人。

```bash
cd /home/ubuntu/kxd/kxd_ops
PYTHONPATH=src python3 -m kxd_ops run --mode plan --scripted-vlm
```

闭环排练会让脚本化的视觉模型先判定钻头没塞进孔，再接受一次 2 mm 微调：

```bash
PYTHONPATH=src python3 -m kxd_ops run --mode simulate
```

`execute` 会连接机器人并允许 2 mm 塞入微调。登录密码放在环境变量 `M6S_SSH_PASSWORD`，不要写进配置或命令行。控制器地址是 `192.168.1.190`，机器人电脑是 `192.168.31.69`。软件停机只终止当前远程命令，不能代替机器人上的急停旋钮。

大脑的任务理解、分解走 `http://192.168.31.123:8000/v1` 上的 `Qwen3.8-Flash-Next`，只收文字。感知、规划和执行检查看图时走本机 Qwen3-VL，不进机器人进程。`plan` 和 `simulate` 仍用规则和脚本，不会打到这两台服务。`execute` 才接入它们。本机环境名是 `vllm`：Python 3.12、PyTorch 2.8.0（CUDA 12.8）、vLLM 0.11.0。

`--spotter` 采用 [Spotter](https://github.com/zqc3117/Spotter) 的监督方式：小脑继续执行，筛查器只看当前段的状态，不读取仿真器里的隐藏成功信号。一次失败由小脑重试当前段；连续两次失败后，大脑才调用一次，并按 `configs/spotter_lessons.yaml` 里的课程做短修复。越界、超时和急停不交给模型改判。正常完成的阶段不会调用裁判。大脑请求带 `enable_thinking: false`，避免思考过程占满 128 个 token。

对照 Demo 在 `outputs/demos/spotter_brain.mp4`：左边是策略单独抓空，右边在连续两次筛查后才调用 Qwen3.8-Flash-Next，下降后再抓。画面上有机器人时间、执行/筛查/裁判时间线和裁判原话。

这张 RTX 5090 Laptop 的固件不允许修改 95 W 功耗上限，驱动也不显示 `GPU Locked Clocks`。启动前把核心频率锁在 180–600 MHz。脚本看到当前 Graphics 不超过 600 MHz 才加载模型，并且不再捕获 CUDA graph。

```bash
sudo nvidia-smi -pm 1
sudo nvidia-smi -lgc 180,600
conda activate vllm
bash /home/ubuntu/kxd/kxd_ops/scripts/serve_qwen3vl.sh
```

服务在 `127.0.0.1:8085`，模型名是 `Qwen3-VL-4B-Instruct`。权重目录是 `/home/ubuntu/kxd/EmbodiedSkills/models/Qwen3-VL-4B-Instruct`。

```bash
PYTHONPATH=src python3 -m kxd_ops brain-check
PYTHONPATH=src python3 -m kxd_ops vlm-check
PYTHONPATH=src python3 -m kxd_ops vlm-check --image /tmp/grasp_drill_seat_上.jpg
```

真机时，这台工作站跑 vLLM 和 `kxd_ops`。机器人负责相机和控制器。`execute` 里本地模型自己看上下孔：没塞进就让右臂末端沿工具坐标挪 2 mm，再看，直到模型判断塞进，或达到 8 次安全上限。先确认双臂在位置模式或下伺服，并且没有 MarvinPlatform、`robot_node` 占用控制器。

```bash
PYTHONPATH=src python3 -m pytest -q
```
