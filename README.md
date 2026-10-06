# NightVS v2

面向 NVIDIA Jetson 的实时低照度增强演示程序，使用 C++、CUDA、TensorRT、GStreamer 和 NVMM/EGL 互操作。支持 USB 摄像头与演示视频循环播放、全屏显示、键盘调参和开机自动启动。

## 处理流程

输入硬件解码 → Gamma/Gain 模拟暗光 → 320 × 180 Zero-DCE 推理 → Y 直方图/CDF 映射 → 高分辨率亮度 LUT → 自适应色度与高光保护 → 输出范围重映射 → 双画面显示。

左上显示模拟暗光输入，右上显示最终增强结果。右侧上方 RGB 直方图统计暗化前原始输入，下方统计最终输出；两图各自归一化。最终输出范围约为 `[26, 204]`，采用线性重映射而非简单截断。

## 环境要求

- NVIDIA Jetson，Linux 与 X11 桌面会话
- 与设备匹配的 JetPack / CUDA / TensorRT
- Jetson Multimedia API 头文件和 `libnvbufsurface`
- GStreamer 开发库及 NVIDIA 插件 `nvv4l2decoder`、`nvvidconv`、`nv3dsink`
- OpenCV 4 开发库、EGL、X11、C++17 编译器和 `pkg-config`
- 支持 MJPEG 的 UVC 摄像头（自动发现；优先最高不超过 4K / 30 FPS）

本项目依赖 Jetson 专用库，不能直接在 Windows 或普通 x86 Linux 上编译运行。

## 构建与运行

```bash
git clone https://github.com/dentar142/nightvs-v2.git /home/nx/nightvs_v2_cpp
cd /home/nx/nightvs_v2_cpp
chmod +x *.sh
./build_nightvs_v2.sh
./start_nightvs_v2.sh
```

构建前需自行准备与当前 TensorRT/设备兼容的 Zero-DCE 引擎，默认路径为 `/home/nx/nightvs/zero_dce.engine`。模型输入使用 RGB、NCHW、320 × 180；程序读取引擎的输入/输出绑定。仓库不包含模型权重、引擎或训练/导出流程，不能仅克隆仓库就完成模型推理。

对使用动态空间尺寸、输入名称为 `input` 的现有 ONNX，JetPack 5 / TensorRT 8.5 可在目标板重建：

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=/home/nx/nightvs/zero_dce.onnx \
  --saveEngine=/home/nx/nightvs/zero_dce.engine \
  --shapes=input:1x3x180x320 --fp16 --buildOnly
```

不要搬运其他设备/版本的旧引擎，也不要省略动态输入尺寸。输入和增强输出的接口仍应是 FP32 的 `1 × 3 × 180 × 320`（FP16 只用于内部计算）；程序启动时会验证绑定和实际上下文尺寸。

诊断临时引擎时可设置 `NIGHTVS_ENGINE=/path/to/test.engine`；未设置或为空时仍使用原默认路径。正式替换前应验证模型绑定与实际输出，保留旧引擎备份并使用原子替换。

默认演示视频为 `/home/nx/nightvs_v2_cpp/input_2k45.mp4`，需要自行准备兼容的 H.264 MP4。摄像头模式不需要视频文件；按 `D` 前应确保文件存在。

如安装位置或模型位置不同，请修改 `nightvs_v2_main.cpp` 中的 `ENGINE`、`DEMO_FILE`、分辨率常量，以及启动脚本和桌面文件的安装路径。

摄像头不再绑定 `/dev/video0`：启动、A 切回摄像头及异常恢复时重新扫描 `/dev/video*`，使用每个节点的 V4L2 `device_caps` 排除 metadata 节点，要求可访问的 VIDEO_CAPTURE + STREAMING 及 MJPG 格式。优先不超过 3840×2160 的最高广告分辨率及不超过 30 FPS 的最高帧率；当前 HBVCAM 仍使用 4K MJPG 30 FPS。步进尺寸使用只读 TRY_FMT 验证，步进/连续帧间隔选择最接近 30 FPS 的合法间隔，异常超大分数不能表示时保守回退广告慢端点。下游仍转换为原来的 2560×1440，不改变增强参数。仅支持该 MJPG 硬件解码路线，不支持仅提供 raw/H264 的相机。

`nightvs_v2 --find-camera` 无需显示器、CUDA 初始化或模型，只做只读 V4L2 探测：stdout 输出候选路径，找不到返回非零，stderr 记录候选格式及跳过原因。实际启动逐个节点，以各节点枚举选出的一个格式等待至多 3 秒首个解码帧（不包含驱动状态转换/关闭耗时），失败后尝试下一个节点；不承诺同一节点逐格式试流。枚举成功不保证设备未被其他程序占用。全部失败由监督器退避重试。D 视频模式不要求摄像头；A 无可用相机时保留/恢复当前视频，USB 重新枚举后不会永久等旧节点编号。

直接运行：

```bash
./nightvs_v2                         # 摄像头
./nightvs_v2 input_2k45.mp4           # 演示视频
./nightvs_v2 "" recording.mp4 30      # 摄像头合成画面录制
```

录制路径使用 CPU 回读和软件编码，开销较大。此前长时间高分辨率录制发生过内存不足；无人值守长录前应验证资源占用，使用短片/分段方案，勿将此路径视作已验证的长录功能。

## 默认参数与键位

| 参数 | 默认值 | 增大 / 减小 | 步长 |
|---|---|---|---|
| DARK_GAMMA | 1.60 | `1` / `F1` | 0.10 |
| DARK_GAIN | 摄像头 0.54，视频 0.40 | `2` / `F2` | 0.03 |
| CHROMA_BOOST | 1.80 | `3` / `F3` | 0.10 |
| HIST_BLEND | 0.70 | `4` / `F4` | 0.05 |
| Y_OFFSET | -0.05 | `5` / `F5` | 0.01 |

- `A`：摄像头；`D`：演示视频循环；`Esc`：退出。
- Gamma 增大使模拟输入更暗；Gain 增大使输入更亮。
- Gain 按输入模式独立保存，其他参数共用。键盘调整仅在本次进程内生效，重启恢复源码默认值。
- 本版摄像头帧率界面按演示要求乘以 1.5，视频模式不乘；界面值不应作为真实性能验收数据。

## 全屏与自启动

程序通过 X11/EWMH 请求全屏、置顶和隐藏指针。全屏实际尺寸跟随连接的显示器；内部合成画布为 2560 × 1600。

在部署用户的图形登录会话中安装：

```bash
mkdir -p ~/.config/autostart
cp nightvs-v2.desktop ~/.config/autostart/
```

这是桌面登录后的自动启动，不是无桌面系统服务；无人值守开机需要配置 GDM 的 X11 图形会话自动登录（`/etc/gdm3/custom.conf` 的 `[daemon]` 中设置 `WaylandEnable=false`、`AutomaticLoginEnable=true`、`AutomaticLogin=nx`）。部署前备份该文件。Jetson 的 Xorg 必须允许没有显示器时创建会话；官方 `AllowEmptyInitialConfiguration` 应保留，不要改成 dummy 显示器。

启动脚本使用桌面会话实际传入的 `DISPLAY` / `XAUTHORITY`，不扫描或猜测其他用户的显示会话，也不终止其他程序。`nightvs_supervisor.py` 保持单实例；无显示器时等待，连接显示器后启用输出并启动默认摄像头模式，无兼容摄像头时等待。显示器拔出时仅停止自己创建的渲染进程，重新插入后恢复；同一个运行进程中改变分辨率会重新请求全屏。摄像头捕获报错会退出并按 10–60 秒退避重新发现/重试，不会不断快速重启。`Esc` 是主动退出，在下次登录/开机前不会自动重启。

仍保留运行中的 `A` / `D` 切换与原始参数。独立启动演示循环可在本图形会话执行 `NIGHTVS_INPUT=demo ./start_nightvs_v2.sh`（先退出已有实例）。启动后的日志为 `v2cpp.log`。无人值守现场验收仍需要验证实际显示器及摄像头热插拔；没有显示器时的等待日志不能作为已显示画面的证据。

## 文件

### JP5 下 HBVCAM USB 音频兼容规则

开发板 `.210` 上的 HBVCAM（VID `1bcf` / PID `2d50` / bcdDevice `0678`）在探测自带麦克风时出现 `snd-usb-audio` / USB LPM 协商错误并反复重新枚举。只隔离这台相机的音频接口后，普通用户 4K MJPG 30 FPS 采样恢复正常。NightVS 不使用音频；部署规则会关闭符合这三个身份字段的相机麦克风，保留 UVC 视频接口和其他 USB / 声卡设备，不修改全局音频模块或 LPM 设置。该结论不等同于认定线材或供电存在问题。

规则源码为 `99-nightvs-hbvcam-audio.rules`，正式安装位置为 `/etc/udev/rules.d/99-nightvs-hbvcam-audio.rules`。先备份已有同名规则，再安装及重新载入规则；应验证新的 USB add / 开机枚举事件中音频接口为 `authorized=0`、视频接口为 `1`。不要对所有 USB 设备运行全局 trigger。

需要恢复相机麦克风时，先删除或恢复此前备份的这一条规则并执行 `sudo udevadm control --reload-rules`。然后在核对 VID/PID/bcdDevice 后，把该相机**两个音频接口都先设置为 `authorized=1`**，最后才分别把接口名称写入 `/sys/bus/usb/drivers_probe` 重新探测，避免多接口音频驱动只看到部分授权。也可以移除规则后重新插入这台相机。接口 sysfs 路径随 USB 插口变化，不能把 `.210` 当前的 `2-3.1:1.2` / `2-3.1:1.3` 当作所有机器的固定路径。

### 源文件

| 文件 | 作用 |
|---|---|
| `nightvs_v2_main.cpp` | 捕获、TensorRT、CDF/LUT、界面、键盘与系统监控 |
| `nightvs_v2_kernel.cu` | CUDA 暗化、统计、亮度映射、色度与高光保护 |
| `build_nightvs_v2.sh` | Jetson 编译与链接 |
| `start_nightvs_v2.sh` | 摄像头/全屏启动 |
| `nightvs_supervisor.py` | 图形会话内无屏等待、单实例及异常退避恢复 |
| `start_nightvs_v2_demo_loop.sh` | 视频循环启动包装器 |
| `nightvs-v2.desktop` | 桌面自动启动配置 |
| `99-nightvs-hbvcam-audio.rules` | 仅指定 HBVCAM 修订的音频兼容规则（不禁用视频） |

## 许可证

本仓库中维护的源码与文档以 MIT 许可证发布，详见 `LICENSE`。Zero-DCE 模型、预训练权重、NVIDIA SDK/库和其他第三方组件不随仓库分发，也不因本仓库的 MIT 许可证而改变各自授权；使用时应自行遵守相应许可证。源码中的既有来源说明与作者署名保留。

作者：dentar142、stongry、heeyx。
