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
- 支持 3840 × 2160、MJPEG、30 FPS 的 UVC 摄像头（默认 `/dev/video0`）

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

默认演示视频为 `/home/nx/nightvs_v2_cpp/input_2k45.mp4`，需要自行准备兼容的 H.264 MP4。摄像头模式不需要视频文件；按 `D` 前应确保文件存在。

如安装位置、摄像头格式或模型位置不同，请修改 `nightvs_v2_main.cpp` 中的 `ENGINE`、`CAM`、`DEMO_FILE`、分辨率常量，以及启动脚本和桌面文件的安装路径。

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

这是桌面登录后的自动启动，不是无桌面系统服务；无人值守开机需要配置图形会话自动登录。启动脚本会关闭屏保/DPMS，并停止已知旧演示进程以避免窗口冲突。部署到其他机器前应检查脚本中的进程终止规则。

## 文件

| 文件 | 作用 |
|---|---|
| `nightvs_v2_main.cpp` | 捕获、TensorRT、CDF/LUT、界面、键盘与系统监控 |
| `nightvs_v2_kernel.cu` | CUDA 暗化、统计、亮度映射、色度与高光保护 |
| `build_nightvs_v2.sh` | Jetson 编译与链接 |
| `start_nightvs_v2.sh` | 摄像头/全屏启动 |
| `start_nightvs_v2_demo_loop.sh` | 视频循环启动包装器 |
| `nightvs-v2.desktop` | 桌面自动启动配置 |

## 许可证

本仓库中维护的源码与文档以 MIT 许可证发布，详见 `LICENSE`。Zero-DCE 模型、预训练权重、NVIDIA SDK/库和其他第三方组件不随仓库分发，也不因本仓库的 MIT 许可证而改变各自授权；使用时应自行遵守相应许可证。源码中的既有来源说明与作者署名保留。

作者：dentar142、stongry、heeyx。
