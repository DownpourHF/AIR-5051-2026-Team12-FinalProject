# AIR5021 Final Presentation Speaker Notes

建议总时长：约 6-8 分钟。  
Suggested duration: about 6-8 minutes.

使用方式：中文部分适合正式口播；英文部分可用于英文展示或回答老师追问。  
How to use: the Chinese version is written for natural delivery; the English version can be used for an English presentation or Q&A.

## Slide 1 - Title

**中文讲稿**  
大家好，我们的项目是 LLM-Guided Robotic Block Construction。我们希望让真实 Sagittarius 机械臂根据自然语言理解搭建目标，自动生成结构计划，并通过视觉识别、MoveIt 规划和安全执行器完成真实积木搭建。这里最重要的一点是：最终 demo 不是一个固定动作脚本，而是一个可以支持不同结构、颜色约束和恢复逻辑的安全搭建流程。

**English Script**  
Hello everyone. Our project is LLM-Guided Robotic Block Construction. The goal is to let a real Sagittarius robot arm understand a natural-language building task, generate a structure plan, and execute it through vision grounding, MoveIt planning, and a safety executor. The key point is that our final demo is not just a fixed motion script. It is a reusable safe-building pipeline that can support different structures, color constraints, and recovery behaviors.

## Slide 2 - Problem Framing

**中文讲稿**  
这个任务表面上是“让 LLM 控制机械臂搭积木”，但真正困难的是把语言计划可靠地落到真实硬件。真实系统里会遇到局部相机视野、颜色阈值重叠、单帧误检、MoveIt 规划失败、夹爪碰撞、设备权限等问题。所以我们的核心设计原则是：LLM 可以负责创造性规划，但任何真实硬件动作都必须被安全执行器验证和约束。

**English Script**  
At first glance, the task sounds like asking an LLM to control a robot arm to build blocks. But the real challenge is converting a language plan into reliable physical execution. In the real system, we faced local camera visibility, overlapping color thresholds, single-frame false detections, MoveIt planning failures, gripper collisions, and lab-PC permission issues. Therefore, our design principle is simple: the LLM can be creative in planning, but every physical action must be validated and constrained by a conservative safety executor.

## Slide 3 - System Architecture

**中文讲稿**  
系统从自然语言输入开始，LLM 输出受限的结构计划，而不是直接输出关节角或机械臂坐标。之后 safe validator 检查结构是否安全，比如是否有悬空块、放置顺序是否正确、颜色约束是否满足。执行阶段再通过 R 区视觉确认可用方块，并交给 MoveIt 做轨迹预检。也就是说，LLM 提议，安全执行器决定，真实机械臂只执行通过验证的动作。

**English Script**  
The system starts from natural language. The LLM outputs a constrained structure plan, not raw joint commands or Cartesian commands. Then the safe validator checks whether the structure is physically safe, for example whether there are floating blocks, whether the placement order is valid, and whether color constraints are satisfied. During execution, R-slot vision confirms usable blocks, and MoveIt performs trajectory preflight. In short, the LLM proposes, the safety executor decides, and the real robot only executes verified actions.

## Slide 4 - Dual-Host ROS Communication

**中文讲稿**  
我们还设计了双机 ROS 通讯方案。AI runtime、MCP server 和 Agent 可以运行在虚拟机或个人电脑上，而实验室电脑只负责 MoveIt、相机、串口和真实机械臂。这样做的好处是，API key、外网访问和 Python 依赖不一定要放在实验室电脑上。后来当实验室电脑权限满足时，这套架构也可以折叠成单机部署，所以系统既适合开发，也适合现场演示。

**English Script**  
We also designed a dual-host ROS communication setup. The AI runtime, MCP server, and agent can run on a VM or personal computer, while the lab PC handles MoveIt, the USB camera, serial access, and the real robot arm. This means API keys, internet access, and Python dependencies do not have to live on the hardware machine. When the lab PC has enough permissions, the same architecture can also collapse into a single-host deployment. So the system is flexible for both development and live demonstration.

## Slide 5 - LLM Planning Evidence

**中文讲稿**  
这一页展示的是机器人运动前生成的施工蓝图。LLM 会根据自然语言生成 safe plan，包括结构名称、层数、每层方块数量、颜色要求和放置顺序。Monitor 上显示计划理由和蓝图，让观众能看到机器人不是直接执行脚本，而是在行动前先生成一个可解释的施工方案。

**English Script**  
This slide shows the construction blueprint generated before the robot moves. Based on the natural-language request, the LLM generates a safe plan containing the structure name, layer count, number of blocks per layer, color requirements, and placement order. The monitor displays both the plan rationale and the blueprint. This makes the system more explainable: the audience can see that the robot first creates an interpretable construction plan before executing any motion.

## Slide 6 - Vision Grounding

**中文讲稿**  
视觉部分不是简单检测到颜色就抓取。我们用五点标定把 R 区图像坐标映射到机械臂世界坐标，并对候选方块编号、过滤和多帧确认。比如，一个候选必须在安全标定范围内，并且连续多帧检测稳定，才会进入抓取流程。这样可以减少颜色误检、候选漂移和越界抓取带来的风险。

**English Script**  
The vision module does not grasp a block just because a color blob is detected. We use five-point R-slot calibration to map image coordinates to robot-world coordinates. Then each candidate is numbered, filtered, and confirmed across multiple frames. For example, a candidate must be inside the calibrated safe region and remain stable across frames before it can be selected for grasping. This reduces risks from color false positives, candidate drift, and out-of-zone grasps.

## Slide 7 - Failure Recovery

**中文讲稿**  
这一页展示两个失败恢复场景。左边是颜色不足：如果计划要求某个颜色，但当前画面里没有这个颜色，系统会提示补块并等待，而不是自动换颜色继续。右边是方块超出安全区：即使视觉检测到了方块，如果它不在可抓取范围内，也会被过滤掉。这样系统在失败时会停止或重新观察，而不是盲目抓取。

**English Script**  
This slide shows two failure recovery scenarios. On the left, the requested color is missing. If the plan requires a certain color but that color is not visible, the system asks the user to refill and waits instead of silently substituting another color. On the right, a block is detected but lies outside the safe calibrated region, so it is filtered before planning. In failure cases, the system stops, waits, or reobserves instead of blindly grasping.

## Slide 8 - Contact-Aware Placement

**中文讲稿**  
真实搭建里，坐标准确只是第一步，夹爪和方块之间的接触更关键。我们测试了两种策略。上沿抓取让夹爪更少插入相邻方块之间，适合更密集放置，但释放时可能不够稳定。两段松爪会先轻微松开，再回到 approach 高度后完全松爪，适合贴近表面的稳定放置，但方块之间需要留一些空间。最终我们根据结构选择更稳的策略。

**English Script**  
In real block construction, accurate coordinates are only the first step. Contact between the gripper and blocks is equally important. We tested two strategies. Upper-edge grasping keeps the fingers from inserting too deeply between neighboring blocks, so it helps dense placement, but the final release can be less stable. Two-stage release opens slightly first, lifts back to the approach height, and then fully releases, which is very stable for surface placement, but needs some spacing between blocks. We choose the strategy based on the target structure.

## Slide 9 - Additional Technical Innovations

**中文讲稿**  
除了前面展示的核心流程，我们还做了多轮 LLM 修改、动态补块、颜色冲突去重和 runtime state 可解释通道。比如用户可以说“改成 Y 方向”或“顶层用蓝色”，系统会基于上一轮计划重新规划。runtime_state.json 会持续把阶段、候选编号、抓取点、恢复状态和蓝图传给 monitor，让整个执行过程更透明。

**English Script**  
Beyond the core pipeline, we implemented multi-round LLM editing, dynamic refill mode, color-conflict deduplication, and an explainability channel through runtime state. For example, the user can say “make it Y-direction” or “use blue on top,” and the system can re-plan based on the previous goal. The runtime_state.json file continuously streams the phase, candidate IDs, selected pick point, recovery status, and blueprint to the monitor, making the execution process transparent.

## Slide 10 - Physical Demo Video

**中文讲稿**  
这一页是完整实机 demo。为了适合展示，常规机械臂运动被加速，但关键交互片段保持原速，包括语音输出和缺少指定颜色时提示用户补块。这个视频证明系统可以把自然语言规划、视觉确认、安全执行、动态补块和真实堆叠连成一个完整闭环。

**English Script**  
This slide shows the complete physical demo. For presentation efficiency, routine robot motions are speed-ramped, while the key interaction segment remains at real speed. In that segment, we can see voice output and the refill behavior when a required color is missing. The video demonstrates a complete closed loop: natural-language planning, vision confirmation, safety execution, dynamic refill, and real physical stacking.

## Slide 11 - Technical Innovations Summary

**中文讲稿**  
我们把技术创新总结为四部分：第一是安全 DSL，把自然语言限制成可验证的结构计划；第二是局部视觉 grounding，让抓取点来自标定后的真实画面；第三是失败恢复，遇到颜色不足、越界或规划失败时不会盲跑；第四是接触感知放置，通过上沿抓取和两段松爪处理真实搭建中的碰撞问题。

**English Script**  
We summarize the technical innovations into four parts. First, the safe LLM DSL converts natural language into a verifiable construction plan. Second, local visual grounding makes the grasp point come from calibrated real camera input. Third, safety recovery prevents blind execution when there is color shortage, an out-of-zone candidate, or a planning failure. Fourth, contact-aware placement uses upper-edge grasping and two-stage release to handle real collision and release issues during construction.

## Slide 12 - Team Contributions

**中文讲稿**  
团队分工覆盖了软件架构、真实机械臂部署、测试和展示材料。Tian Huifeng 主要负责 LLM 规划、安全执行器、runtime state 和 monitor 展示整合。Huang Shuo 主要负责真实机械臂部署、MoveIt/RViz 测试、R 区标定和抓放参数调试。Zhong Yuzhe 参与测试复现、代码侧调试验证和报告撰写。Cai Kunyuan 主要支持文档整理、展示材料准备和最终检查。

**English Script**  
The team contributions covered software architecture, real-arm deployment, testing, and presentation materials. Tian Huifeng mainly worked on the LLM planning pipeline, safety executor, runtime state, and monitor integration. Huang Shuo mainly worked on real-arm deployment, MoveIt/RViz testing, R-slot calibration, and grasp-release parameter tuning. Zhong Yuzhe contributed to testing, code-side debugging and verification, and report writing. Cai Kunyuan supported documentation, presentation material preparation, and final checks.

## Slide 13 - Thank You

**中文讲稿**  
以上就是我们的项目。总结来说，我们完成了一个能够把自然语言结构计划安全落到真实机械臂上的系统，并用实机 demo 验证了规划、视觉、恢复和接触控制的完整链路。谢谢大家，欢迎提问。

**English Script**  
That concludes our presentation. In summary, we built a system that can safely translate natural-language construction plans into real robot-arm actions. The physical demo validates the full pipeline, including planning, vision, recovery, and contact-aware execution. Thank you, and we welcome your questions.

