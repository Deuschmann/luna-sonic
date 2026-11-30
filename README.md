# Luna + SONIC：反馈与异步决策框架

研究目标：让慢速上层决策依据执行反馈更新计划，同时让下层在等待期间处理局部变化，并正确接管新计划。

当前完成的是**不依赖仿真的调度框架、离线逻辑示例、文献清单和 SONIC 模型结构源码切片**。没有下载预训练权重、数据集、机器人资产或仿真资源；没有启动真实 API 调用或机器人控制。离线示例不是模型性能实验，也不是物理仿真。

## 先看这两个文件

- [论文与开源链接](docs/论文与开源链接.md)：已有相关论文、作者代码、相似点及复现限制。
- [框架逻辑](docs/框架逻辑.md)：模块责任、反馈流、异步接管、四种基线和记录字段。

## 目录

```text
luna_sonic/
  types.py             观测、计划、运动意图及模块接口
  control.py           调度、触发、旧请求作废、接管检查、局部调整
  adapters.py          可选 Luna API 适配器；SONIC 参考生成/推理/输出接口
  demo.py              预设观测流 + 假决策器 + 记录器，不加载真实模型
third_party/sonic/     官方模型源码与结构配置，固定上游提交
scripts/              源码选择下载与校验
tests/                调度和接口行为检查
docs/                 文献及框架说明
```

## 本机逻辑检查

Python 3.10+，在仓库根目录执行；无需 GPU、仿真器、API Key 或安装第三方包。

```bash
python -m unittest discover -s tests -v
python -m luna_sonic.demo --mode event_async
python scripts/fetch_sonic_source.py --check
```

可选择 `fixed_sync`、`fixed_async`、`event_sync`、`event_async`。`--local-correction` 另行开启启发式局部调整，默认关闭，避免与调度策略混在一起比较。命令只打印事件日志，不保存凭据、不控制机器人。

## 接入真实模型的边界

- Luna：`LunaPlanner` 使用官方 Responses API 和结构化输出；模型默认 `gpt-6-luna`，可以通过 `LUNA_MODEL` 改配置。没有调用过真实 API，账号可用性与实际延迟尚未验证。
- SONIC：`SonicExecutor` 要求提供具体的参考运动生成器、初始化好的模型后端和输出端。当前只定义这些边界，未伪造 SONIC 的输入格式或通信协议。
- 模型切片：`third_party/sonic` 是官方源码，不是可直接执行技能的预训练模型；没有权重就不能得到有用的 SONIC 控制输出。原模型依赖 PyTorch、tensordict、Hydra/OmegaConf 等，本阶段没有安装。
- 当前只定义 `approach` 与 `hold` 两种技能接口，抓取、触觉和力矩控制尚未实现。`hold` 是抽象意图，不是已经验证的真实人形站稳控制器。

以后需要接 Luna 时，可安装 `python -m pip install '.[luna]'` 并通过环境变量设置 `OPENAI_API_KEY`。`.env.example` 仅为变量示例，程序不会自动读取 `.env`。不要把密钥写进源码或提交到 Git。

## SONIC 源码来源

[NVIDIA 官方仓库](https://github.com/NVlabs/GR00T-WholeBodyControl)，固定提交 `1e1ec4f5f27e6c3e03048f693bd7c60cce04afda`。选择文件、原始链接、大小、SHA-256 均记录在 [SOURCE_MANIFEST.json](third_party/sonic/SOURCE_MANIFEST.json)。第三方文件保持原样，许可证和声明一并保留。源码采用上游 Apache-2.0 条款；模型权重另有许可，本仓库没有下载权重。

本项目尚未复现文献数值，也没有形成 benchmark 结果。下一步是在确认服务器条件后选择真实执行平台，再固定任务、扰动和延迟协议。
