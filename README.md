# 消息缓冲站·拒绝复读

这是一个独立 AstrBot 插件，不修改 AstrBot 核心代码。

- 同一发送者在同一会话连续发送 3 条（可配置）结构完全相同的消息时，只保留当前防抖批次的一次合并处理，
  并封禁该消息指纹；之后即使间隔很久再次出现，也不会触发回复。封禁指纹按会话内的发送者各自最多保留 32 个。
- 同一会话内，同一发送者在防抖窗口内发送的多条消息会合并为一个事件，再交给 AstrBot/LLM 处理。
- 仅处理只包含文本和图片的普通聊天消息；文件、表情、引用、戳一戳、加群申请、入退群通知等事件会原样交给其他插件。
- 文本和图片会按原始消息顺序合并，图片在缓存时会转为稳定的 `base64://` 数据。
- 以 AstrBot 全局配置 `wake_prefix` 中任一前缀开头的指令会直接放行，不进入防抖；群聊中会先忽略消息头部的 `@机器人` 再识别前缀。`wake_prefix` 为空时不做指令放行，普通文本按原规则防抖。
- 图片缓存受大小上限约束，避免原始事件结束后的临时文件清理导致合并事件无法识图；缓存会在提交或过期时释放。
- 事件优先级为 290000；白名单插件使用 300000 优先执行，原始消息会在消息处理阶段立即停止，
  普通插件只会收到防抖窗口结束后提交的合并事件。
- 个别插件可能注册了高于 290000 的“消息观察”处理器，这类处理器仍可能记录活动日志，
  但不会继续进入默认 LLM 请求；若需要完全不观察原始消息，请将消息防抖插件放在
  对方同级处理器之前，或降低对方观察处理器的优先级。
- 达到重复阈值后的后续封禁消息也会记录为 `INFO`，便于确认每次拦截；防抖开始和等待过程仍使用 `DEBUG`。

防抖会带来最多一个窗口长度的响应延迟；窗口内新消息会重置计时，每位发送者独立计时，从该发送者的首条消息开始累计不会超过 `max_debounce_seconds`（默认 30 秒）。将 `debounce_seconds` 设为较小值可降低延迟。

## 可选的句子完整度模型

合并消息和拦截复读只依赖 AstrBot 与 Python 标准库。只用定时防抖时，可关闭 `classifier_enabled`，无需安装模型依赖。

模型开关默认开启。首次安装需要在运行 AstrBot 的 Python 环境中另装一组模型依赖。在 AstrBot 根目录执行以下命令，使用 uv 的环境也可以将 `python -m pip` 换成 `uv pip`。

```sh
python -m pip install -r data/plugins/astrbot_plugin_message_guard/requirements-classifier.txt
```

使用 GPU 时，将命令中的文件名改为 `requirements-gpu.txt`，并确认 CUDA 和 cuDNN 版本兼容。同一环境只安装一种 ONNX Runtime。

安装后重载本插件。首次使用时，插件会在后台从 ModelScope 下载模型到插件数据目录的 `models/<规格>/`。已有本地 `model.onnx` 和 `tokenizer/` 时可关闭 `auto_download_model`，离线使用无需导入 ModelScope。缺少依赖或下载失败时会回退为定时防抖，修复后重载插件即可重试。

`execution_provider` 可选 `auto`、`cpu`、`cuda`。

- 默认使用 CPU；`auto` 检测到 `CUDAExecutionProvider` 时使用 GPU，否则使用 CPU。
- 指定 `cuda` 但环境未提供 CUDA 执行器时，会回退到 CPU。

`classifier_short_delay` 默认与 `debounce_seconds` 相同，因此不会缩短合并窗口；只有明确配置更小值时，模型判定句子完整的单条消息才会提前发送。

## 测试

在 AstrBot 根目录运行 `python -m pytest data/plugins/astrbot_plugin_message_guard/tests`。其中 `test_message_identity.py` 还需要安装 `astrbot_plugin_qq_tools`。分类器回退和撤回缓冲测试不需要该插件或模型文件。
