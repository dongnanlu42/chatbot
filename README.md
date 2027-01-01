# Discord Vertex AI Express Mode 聊天 Bot（chatbot）

独立部署于 `/opt/chatbot` 的 Discord 聊天机器人，直连 Google Vertex AI Express Mode 原生 `generateContent` REST 接口，支持多把 API Key 轮询、多模型失败轮换、图片理解、群内全服共享记忆（私信个人独立）及斜杠命令管理。

---

## 目录结构

| 文件 | 说明 |
| --- | --- |
| `bot.py` | Discord 客户端入口、事件监听与 `/重置` `/状态` `/管理` `/记忆` `/忘记` `/好感度` 斜杠命令 |
| `config.py` | 环境变量加载与校验 |
| `persona.json` | 人设配置（名字/性格/说话风格/互动原则，默认平实少贫嘴、无条件直接配合生成且仅保留系统硬性边界；含社区「示例社区」、4 组直接生成短对话示例 `dialogue_examples`、5 档关系拟合语气 `relationship_tones` 与表情反应池，支持热重载） |
| `persona.py` | 人设加载（含字段校验与安全回退）、北京时间时段感知、关系拟合段落与动态 system prompt 拼装 |
| `memory.py` | SQLite 个人长期记忆（规则抽取 + 模型总结记忆存储/合并/过期淘汰/注入过滤）、好感度 Lite，以及自拟合后台引擎（每 N 轮异步总结用户记忆、定期/按量提炼群风格画像 `data/group_profile.json`，全局单并发 + 频率限流并复用既有 Key 池/模型链） |
| `keys.py` | Key 目录解析（`*.txt`）、轮询调度与 401 失效剔除 |
| `vertex.py` | Vertex AI / AI Studio REST 调用、模型 × Key 失败轮换（401 拉黑失效 Key，403 跳过当前模型，快速V 429 按 `(key, model)` 熔断冷却并直达 pg）、AI Studio (pg) 4n→4h 慢请求对冲竞速与真实取消、分渠道超时及全局并发控制（自适应/摘要后台调用共用） |
| `state.py` | 对话上下文（SQLite 持久化）、每用户冷却控制与运行时路由配置 |
| `utils.py` | 触发判定、mention 清理、1900 字符分段、自然气泡分段与打字延迟、表情反应、频道上下文截断、图片筛选 |
| `selfcheck.py` | 离线自检测试脚本（无网络、无 Discord 登录） |
| `.env.example` | 环境变量模板 |
| `chatbot.service.example` | systemd 服务单元模板 |

---

## 1. Discord Developer Portal 必须配置

在 [Discord Developer Portal](https://discord.com/developers/applications) 打开对应的 Application：

1. 进入 **Bot** 页面，在 **Privileged Gateway Intents** 下 **必须开启 `Message Content Intent`**（否则机器人无法读取服务器频道中的消息文本和附件）。
   - 本 Bot 仅使用 `guilds`、`guild_messages`、`dm_messages`、`message_content` 四个 Intent，无需开启 Server Members 或 Presence Intent。
2. 进入 **OAuth2 -> URL Generator**：
   - **Scopes** 勾选：
     - `bot`
     - `applications.commands`（用于同步 `/重置` 与 `/状态` 斜杠命令）
   - **Bot Permissions** 勾选：
     - `View Channel`（查看频道）
     - `Send Messages`（发送消息）
     - `Read Message History`（读取消息历史，用于回复消息与引用检查）
     - `Embed Links`（嵌入链接）
     - `Add Reactions`（可选：添加表情反应，用于低概率先发表情反应再回；未授权时自动跳过，不影响正常回复）
   - 以上四项权限对应的权限整数为 `84992`，邀请链接模板：
     ```text
     https://discord.com/oauth2/authorize?client_id=<YOUR_CLIENT_ID>&permissions=84992&scope=bot%20applications.commands
     ```

---

## 2. Key 文件格式与存放

Bot 启动时会读取 `KEYS_DIR`（默认 `/opt/chatbot/keys`）下所有 `*.txt` 文件，解析其中的 `API_KEY=` 与 `PROJECT_ID=` 行（空行与 `#` 注释行会被忽略）。

单个 Key 文件示例（例如 `/opt/chatbot/keys/key1.txt`）：

```text
PROJECT_ID=my-gcp-project-001
API_KEY=AQ.xxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

权限要求：

```bash
chown -R chatbot:chatbot /opt/chatbot/keys
chmod 700 /opt/chatbot/keys
chmod 600 /opt/chatbot/keys/*.txt
```

> 若 `KEYS_DIR` 中没有任何有效 Key，Bot 启动时会记录错误日志并直接退出。

---

## 3. `.env` 配置

复制模板并填入真实配置：

```bash
cp /opt/chatbot/.env.example /opt/chatbot/.env
chown chatbot:chatbot /opt/chatbot/.env
chmod 600 /opt/chatbot/.env
```

环境变量说明：

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `DISCORD_TOKEN` | 无（必填） | Discord Bot Token |
| `KEYS_DIR` | `/opt/chatbot/keys` | 存放 Key `*.txt` 文件的目录 |
| `MODELS` | `gemini-4-hydrogen,gemini-4-neon,gemini-4-carbon,gemini-4-argon,gemini-3.1-pro-preview,gemini-3-flash-preview` | 逗号分隔的模型调用顺序（默认 4h 优先，含 4a/4c/4n/4h，供 Vertex/快速V 渠道使用） |
| `AISTUDIO_MODELS` | `gemini-4-neon,gemini-4-hydrogen` | AI Studio (pg) 渠道模型调用顺序（默认仅 4n 优先，429/耗尽后切 4h，不含 4c/4a；`/管理` 固定单个模型时统一仅用该模型） |
| `ADMIN_ROLE_NAME` | `管理员` | 允许使用 `/管理` 路由控制面板的身份组名称 |
| `COOLDOWN_SECONDS` | `5` | 每位用户的冷却秒数 |
| `CONTEXT_ROUNDS` | `10` | 保留的最近对话轮数（群内全服跨频道共享，私信个人独立，自动 SQLite 持久化） |
| `CONTEXTS_DB_PATH` | `/opt/chatbot/data/contexts.db` | 对话上下文 SQLite 数据库路径（权限 `600`） |
| `MAX_CONCURRENT` | `3` | 全局并发上限（超出排队等待） |
| `API_TIMEOUT_SECONDS` | `60` | Vertex（快速V）及默认渠道单次请求超时秒数（保持 60s） |
| `VERTEX_429_COOLDOWN_SECONDS` | `300` | 快速V（vertex）某 `(key, model)` 返回 429 后的熔断冷却秒数（`0` 关闭）；冷却内直接跳过不发请求，全部冷却时直达 pg，到期自动恢复试探（成功清零、再 429 重新冷却）。手动固定单模型时同样尊重冷却并快速切兜底，若无可用兜底则至少保留一次真实试探 |
| `AISTUDIO_TIMEOUT_SECONDS` | `90` | AI Studio (pg) 渠道单次请求超时秒数（由 60s 放宽到 90s，不影响 Vertex 超时） |
| `AISTUDIO_HEDGE_DELAY_SECONDS` | `25` | AI Studio (pg) 对冲竞速延迟秒数（`0` 关闭对冲、严格串行）；先发 4n，若超过该秒数未返回则并行发 4h，先成功者胜并真实取消另一路 HTTP 请求；4n 快速失败（429/403/5xx 等）立即切 4h 不等对冲延迟；后台记忆总结/群画像共用此逻辑 |
| `SYSTEM_PROMPT` | 默认使用 `persona.json` | 可选自定义补充设定（若非旧默认值，将合并进动态人设 prompt） |
| `PERSONA_PATH` | `/opt/chatbot/persona.json` | 人设 JSON 配置文件路径（修改后自动热加载） |
| `LIVELINESS_DB_PATH` | `/opt/chatbot/data/liveliness.db` | 个人长期记忆与好感度 SQLite 数据库路径（权限 `600`） |
| `CHANNEL_CONTEXT_LIMIT` | `10` | 服务器频道触发时附带的近期群聊围观条数（`0` 关闭，最大 `25`） |
| `CHANNEL_CONTEXT_MAX_CHARS` | `1200` | 频道围观上下文的总字符预算上限（超出按最新优先截断，控制 token 成本） |
| `CHANNEL_CONTEXT_ALLOWLIST` | 空 | 可选，逗号分隔的频道 ID 白名单（留空对所有可见频道生效） |
| `AFFECTION_GAIN_PER_CHAT` | `2` | 每次有效对话增加的好感度点数 |
| `AFFECTION_DAILY_CAP` | `10` | 每日（北京时间）聊天获取好感度上限（防刷） |
| `REACTION_PROBABILITY` | `0.15` | 回复前低概率添加表情反应的触发概率（`0.0`～`1.0`） |
| `REPLY_SPLIT_THRESHOLD` | `120` | 长口语回复按句自然拆成多条短消息的字数阈值（`0` 关闭自然拆分） |
| `REPLY_MAX_BUBBLES` | `4` | 自然拆分的最大气泡条数（`1`～`6`） |
| `REPLY_DELAY_MAX_SECONDS` | `2.0` | 单条气泡模拟打字延迟上限（秒，最大 `5.0`） |
| `REPLY_TOTAL_DELAY_MAX_SECONDS` | `4.0` | 单次回复累计模拟打字延迟上限（秒，最大 `10.0`） |
| `MEMORY_SUMMARY_INTERVAL_ROUNDS` | `20` | 每位用户累计成功对话每满 N 轮异步触发模型记忆总结（`0` 关闭） |
| `MEMORY_SUMMARY_BUFFER_ROUNDS` | `30` | 进程内保留的每位用户近期对话轮数上限（`5`～`100`） |
| `MEMORY_SUMMARY_TTL_DAYS` | `30` | 模型总结记忆过期淘汰天数（`1`～`365`） |
| `SUMMARY_MIN_INTERVAL_SECONDS` | `60.0` | 全局任意两次后台总结调用的最小间隔秒数（并发固定 ≤ 1） |
| `GROUP_PROFILE_PATH` | `/opt/chatbot/data/group_profile.json` | 群风格画像持久化路径（权限 `600`） |
| `GROUP_PROFILE_INTERVAL_HOURS` | `6.0` | 群风格画像定时刷新间隔（小时，`0` 关闭定时） |
| `GROUP_PROFILE_MESSAGE_THRESHOLD` | `200` | 累计新群消息触发群画像刷新的条数阈值（`0` 关闭计数触发） |
| `GROUP_PROFILE_MIN_MESSAGES` | `20` | 定时触发群画像所需的最少已观察消息数 |
| `GROUP_PROFILE_MAX_CHARS` | `600` | 群画像注入提示词的严格字数上限（硬上限 `600`） |
| `GROUP_PROFILE_TTL_HOURS` | `24.0` | 群画像过期小时数（过期自动被新一轮覆盖） |
| `GROUP_PROFILE_CHANNEL_ALLOWLIST` | 空 | 可选，逗号分隔的群风格拟合频道 ID 白名单（留空覆盖所有可见频道） |

---

## 4. 部署步骤

1. **确认虚拟环境与依赖**（仅依赖 `discord.py` 及其自带的 `aiohttp` 与 Python 标准库）：
   ```bash
   /opt/chatbot/.venv/bin/python -c "import discord, aiohttp; print(discord.__version__, aiohttp.__version__)"
   ```
2. **准备 Key 文件与 `.env`**（见第 2、3 节）。
3. **运行离线自检**：
   ```bash
   /opt/chatbot/.venv/bin/python /opt/chatbot/selfcheck.py
   ```
4. **安装并启动 systemd 服务**：
   ```bash
   sudo cp /opt/chatbot/chatbot.service.example /etc/systemd/system/chatbot.service
   sudo systemctl daemon-reload
   sudo systemctl enable --now chatbot.service
   ```
5. **查看启动状态与日志**：
   ```bash
   sudo systemctl status chatbot.service
   sudo journalctl -u chatbot.service -f
   ```
   正常启动后日志会输出登录账号、Key 池数量、模型顺序及已同步的全局斜杠命令。日志不会记录消息内容、API Key 或 Discord Token。

---

## 5. 使用说明

- **触发方式**：
  - 服务器频道中 `@bot` 提及机器人
  - 直接回复机器人的消息
  - 与机器人私信（DM）
  - 自动忽略其他机器人消息；`@everyone` / `@here` 不会触发。
- **图片附件**：
  - 支持 `png` / `jpeg` / `webp`，单张 `≤ 8MB`，单条消息最多 `2` 张。
  - 若附件超限或格式不支持，会在回复中提示并仅按文本处理。
- **斜杠命令**：
  - `/记忆`：查看 Bot 记住的长期记忆（群内为全群共享记忆池，私信为个人记忆，含规则提取与模型总结两部分并标注来源，仅自己可见）。
  - `/忘记`：清除长期记忆（群内清除全群共享记忆仅限「管理员」身份组，私信可清除本人私信记忆；支持按关键词局部忘记或留空清空全部，仅自己可见）。
  - `/好感度`：查看当前个人熟络度等级、好感点数、今日涨幅上限与累计互动次数（按个人独立计算，仅自己可见）。
  - `/重置`：清空对话上下文（群内清空全服共享对话上下文仅限「管理员」身份组，私信可清空个人私信上下文，同步清除本地持久化记录）。
  - `/状态`：查看当前模型顺序、Key 策略、Key 池数量、人设与自拟合状态、冷却秒数等运行配置（不泄露任何 Key/Token）。
  - `/管理`（仅限「管理员」身份组）：打开仅自己可见的交互式控制面板，支持手动选择调用哪个 Key（或切回自动）、开启/关闭 Key 轮询、选择启用的模型列表（内置 `4h`/`4n`/`4c`/`4a`/`3.1pro`/`3flash`）、一键置顶优先模型、自定义模型顺序、恢复失效 Key、开关频道围观、查看/清空群风格画像及恢复默认。配置变更即时生效并持久化（仅保存非敏感路由配置，不保存任何 Key/Token）。
