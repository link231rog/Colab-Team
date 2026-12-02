# Colab-Team

多人或多 Agent 共用 Google Colab PayG 账号的协作套件：认领 `[?]` 会话、无损接力 80G+ 大卡、后台零 Token 守卡。

[English](README.md) | [中文文档](README_CN.md)

![Colab-Team dashboard](assets/dashboard.png)

## 解决什么问题？

多人或 Claude Code / Codex CLI / Cursor 共用同一台主机或 Colab PayG 账号时的五个痛点与对应解法：

1. **队友的卡全显示为 `[?]`** → 共享 `board.json` 按 `endpoint` 映射出 `<成员>-<任务>`、进度与预计释放时间。
2. **跑完停卡导致下一人重等半小时** → `colab-board finish --allow-team` 把 `G4`（96 GB）/ `A100-HM`（80 GB）热卡直接写入下位队友本地 `sessions.json`（`0600`），免重排。
3. **`Ctrl+C` 留无名卡、齐刷触发 `412`** → `colab-grab` 等完服务端 ~30s 响应防空转；用 `assign.lock.0..N-1`（默认 3 槽）错峰抢卡；遇 `HTTP 412` 全队冷却 180s 并在期间每 5s 检查热卡交接。
4. **LLM 轮询等卡烧光 Token** → Python 进程后台守卡，拿到卡才唤醒 Agent 或发 Webhook（`--on-wake-fail hold` 失败时留卡 10 分钟）。
5. **排头失联导致热卡空烧** → 交接前 5 分钟仅对第一顺位开放，超时转全队认领；无人排队且卡龄 `<18h` 默认留卡 10 分钟，到期由 `reap` 确认后停卡。

## 系统架构

```mermaid
flowchart LR
    U1["成员 / Agent A<br/>(colab-grab)"] -->|3 槽错峰<br/>assign.lock.0..N-1| API["Google Colab API<br/>(G4 96GB + A100-HM 80GB)"]
    U2["成员 / Agent B<br/>(colab-board finish)"] -->|状态同步<br/>board.json| BOARD["共享看板<br/>/srv/colab-team/board/board.json"]
    BOARD -->|热卡写入本地 sessions.json| U1
    BOARD -->|10m 留卡 +<br/>reap 复核| STOP["colab stop<br/>(无人认领时)"]
    U1 -->|获卡唤醒| WAKE["Codex / Claude Code<br/>飞书/钉钉/Slack"]
    BOARD -.->|只读| TUI["Colab-Team dashboard"]
    API -.->|只读| TUI
```

## 组件

- **`colab-team-dashboard`（别名 `colab-top`）**：Textual 只读终端看板（不执行开卡/停卡，不 SSH 探测队友机器）。查看余额、烧币速率、续航、`[?]` 归属、任务进度、排队名单及本人会话 `nvidia-smi` 指标与日志尾部。
- **`colab-grab`**：零依赖后台抢卡器。启动过滤 `eligibleGpus`，默认并发蹲守 **80G+ 池**（`G4` + `A100 --high-mem`），支持 `--wake-agent codex|codex-queue|claude`、飞书/钉钉/Slack Webhook（日志脱敏路径令牌）及 `--wake-cmd`。
- **`colab-board`**：零依赖共享看板与热卡交接 CLI（`flock` 锁保护）。管理排队（`wait`）、认领（`claim`）、进度（`progress`）、交接/留卡（`finish`/`reap`）与同步清理（`sync`）。
- **`colab-sync`**：零依赖安全传码、两步启动、超时兜底与 JIT 缓存 CLI。`push` 用标准库 `tarfile` 剔除 macOS xattr 告警并硬拦 `>20 MiB` 大数据误入 tar；`launch` 先传脚本核验字节数再 `setsid` 验活（杜绝 `cat && nohup ... &` 0 字节空文件）；`exec` 给 `colab exec` 套进程组硬超时防断连死挂；`jit-key`/`jit-save`/`jit-load` 按 GPU SM 架构 + CUDA + 包版本自动存取 Triton/FlashInfer/TVM-FFI 缓存，跳过冷机 5–7 分钟 `nvcc` 编核。
- **Agent Skill（`SKILL.md` + `references/`）**：规范总成本选卡、并行 10 分钟 `L4` 探路排雷、保活预装 `torch`/CUDA（Python 3.12 推理 venv、源码与数据解耦、鉴权拉权重）、`colab-sync` 后台运行、**T+5m 显存/吞吐压榨 + 10 分钟四维主动会诊巡检**（以任务完成为锚点不设单任务 CU 硬上限，自主标定阶段 ETA、热改瓶颈并从 ckpt 原地续跑），以及长会话中的**短子代理巡检隔离与单条干净命令规范**。

## 安装（个人单机）

依赖：Python `>=3.10`（Linux / macOS）与已认证 [`google-colab-cli`](https://github.com/googlecolab/colab-cli)（`colab` 在 `PATH` 中）。

```bash
# 方式一：uv tool / pip
uv tool install git+https://github.com/link231rog/Colab-Team.git
# 或本地安装：git clone https://github.com/link231rog/Colab-Team.git && cd Colab-Team && uv tool install .

# 方式二：安装 CLI 包装器到 ~/.local/bin 并软链 Skill（--uv-tool 改走 uv 安装）
git clone https://github.com/link231rog/Colab-Team.git && cd Colab-Team && ./install.sh

# 方式三：仅安装 Agent Skill
git clone https://github.com/link231rog/Colab-Team.git ~/.agents/skills/colab-team
```

## 快速上手

```bash
# 1. 打开只读看板
colab-team-dashboard                  # 全队视图（或 colab-top）
colab-team-dashboard --me             # 仅看本人任务
colab-team-dashboard -s alice-sft-g4  # 固定查看指定会话 GPU 指标
# 快捷键：↑/↓ 选会话 · g 采样 GPU · a 开关 60s 自动采样 · o 切换成员 · m 仅看自己 · b 固定 · r 刷新 · q 退出

# 2. 后台抢大卡 + 并行 10 分钟 L4 探路排雷/提速（探路过关后再上全量实验）
colab-grab alice-sft --max-min 120 --eta-min 90 --note "80G training" &
colab run -s alice-sft-pilot --gpu L4 --timeout 600 train.py --pilot-steps 20
colab-grab alice-sft --max-min 120 --eta-min 90 \
  --wake-agent codex --wake-workdir ~/my-project \
  --wake-prompt "上传代码，nohup 启动 train.py，5m 压榨显存/吞吐并每 10m 诊断指标与阶段瓶颈" \
  --wake-webhook "https://open.feishu.cn/open-apis/bot/v2/hook/..." \
  --on-wake-fail hold
colab-grab alice-eval --wake-agent claude --wake-session <session_id> --wake-workdir ~/my-project

# 3. 安全同步源码、两步后台启动与更新进度/交接
colab-sync push -s alice-sft-g4 .                          # 零 xattr、默认排除 data/ 且限 20 MiB
colab-sync launch -s alice-sft-g4 ./scripts/setup_run.sh   # 先校验字节数再 setsid 启动并验活
colab-sync exec -s alice-sft-g4 --timeout 45 -f probe.py   # SSH 429 时带进程组硬超时兜底
colab-sync jit-load -s alice-sft-g4 --remote hf://buckets/org/cache/jit --pkg sglang  # 恢复同架构 JIT 缓存
colab-board progress alice-sft --pct 65 --eta-min 25 --stage "step 325/500"
colab-board progress alice-sft --pct 95 --eta-min 4 --phase sync --stage "hf sync"
colab-board finish alice-sft --session alice-sft-g4 --allow-team
# rc=0 HANDOFF      -> 已有下游接力（前 5m 优先目标），勿停卡
# rc=4 GRACE_HOLD   -> 稀缺卡保留 10m，到期跑 colab-board reap ... --offer-id <oid>
# rc=3 SAFE_TO_STOP -> 执行 colab stop -s alice-sft-g4
colab-board sync
```

## 多人共享 Linux 服务器部署

### 1. 用户组与目录（使用本机磁盘）

> 不要把 `board/` 放在 NFS/Lustre（`fcntl.flock` 可能失效）或 `/tmp`（不要加 Sticky Bit `+t`，否则队友无法 `os.replace` 更新 `board.json`）。个人 `~/.config/colab-cli/` 保持 `0700` 不共享。

| 路径 | 属主 / 属组 | 权限 | 用途 |
| :--- | :--- | :---: | :--- |
| `/srv/colab-team/board` | `root:colab-team` | `2770` | `board.json` 与锁文件（仅 SGID） |
| `/srv/colab-team/auth` | `root:colab-team` | `0750` | 只读用户型 ADC（`adc.json` `0440`） |
| `/srv/colab-team/env.sh` | `root:colab-team` | `0640` | 包装器加载的共享环境变量 |
| `/srv/colab-team/repo` | `root:colab-team` | `0755` / `g+rX` | 共享 `Colab-Team` 仓库 |
| `/opt/colab-team-venv` | `root:root` | `0755` (`a+rX`) | 共享 Python venv（`google-colab-cli` + `textual`） |

```bash
sudo groupadd -f colab-team
sudo usermod -aG colab-team alice
sudo usermod -aG colab-team bob

sudo mkdir -p /srv/colab-team/board /srv/colab-team/auth
sudo chgrp -R colab-team /srv/colab-team
sudo chmod 0750 /srv/colab-team /srv/colab-team/auth
sudo chmod 2770 /srv/colab-team/board
command -v setfacl >/dev/null && sudo setfacl -d -m g:colab-team:rwX /srv/colab-team/board
```

### 2. 一人登录、全组共用账号（用户型 ADC）

SSH 服务器通常没有桌面 `keyring`，默认的 `--auth=oauth2` 无法共用。用带 `colaboratory` 权限的**用户型 ADC**（`--auth=adc`，`"type": "authorized_user"`；不支持 Service Account 或 GCE Metadata）时，`colab` 仅在内存中刷新短期 Token。以下配置把 `COLAB_ADC_FILE` 限定在 `/usr/local/bin/colab` 内，不覆盖队友的个人 `gcloud`/GCS 凭据（若全队连 GCS 也共用，在 `env.sh` 直接 `export GOOGLE_APPLICATION_CREDENTIALS=/srv/colab-team/auth/adc.json`）：

```bash
# 1) 团队专用 Google 账号登录一次（可本地执行后将 json 拷上服务器）
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory

# 2) 设为只读 0440
sudo install -o root -g colab-team -m 0440 \
  ~/.config/gcloud/application_default_credentials.json \
  /srv/colab-team/auth/adc.json

# 3) 系统 python 建共享 venv（避开 sudo uv 指向 /root）
sudo /usr/bin/python3 -m venv /opt/colab-team-venv
sudo -E /opt/colab-team-venv/bin/pip install --upgrade pip google-colab-cli textual
sudo chmod -R a+rX /opt/colab-team-venv

# 4) 写共享环境变量
sudo tee /srv/colab-team/env.sh >/dev/null <<'EOF'
: "${COLAB_BOARD_FILE:=/srv/colab-team/board/board.json}"
: "${COLAB_BOARD_TEAM_HANDOFF:=1}"
: "${COLAB_CLI_AUTH:=adc}"
: "${COLAB_ADC_FILE:=/srv/colab-team/auth/adc.json}"
export COLAB_BOARD_FILE COLAB_BOARD_TEAM_HANDOFF COLAB_CLI_AUTH COLAB_ADC_FILE
EOF
sudo chown root:colab-team /srv/colab-team/env.sh && sudo chmod 0640 /srv/colab-team/env.sh

# 5) 封装 /usr/local/bin/colab（兼容 bash / zsh / 非登录 SSH / Agent）
sudo tee /usr/local/bin/colab >/dev/null <<'EOF'
#!/usr/bin/env bash
ENV_FILE="${COLAB_TEAM_ENV_FILE:-/srv/colab-team/env.sh}"
if [[ -r "$ENV_FILE" ]]; then source "$ENV_FILE"; fi
if [[ -n "${COLAB_ADC_FILE:-}" && -r "${COLAB_ADC_FILE}" ]]; then
  export GOOGLE_APPLICATION_CREDENTIALS="$COLAB_ADC_FILE"
fi
if [[ -n "${COLAB_CLI_AUTH:-}" && " $* " != *" --auth"* ]]; then
  exec /opt/colab-team-venv/bin/colab --auth="$COLAB_CLI_AUTH" "$@"
fi
exec /opt/colab-team-venv/bin/colab "$@"
EOF
sudo chmod 0755 /usr/local/bin/colab
```

### 3. 软链个人 Skill 与全服更新

```bash
# 管理员部署全局 CLI
sudo git clone https://github.com/link231rog/Colab-Team.git /srv/colab-team/repo
sudo chgrp -R colab-team /srv/colab-team/repo && sudo chmod -R g+rX /srv/colab-team/repo
sudo COLAB_TEAM_BIN_DIR=/usr/local/bin \
     COLAB_TEAM_PYTHON=/opt/colab-team-venv/bin/python3 \
     COLAB_TEAM_ENV_FILE=/srv/colab-team/env.sh \
     COLAB_TEAM_SKIP_SKILL=1 \
     /srv/colab-team/repo/install.sh

# 成员在自己账号下执行一次（软链到 ~/.agents/skills/colab-team 及已有的 ~/.claude、~/.codex）
/srv/colab-team/repo/install.sh --link-only

# 自检
which colab colab-board colab-grab colab-sync colab-team-dashboard
colab-board whoami && colab usage && colab-board show

# 管理员日后一键更新全服 Skill 与 CLI
sudo git -C /srv/colab-team/repo pull --ff-only
sudo chgrp -R colab-team /srv/colab-team/repo && sudo chmod -R g+rX /srv/colab-team/repo
```

## 安全与测试

- **凭据隔离**：`sessions.json` 保持个人 `0600`；共享 `adc.json` 仅 `colab-team` 组 `0440` 只读。成员离组执行 `sudo gpasswd -d <user> colab-team` 并按需撤销 Google 授权。
- **写权限与脱敏**：写入强制匹配当前 Linux 用户且拒绝 `root`/`ubuntu`/`admin`/`user`；Webhook 日志抹去密钥；看板只读不调开/停卡。
- **测试**：`pip install -e ".[dev]" && pytest -q` · [MIT](LICENSE)
