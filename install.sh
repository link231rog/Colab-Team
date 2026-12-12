#!/usr/bin/env bash
set -euo pipefail

# Colab-Team installer:
#   ./install.sh              Install CLI wrappers in ~/.local/bin + symlink Agent Skill(s)
#   ./install.sh --uv-tool    Install CLI via `uv tool install` + symlink Agent Skill(s)
#   ./install.sh --link-only  Only symlink this repo into personal Agent Skill directories
#                             (ideal on shared servers where admin cloned to /srv/colab-team/repo)
#
# Env overrides:
#   COLAB_TEAM_BIN_DIR=/usr/local/bin               Target directory for CLI wrappers
#   COLAB_TEAM_PYTHON=/opt/colab-team-venv/bin/python3  Shared Python venv for server installs
#   COLAB_TEAM_ENV_FILE=/srv/colab-team/env.sh      Optional shared env file sourced by wrappers
#   COLAB_TEAM_SKILL_DIR=...                        Explicit single skill symlink path
#   COLAB_TEAM_SKIP_SKILL=1                         Skip personal skill symlinks (for admin installs)

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${COLAB_TEAM_BIN_DIR:-$HOME/.local/bin}"
DEFAULT_ENV_FILE="${COLAB_TEAM_ENV_FILE:-/srv/colab-team/env.sh}"
SHARED_PY="${COLAB_TEAM_PYTHON:-}"
MODE="${1:-default}"

link_one_skill() {
  local target="$1"
  mkdir -p "$(dirname "$target")"
  if [[ ! -e "$target" || -L "$target" ]]; then
    ln -sfn "$REPO_DIR" "$target"
    echo "Linked Agent Skill -> $target"
  else
    echo "Skipped Agent Skill symlink ($target already exists as a real directory)"
  fi
}

link_skills() {
  if [[ -n "${COLAB_TEAM_SKILL_DIR:-}" ]]; then
    link_one_skill "$COLAB_TEAM_SKILL_DIR"
    return
  fi
  # Always link standard ~/.agents/skills/colab-team
  link_one_skill "$HOME/.agents/skills/colab-team"
  # Also link into Claude Code / Codex personal skill dirs if those tool dirs exist
  if [[ -d "$HOME/.claude" ]]; then
    link_one_skill "$HOME/.claude/skills/colab-team"
  fi
  if [[ -d "$HOME/.codex" ]]; then
    link_one_skill "$HOME/.codex/skills/colab-team"
  fi
}

if [[ "$MODE" == "--link-only" ]]; then
  link_skills
  exit 0
fi

chmod +x "$REPO_DIR/scripts/colab_board.py" "$REPO_DIR/scripts/colab_grab.py" "$REPO_DIR/scripts/colab_shim.py" "$REPO_DIR/scripts/colab_sync.py" "$REPO_DIR/scripts/colab_tui.py" 2>/dev/null || true
mkdir -p "$BIN_DIR"

if [[ "$MODE" == "--uv-tool" ]]; then
  if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv is required for --uv-tool mode (or run ./install.sh without flags)" >&2
    exit 1
  fi
  uv tool install --force "$REPO_DIR"
else
  PY_CLI="${SHARED_PY:-python3}"

  cat > "$BIN_DIR/colab-board" <<EOF
#!/usr/bin/env bash
ENV_FILE="\${COLAB_TEAM_ENV_FILE:-$DEFAULT_ENV_FILE}"
if [[ -r "\$ENV_FILE" ]]; then source "\$ENV_FILE"; fi
exec "$PY_CLI" "$REPO_DIR/scripts/colab_board.py" "\$@"
EOF

  cat > "$BIN_DIR/colab-grab" <<EOF
#!/usr/bin/env bash
ENV_FILE="\${COLAB_TEAM_ENV_FILE:-$DEFAULT_ENV_FILE}"
if [[ -r "\$ENV_FILE" ]]; then source "\$ENV_FILE"; fi
exec "$PY_CLI" "$REPO_DIR/scripts/colab_grab.py" "\$@"
EOF

  cat > "$BIN_DIR/colab-sync" <<EOF
#!/usr/bin/env bash
ENV_FILE="\${COLAB_TEAM_ENV_FILE:-$DEFAULT_ENV_FILE}"
if [[ -r "\$ENV_FILE" ]]; then source "\$ENV_FILE"; fi
exec "$PY_CLI" "$REPO_DIR/scripts/colab_sync.py" "\$@"
EOF

  if [[ -n "$SHARED_PY" ]]; then
    cat > "$BIN_DIR/colab-team-dashboard" <<EOF
#!/usr/bin/env bash
ENV_FILE="\${COLAB_TEAM_ENV_FILE:-$DEFAULT_ENV_FILE}"
if [[ -r "\$ENV_FILE" ]]; then source "\$ENV_FILE"; fi
exec "$SHARED_PY" "$REPO_DIR/scripts/colab_tui.py" "\$@"
EOF
  else
    cat > "$BIN_DIR/colab-team-dashboard" <<EOF
#!/usr/bin/env bash
ENV_FILE="\${COLAB_TEAM_ENV_FILE:-$DEFAULT_ENV_FILE}"
if [[ -r "\$ENV_FILE" ]]; then source "\$ENV_FILE"; fi
if command -v uv >/dev/null 2>&1; then
  exec uv run --script "$REPO_DIR/scripts/colab_tui.py" "\$@"
fi
exec python3 "$REPO_DIR/scripts/colab_tui.py" "\$@"
EOF
  fi

  ln -sf "$BIN_DIR/colab-team-dashboard" "$BIN_DIR/colab-top"
  chmod +x "$BIN_DIR/colab-board" "$BIN_DIR/colab-grab" "$BIN_DIR/colab-sync" "$BIN_DIR/colab-team-dashboard"
fi

if [[ "${COLAB_TEAM_SKIP_SKILL:-0}" != "1" ]]; then
  link_skills
fi

echo "Installed Colab-Team CLI commands:"
echo "  colab-board"
echo "  colab-grab"
echo "  colab-sync"
echo "  colab-team-dashboard (alias: colab-top)"
echo "  multi-account setup: colab-board account add <name> (also installs colab routing shim)"
if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
  echo "NOTE: Add $BIN_DIR to your PATH (e.g. export PATH=\"\$HOME/.local/bin:\$PATH\")."
fi
