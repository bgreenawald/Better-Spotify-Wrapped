#!/usr/bin/env bash
set -euo pipefail

# Bootstrap symlinks for shared, untracked paths across git worktrees.
#
# Usage:
#   scripts/bootstrap_worktree.sh [--from <path>] [--force] [--absolute]
#                                 [--with-venv] [--dry-run]
#
# - If --from is omitted, the script attempts to auto-detect a source worktree
#   by scanning `git worktree list` and selecting one that already contains
#   the majority of the requested paths.
# - By default, symlinks are relative to the current repo root. Use --absolute
#   to create absolute symlinks instead.
# - Use --force to replace existing files/symlinks at the destination. A real,
#   non-empty directory is never deleted: move it away yourself first.
# - A path that does not exist in the source worktree is skipped, and whatever
#   is at the destination is left alone.
# - .venv is not linked unless --with-venv is given. A shared virtualenv holds
#   an editable install that points at the *source* worktree, so `uv run`
#   here would execute that worktree's code. Run `uv sync` here instead.
# - Use --dry-run to print planned actions without making changes.

TARGETS=(
  "build"
  "data"
  "resources"
  "tmp"
  ".cache"
  ".env"
)

usage() {
  cat <<EOF
Bootstrap symlinks for shared, untracked paths across git worktrees.

Options:
  --from <path>   Base directory to link from (primary worktree).
  --force         Replace existing files and symlinks (and empty directories).
                  Non-empty real directories are never deleted.
  --with-venv     Also link .venv (its editable install runs the source
                  worktree's code; prefer running 'uv sync' here).
  --absolute      Use absolute symlinks (default: relative).
  --dry-run       Show actions without changing anything.
  -h, --help      Show this help and exit.

Examples:
  scripts/bootstrap_worktree.sh --from ../main-worktree
  scripts/bootstrap_worktree.sh --force
  scripts/bootstrap_worktree.sh --absolute --dry-run
EOF
}

log() { echo "[bootstrap] $*"; }
err() { echo "[bootstrap][error] $*" >&2; }

# Resolve to absolute path without relying on GNU realpath.
abspath() {
  local p="$1"
  if [ -d "$p" ]; then
    (cd "$p" && pwd -P)
  else
    local d
    d=$(dirname -- "$p")
    local f
    f=$(basename -- "$p")
    (cd "$d" 2>/dev/null && printf "%s/%s\n" "$(pwd -P)" "$f")
  fi
}

relpath() {
  # Compute relative path from $1 to $2
  local from="$1"
  local to="$2"
  python3 - "$from" "$to" <<'PY'
import os, sys
from_path, to_path = map(os.path.abspath, sys.argv[1:3])
try:
    print(os.path.relpath(to_path, start=from_path))
except Exception:
    print(to_path)
PY
}

require_git_root() {
  if ! git_root=$(git rev-parse --show-toplevel 2>/dev/null); then
    err "Not inside a git repository."
    exit 1
  fi
}

detect_source_worktree() {
  # Try to find another worktree that already contains most of TARGETS.
  # The current worktree is never a candidate: linking a path to itself
  # creates a symlink loop, and with --force deletes the real data first.
  local best_path=""
  local best_score=0
  local here
  here=$(abspath "$(git rev-parse --show-toplevel)")
  if ! command -v git >/dev/null; then
    echo ""; return
  fi

  local line wt_path
  while IFS= read -r line; do
    case "$line" in
      worktree\ *)
        wt_path=${line#worktree };
        if [ ! -d "$wt_path" ] || [ "$(abspath "$wt_path")" = "$here" ]; then
          continue
        fi
        # Score by number of targets that exist in this worktree
        local score=0
        for item in "${TARGETS[@]}"; do
          if [ -e "$wt_path/$item" ] || [ -L "$wt_path/$item" ]; then
            score=$((score+1))
          fi
        done
        if [ "$score" -gt "$best_score" ]; then
          best_score=$score
          best_path=$wt_path
        fi
        ;;
    esac
  done < <(git worktree list --porcelain 2>/dev/null || true)

  echo "$best_path"
}

FROM_PATH=""
FORCE=0
ABSOLUTE=0
DRY_RUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    --from)
      shift
      [ $# -gt 0 ] || { err "--from requires a path"; exit 1; }
      FROM_PATH="$1"; shift ;;
    --force) FORCE=1; shift ;;
    --with-venv) TARGETS=(".venv" "${TARGETS[@]}"); shift ;;
    --absolute) ABSOLUTE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) err "Unknown argument: $1"; usage; exit 1 ;;
  esac
done

require_git_root
# Canonical (symlink-free), so it compares equal to the canonical FROM_PATH.
REPO_ROOT=$(abspath "$(git rev-parse --show-toplevel)")

if [ -z "$FROM_PATH" ]; then
  FROM_PATH=$(detect_source_worktree)
  if [ -z "$FROM_PATH" ]; then
    err "Cannot auto-detect source worktree. Provide --from <path>."
    exit 1
  fi
  log "Auto-detected source: $FROM_PATH"
fi

# Check before normalizing: abspath fails on a path whose parent is missing,
# and under `set -e` that ended the script without a word.
if [ ! -d "$FROM_PATH" ]; then
  err "--from path does not exist or is not a directory: $FROM_PATH"
  exit 1
fi

# Normalize FROM_PATH to absolute path
FROM_PATH=$(abspath "$FROM_PATH")

# Source and destination must differ, whether --from was given or detected.
if [ "$FROM_PATH" = "$REPO_ROOT" ]; then
  err "Source and destination are the same worktree: $FROM_PATH"
  err "Run this from the new worktree, or pass --from <primary worktree>."
  exit 1
fi

log "Repository root: $REPO_ROOT"
log "Linking from: $FROM_PATH"
log "Mode: $( [ "$ABSOLUTE" -eq 1 ] && echo absolute || echo relative ) symlinks"
log "Force: $FORCE | Dry-run: $DRY_RUN"

made_changes=0
blocked=0
for item in "${TARGETS[@]}"; do
  src="$FROM_PATH/$item"
  dst="$REPO_ROOT/$item"

  # Compute link target path
  if [ "$ABSOLUTE" -eq 1 ]; then
    link_target="$src"
  else
    link_target=$(relpath "$REPO_ROOT" "$src")
  fi

  # Nothing to link to: leave the destination exactly as it is. Linking
  # anyway made a dangling symlink, and with --force deleted real data first.
  if [ ! -e "$src" ]; then
    log "Skip (not in source worktree): $item"
    continue
  fi

  # Handle existing destination
  if [ -e "$dst" ] || [ -L "$dst" ]; then
    # If it's already a matching symlink, skip
    if [ -L "$dst" ] && [ "$(readlink "$dst" 2>/dev/null || true)" = "$link_target" ]; then
      log "Exists: $item -> $link_target (ok)"
      continue
    fi
    if [ "$FORCE" -eq 1 ]; then
      if [ -L "$dst" ] || [ ! -d "$dst" ]; then
        # A symlink (to anything) or a regular file. Never recursive.
        log "Removing existing: $dst"
        [ "$DRY_RUN" -eq 1 ] || rm -f -- "$dst"
      elif [ -z "$(ls -A -- "$dst")" ]; then
        log "Removing empty directory: $dst"
        [ "$DRY_RUN" -eq 1 ] || rmdir -- "$dst"
      else
        err "Refusing to delete non-empty directory: $dst"
        err "Move or remove it yourself, then re-run."
        blocked=1
        continue
      fi
    else
      log "Skip (exists, use --force to replace): $dst"
      continue
    fi
  fi

  log "Link: $item -> $link_target"
  if [ "$DRY_RUN" -eq 0 ]; then
    ln -s -- "$link_target" "$dst"
    made_changes=1
  fi
done

if [ "$blocked" -eq 1 ]; then
  err "Some paths were not linked (see above)."
  exit 1
fi

if [ "$DRY_RUN" -eq 1 ]; then
  log "Dry-run complete. No changes made."
else
  if [ "$made_changes" -eq 1 ]; then
    log "Symlink setup complete."
  else
    log "Nothing to do. All links already in place."
  fi
fi
