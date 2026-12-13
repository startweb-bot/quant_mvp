#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
AGENTS_DIR="${HOME}/Library/LaunchAgents"
TEMPLATES=(
  "com.quantmvp.watch.morning.plist"
  "com.quantmvp.watch.hk.plist"
  "com.quantmvp.signal.plist"
)

ACTION="${1:-status}"
mkdir -p "${AGENTS_DIR}" "${PROJECT_DIR}/reports"

case "${ACTION}" in
  install)
    for name in "${TEMPLATES[@]}"; do
      src="${PROJECT_DIR}/scripts/${name}.template"
      dst="${AGENTS_DIR}/${name}"
      sed "s|__PROJECT_DIR__|${PROJECT_DIR}|g" "${src}" > "${dst}"
      launchctl unload "${dst}" 2>/dev/null || true
      launchctl load "${dst}"
      echo "Installed & loaded: ${dst}"
    done
    ;;
  uninstall)
    for name in "${TEMPLATES[@]}"; do
      dst="${AGENTS_DIR}/${name}"
      launchctl unload "${dst}" 2>/dev/null || true
      rm -f "${dst}"
      echo "Unloaded & removed: ${dst}"
    done
    ;;
  status)
    launchctl list | grep -E "com\.quantmvp\." || echo "No quantmvp launchd jobs currently loaded."
    ;;
  *)
    echo "Usage: $0 [install|uninstall|status]"
    exit 1
    ;;
esac
