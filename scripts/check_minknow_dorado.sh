#!/usr/bin/env bash
set -euo pipefail

SOCKET="${DORADO_SOCKET_PATH:-/var/lib/minknow/data/.dorado/dorado-basecall-server.sock}"
SOCKET_DIR="$(dirname "${SOCKET}")"
MINKNOW_GROUP="${MINKNOW_GROUP:-minknow}"
FIX_PERMISSIONS=0

if [[ "${1:-}" == "--fix-permissions" ]]; then
    FIX_PERMISSIONS=1
elif [[ -n "${1:-}" ]]; then
    echo "Usage: $0 [--fix-permissions]" >&2
    exit 2
fi

fail=0

if ! getent group "${MINKNOW_GROUP}" >/dev/null; then
    echo "ERROR: MinKNOW group does not exist: ${MINKNOW_GROUP}" >&2
    fail=1
elif ! id -nG | tr ' ' '\n' | grep -Fxq "${MINKNOW_GROUP}"; then
    echo "ERROR: ${USER:-current user} does not have active ${MINKNOW_GROUP} group membership." >&2
    echo "Run: sudo usermod -a -G ${MINKNOW_GROUP} \"${USER:-$(id -un)}\"" >&2
    echo "Then log out and back in, or reboot, before continuing." >&2
    fail=1
fi

for service in minknow.service doradod.service; do
    if ! systemctl is-active --quiet "${service}"; then
        echo "ERROR: ${service} is not active." >&2
        fail=1
    fi
done

if [[ ! -d "${SOCKET_DIR}" ]]; then
    echo "ERROR: Dorado socket directory does not exist: ${SOCKET_DIR}" >&2
    fail=1
elif [[ "$(stat -c '%G' "${SOCKET_DIR}")" != "${MINKNOW_GROUP}" ]]; then
    echo "ERROR: Dorado socket directory is not owned by group ${MINKNOW_GROUP}." >&2
    echo "Inspect it with: sudo ls -ld \"${SOCKET_DIR}\"" >&2
    fail=1
elif (( FIX_PERMISSIONS )); then
    if (( fail )); then
        echo "ERROR: Resolve group/service errors before changing socket permissions." >&2
        exit 1
    fi
    if [[ ! -S "${SOCKET}" ]]; then
        echo "ERROR: Dorado socket does not exist: ${SOCKET}" >&2
        exit 1
    fi
    if [[ "$(stat -c '%G' "${SOCKET}")" != "${MINKNOW_GROUP}" ]]; then
        echo "ERROR: Dorado socket is not owned by group ${MINKNOW_GROUP}." >&2
        echo "Inspect it with: sudo ls -l \"${SOCKET}\"" >&2
        exit 1
    fi
    echo "Granting the ${MINKNOW_GROUP} group directory traversal and socket write access."
    sudo chmod g+rx "${SOCKET_DIR}"
    sudo chmod g+rw "${SOCKET}"
fi

if [[ -d "${SOCKET_DIR}" && ! -x "${SOCKET_DIR}" ]]; then
    echo "ERROR: Cannot traverse Dorado socket directory: ${SOCKET_DIR}" >&2
    echo "Run: bash scripts/check_minknow_dorado.sh --fix-permissions" >&2
    fail=1
elif [[ ! -S "${SOCKET}" ]]; then
    echo "ERROR: Dorado socket is absent or inaccessible: ${SOCKET}" >&2
    echo "Confirm doradod is active and rerun this check." >&2
    fail=1
elif [[ "$(stat -c '%G' "${SOCKET}")" != "${MINKNOW_GROUP}" ]]; then
    echo "ERROR: Dorado socket is not owned by group ${MINKNOW_GROUP}." >&2
    echo "Inspect it with: sudo ls -l \"${SOCKET}\"" >&2
    fail=1
elif [[ ! -w "${SOCKET}" ]]; then
    echo "ERROR: Dorado socket is not writable by ${USER:-$(id -un)}: ${SOCKET}" >&2
    echo "Run: bash scripts/check_minknow_dorado.sh --fix-permissions" >&2
    fail=1
fi

if (( fail )); then
    exit 1
fi

echo "MinKNOW/Dorado preflight passed."
echo "Socket: ${SOCKET}"
