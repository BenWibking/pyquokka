#!/usr/bin/env bash
# Verified Lix installer for PyQuokka.
#
# Supported platforms (matching flake.nix):
#   - macOS: Apple Silicon only (aarch64-darwin); Intel Macs are not supported
#   - Linux: x86_64-linux, aarch64-linux
#
# Security properties:
#   1. Enforces TLS 1.3 on every download (including redirects), working around
#      macOS /usr/bin/curl rejecting --tlsv1.3 (LibreSSL 3.3.6 / CURLE_NOT_BUILT_IN).
#   2. Downloads both the version-pinned lix-installer binary and the version-pinned
#      Lix release tarball to a temporary directory (never pipes directly to sh).
#   3. Verifies pinned SHA-256 digests for both artifacts before executing the
#      installer, so download integrity does not rely on ECC TLS signatures.
#
# Compatible with macOS system Bash 3.2+ and Linux Bash.

set -euo pipefail

# Pinned Lix release and installer (lix-installer 3.95.0 -> Lix 2.95.2)
LIX_VERSION="2.95.2"
LIX_INSTALLER_ROOT="https://install.lix.systems/lix/${LIX_VERSION}"
LIX_RELEASE_ROOT="https://releases.lix.systems/lix/lix-${LIX_VERSION}"

# Pinned SHA-256 digests for lix-installer binaries (version 2.95.2 / 3.95.0)
SHA256_INSTALLER_AARCH64_DARWIN="3c71fdcfeddac8fa075b626b6e0ddd9ba73af930e47b4fa027e22c7279f596ae"
SHA256_INSTALLER_X86_64_LINUX="57564e78a6d57126661fe5e793de70a72bacf9835ddb7c5c0cbfadf3db21545e"
SHA256_INSTALLER_AARCH64_LINUX="c3433d8b6c63ed19edf43ceb6c8db50fea9da46d24d27423b1f4fcd0ec3cc536"

# Pinned SHA-256 digests for Lix 2.95.2 release tarballs
SHA256_TARBALL_AARCH64_DARWIN="e913209b741e4633acc8cd16e28c395163b5064f8f3211877baaab42d7372f1d"
SHA256_TARBALL_X86_64_LINUX="1f3265d3ef821e723f8c538bca71b537b68553cd7a8cd423e54bdc1185ab5616"
SHA256_TARBALL_AARCH64_LINUX="34e9c78c3e9c039e0a626fc1a90b8e51b7ada1895e80637de67c1aabe2d50e9a"

PYQUOKKA_SUBSTITUTER="https://pyquokka.cachix.org"
PYQUOKKA_PUBLIC_KEY="pyquokka.cachix.org-1:ll9b9JtBhOSIJXjIV24ok1W02HlYjvFW1h4po/da4ew="

usage() {
  cat <<'EOF'
Usage: scripts/install-lix.sh [OPTIONS] [-- LIX_INSTALLER_ARGS...]

Download Lix 2.95.2 and its installer over enforced TLS 1.3, verify pinned
SHA-256 checksums for both artifacts, and install Lix with flakes enabled
(without prompting) and the PyQuokka Cachix binary cache preconfigured.

Supported platforms:
  - macOS on Apple Silicon (aarch64-darwin)
  - Linux on x86_64 (x86_64-linux) and ARM64 (aarch64-linux)

Options:
  --trust-user     Also add extra-trusted-users (@admin on macOS, $USER on Linux)
                   for personal workstations (do not use on shared machines).
  --verify-only    Download and verify TLS 1.3 + SHA-256 checksums, then exit
                   without modifying the system.
  -h, --help       Show this help message.

Any unrecognized arguments (or arguments after --) are passed through to
`lix-installer install` (for example: --no-confirm, --explain).
EOF
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

detect_platform() {
  local os machine translated
  os="$(uname -s)"
  machine="$(uname -m)"

  case "$os" in
    Darwin)
      case "$machine" in
        arm64|aarch64)
          PLATFORM="aarch64-darwin"
          INSTALLER_SHA256="$SHA256_INSTALLER_AARCH64_DARWIN"
          TARBALL_SHA256="$SHA256_TARBALL_AARCH64_DARWIN"
          ;;
        x86_64)
          translated="$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)"
          if [ "$translated" = "1" ]; then
            die "Running under Rosetta 2 (x86_64). Re-run natively on Apple Silicon with: arch -arm64 $0"
          fi
          die "Intel Macs (x86_64-darwin) are not supported. PyQuokka only supports Apple Silicon (arm64) on macOS."
          ;;
        *)
          die "Unsupported macOS architecture: ${machine}. PyQuokka only supports Apple Silicon (arm64) on macOS."
          ;;
      esac
      ;;
    Linux)
      case "$machine" in
        x86_64)
          PLATFORM="x86_64-linux"
          INSTALLER_SHA256="$SHA256_INSTALLER_X86_64_LINUX"
          TARBALL_SHA256="$SHA256_TARBALL_X86_64_LINUX"
          ;;
        aarch64|arm64)
          PLATFORM="aarch64-linux"
          INSTALLER_SHA256="$SHA256_INSTALLER_AARCH64_LINUX"
          TARBALL_SHA256="$SHA256_TARBALL_AARCH64_LINUX"
          ;;
        *)
          die "Unsupported Linux architecture: ${machine} (supported: x86_64, aarch64)."
          ;;
      esac
      ;;
    *)
      die "Unsupported operating system: ${os} (supported: Darwin arm64, Linux x86_64/aarch64)."
      ;;
  esac
}

# Pick a TLS-1.3-capable downloader.
# Preference order:
#   1. Homebrew curl (/opt/homebrew/opt/curl/bin/curl) — OpenSSL 3+, native --tlsv1.3 + ML-KEM
#   2. System curl on Linux / modern curl on PATH — native --tlsv1.3
#   3. GNU wget with OpenSSL/GnuTLS — native --secure-protocol=TLSv1_3
#   4. Stock macOS /usr/bin/curl — downloads to file only, then strictly verifies
#      every TLS handshake in verbose output negotiated TLSv1.3 before returning.
select_downloader() {
  local curl_ver wget_ver

  if [ -x /opt/homebrew/opt/curl/bin/curl ]; then
    DOWNLOADER_MODE="curl-strict"
    DOWNLOADER_BIN="/opt/homebrew/opt/curl/bin/curl"
    return 0
  fi

  if command -v curl >/dev/null 2>&1; then
    curl_ver="$(curl --version 2>/dev/null | head -n 1 || true)"
    case "$curl_ver" in
      *SecureTransport*|*LibreSSL/3.3.*|*LibreSSL/2.*)
        ;;
      *)
        DOWNLOADER_MODE="curl-strict"
        DOWNLOADER_BIN="$(command -v curl)"
        return 0
        ;;
    esac
  fi

  if command -v wget >/dev/null 2>&1; then
    wget_ver="$(wget --version 2>/dev/null || true)"
    if grep -q 'GNU Wget' <<< "$wget_ver" \
       && grep -Eq '\+ssl/(openssl|gnutls)' <<< "$wget_ver"; then
      DOWNLOADER_MODE="wget-strict"
      DOWNLOADER_BIN="$(command -v wget)"
      return 0
    fi
  fi

  if command -v curl >/dev/null 2>&1; then
    DOWNLOADER_MODE="apple-curl-verified"
    DOWNLOADER_BIN="$(command -v curl)"
    return 0
  fi

  die "Neither curl nor wget was found on PATH."
}

fetch_tls13() {
  local url="$1"
  local out="$2"
  local tls_log ssl_lines non_tls13

  case "$DOWNLOADER_MODE" in
    curl-strict)
      "$DOWNLOADER_BIN" --proto '=https' --proto-redir '=https' --tlsv1.3 \
        -sSf -L -o "$out" "$url"
      ;;
    wget-strict)
      "$DOWNLOADER_BIN" --https-only --secure-protocol=TLSv1_3 \
        -q -O "$out" "$url"
      ;;
    apple-curl-verified)
      # Unset CURL_SSL_BACKEND so Apple curl cannot be forced onto SecureTransport
      # (which only supports up to TLS 1.2).
      tls_log="${TMPDIR_WORK}/tls-handshake.log"
      rm -f "$tls_log"
      if ! env -u CURL_SSL_BACKEND "$DOWNLOADER_BIN" \
        --proto '=https' --proto-redir '=https' \
        -sSf -L -v -o "$out" "$url" 2>"$tls_log"; then
        rm -f "$out"
        cat "$tls_log" >&2
        die "Download failed for ${url}"
      fi

      ssl_lines="$(grep -E '^\* SSL connection using ' "$tls_log" || true)"
      if [ -z "$ssl_lines" ]; then
        rm -f "$out"
        die "Could not verify TLS version from curl handshake log for ${url}"
      fi
      non_tls13="$(printf '%s\n' "$ssl_lines" | grep -v 'SSL connection using TLSv1\.3 ' || true)"
      if [ -n "$non_tls13" ]; then
        rm -f "$out"
        printf 'Observed non-TLS-1.3 handshake(s):\n%s\n' "$non_tls13" >&2
        die "Refusing download from ${url}: connection did not enforce TLS 1.3"
      fi
      ;;
    *)
      die "Internal error: unknown downloader mode ${DOWNLOADER_MODE}"
      ;;
  esac
}

sha256_file() {
  local file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$file" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$file" | awk '{print $1}'
  else
    die "Neither sha256sum nor shasum is available to verify checksums."
  fi
}

verify_sha256() {
  local file="$1"
  local expected="$2"
  local label="$3"
  local actual

  actual="$(sha256_file "$file")"
  if [ "$actual" != "$expected" ]; then
    rm -f "$file"
    printf 'SHA-256 mismatch for %s!\n  expected: %s\n  actual:   %s\n' \
      "$label" "$expected" "$actual" >&2
    exit 1
  fi
}

args_has_flag() {
  local flag="$1"
  shift
  local arg
  for arg in "$@"; do
    case "$arg" in
      "$flag"|"$flag"=*)
        return 0
        ;;
    esac
  done
  return 1
}

# Select an explicit lix-installer planner subcommand matching lix-installer's
# BuiltinPlanner::default() heuristics.
#
# Passing an explicit planner subcommand to `lix-installer install` skips the
# interactive "Enable flakes?" prompt while keeping flakes enabled by default
# (in lix-installer 3.95.0, `--enable-flakes` is an ArgAction::SetFalse flag
# that disables flakes!) and preserving the final install-plan confirmation
# prompt (unless --no-confirm is passed).
select_planner() {
  local os_id=""
  PLANNER_EXTRA_ARGS=()

  case "$PLATFORM" in
    aarch64-darwin)
      PLANNER="macos"
      # When `install macos` is invoked explicitly, clap defaults --encrypt to
      # false instead of None (auto-detect via FileVault). Mirror Macos::plan()'s
      # fdesetup check so FileVault Macs still get an encrypted Nix Store volume.
      if ! args_has_flag --encrypt "$@" \
         && [ -x /usr/bin/fdesetup ] \
         && [ "$(/usr/bin/fdesetup isactive 2>/dev/null || true)" = "true" ]; then
        PLANNER_EXTRA_ARGS=(--encrypt true)
      fi
      ;;
    x86_64-linux|aarch64-linux)
      if [ -r /etc/os-release ]; then
        os_id="$(awk -F= '$1 == "ID" { gsub(/["'\'']/, "", $2); print $2; exit }' /etc/os-release 2>/dev/null || true)"
      fi
      if [ "$PLATFORM" = "x86_64-linux" ] && [ "$os_id" = "steamos" ]; then
        PLANNER="steam-deck"
      elif command -v ostree >/dev/null 2>&1 && ostree remote list >/dev/null 2>&1; then
        PLANNER="ostree"
      else
        PLANNER="linux"
        # When `install linux` is invoked explicitly, clap defaults start_daemon
        # to true instead of checking whether systemd is running. Mirror
        # InitSettings::default()'s linux_detect_systemd_started() check.
        if ! args_has_flag --no-start-daemon "$@" \
           && ! { [ -d /run/systemd/system ] && systemctl status >/dev/null 2>&1; }; then
          PLANNER_EXTRA_ARGS=(--no-start-daemon)
        fi
      fi
      ;;
    *)
      die "Internal error: cannot determine planner for platform ${PLATFORM}"
      ;;
  esac
}

main() {
  local trust_user=0
  local verify_only=0
  local passthrough_args=()

  while [ "$#" -gt 0 ]; do
    case "$1" in
      --trust-user)
        trust_user=1
        shift
        ;;
      --verify-only)
        verify_only=1
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      --)
        shift
        while [ "$#" -gt 0 ]; do
          passthrough_args+=("$1")
          shift
        done
        ;;
      *)
        passthrough_args+=("$1")
        shift
        ;;
    esac
  done

  detect_platform
  select_downloader

  TMPDIR_WORK="$(mktemp -d "${TMPDIR:-/tmp}/pyquokka-lix-install.XXXXXX")"
  trap 'rm -rf "$TMPDIR_WORK"' EXIT

  local installer_url="${LIX_INSTALLER_ROOT}/lix-installer-${PLATFORM}"
  local tarball_url="${LIX_RELEASE_ROOT}/lix-${LIX_VERSION}-${PLATFORM}.tar.xz"
  local installer_path="${TMPDIR_WORK}/lix-installer-${PLATFORM}"
  local tarball_path="${TMPDIR_WORK}/lix-${LIX_VERSION}-${PLATFORM}.tar.xz"

  printf 'Platform:   %s\n' "$PLATFORM"
  printf 'Lix:        %s\n' "$LIX_VERSION"
  printf 'Downloader: %s (%s, TLS 1.3 enforced)\n' "$DOWNLOADER_BIN" "$DOWNLOADER_MODE"

  printf 'Fetching lix-installer over TLS 1.3...\n'
  fetch_tls13 "$installer_url" "$installer_path"
  verify_sha256 "$installer_path" "$INSTALLER_SHA256" "lix-installer-${PLATFORM}"
  printf 'Verified SHA-256: lix-installer-%s\n' "$PLATFORM"

  printf 'Fetching Lix %s tarball over TLS 1.3...\n' "$LIX_VERSION"
  fetch_tls13 "$tarball_url" "$tarball_path"
  verify_sha256 "$tarball_path" "$TARBALL_SHA256" "lix-${LIX_VERSION}-${PLATFORM}.tar.xz"
  printf 'Verified SHA-256: lix-%s-%s.tar.xz\n' "$LIX_VERSION" "$PLATFORM"

  if [ "$verify_only" -eq 1 ]; then
    printf 'Verification succeeded (--verify-only); skipping installation.\n'
    exit 0
  fi

  chmod 700 "$installer_path"

  PLANNER=""
  PLANNER_EXTRA_ARGS=()
  if [ "${#passthrough_args[@]}" -gt 0 ]; then
    case "${passthrough_args[0]}" in
      macos|linux|ostree|steam-deck)
        PLANNER="${passthrough_args[0]}"
        if [ "${#passthrough_args[@]}" -eq 1 ]; then
          passthrough_args=()
        else
          passthrough_args=("${passthrough_args[@]:1}")
        fi
        ;;
    esac
  fi

  if [ -z "$PLANNER" ]; then
    select_planner "${passthrough_args[@]+"${passthrough_args[@]}"}"
  fi

  local install_args=(
    install
    "$PLANNER"
    --nix-package-url "file://${tarball_path}"
    --extra-conf "extra-substituters = ${PYQUOKKA_SUBSTITUTER}"
    --extra-conf "extra-trusted-public-keys = ${PYQUOKKA_PUBLIC_KEY}"
  )

  if [ "${#PLANNER_EXTRA_ARGS[@]}" -gt 0 ]; then
    install_args+=("${PLANNER_EXTRA_ARGS[@]}")
  fi

  if [ "$trust_user" -eq 1 ]; then
    if [ "$PLATFORM" = "aarch64-darwin" ]; then
      install_args+=(--extra-conf "extra-trusted-users = @admin")
    else
      install_args+=(--extra-conf "extra-trusted-users = ${USER:?USER must be set for --trust-user}")
    fi
  fi

  "$installer_path" "${install_args[@]}" "${passthrough_args[@]+"${passthrough_args[@]}"}"
}

main "$@"
