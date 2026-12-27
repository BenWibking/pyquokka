# Nix and Lix setup (macOS and Linux)

PyQuokka's reproducible shell, packages, and CI checks are defined in
[`flake.nix`](https://github.com/BenWibking/pyquokka/blob/main/flake.nix), with
prebuilt binaries for AMReX, MPICH, and the toolchain hosted on Cachix
(`https://pyquokka.cachix.org`).

We recommend installing **[Lix](https://lix.systems)**, a community-run,
drop-in implementation of Nix. Its installer works identically on macOS and
Linux, enables `nix-command` and `flakes` out of the box, configures the
PyQuokka binary cache in the same install command (no manual `nix.conf` edits or
daemon restarts), and includes a built-in uninstaller.

> **Already have Nix or Lix installed?** Skip to
> [Existing Nix or Lix installations](#existing-nix-or-lix-installations).
>
> **Running on an HPC cluster?** You do not need Nix on the cluster—see
> [HPC and containers (Apptainer)](user/hpc-and-containers.md).
>
> **Maintaining or consuming a custom fork?** You can distribute and compose Nix
> patch overlays without submitting PRs upstream—see
> [Distributing fork patches with Nix](developer/nix-patches-for-forks.md).

## Install Lix (Apple Silicon macOS and Linux)

PyQuokka supports **macOS on Apple Silicon (`aarch64-darwin`)** and **Linux
(`x86_64-linux`, `aarch64-linux`)**. Intel Macs (`x86_64-darwin`) are not
supported by PyQuokka or current Lix releases.

From the repository root, run the verified installer script
([`scripts/install-lix.sh`](https://github.com/BenWibking/pyquokka/blob/main/scripts/install-lix.sh)):

```bash
./scripts/install-lix.sh
```

What this script does (instead of an unverified `curl ... | sh` pipeline):

- Rejects unsupported platforms (including Intel Macs and Rosetta 2 shells on
  Apple Silicon).
- Enforces **TLS 1.3** on every download (including redirects), using Homebrew
  `curl` / OpenSSL `wget` when available or verifying the TLS 1.3 handshake on
  stock macOS `/usr/bin/curl` (whose LibreSSL 3.3.6 build rejects `--tlsv1.3`).
- Downloads both the version-pinned `lix-installer` binary and the
  version-pinned Lix release tarball to a temporary directory and checks their
  **pinned SHA-256 digests** before executing anything, so installer integrity
  does not rely solely on ECC TLS certificates.
- Installs Lix from the verified local tarball (`--nix-package-url file://...`)
  with flakes enabled (without prompting) and `https://pyquokka.cachix.org` plus
  its signing key preconfigured.

Close and reopen your terminal (or start a new login shell) so `nix` is on
`PATH`.

> **Personal workstation (optional):** If you also want your user account
> trusted by `nix-daemon` for per-flake `nixConfig` settings and `cachix use`,
> pass `--trust-user`:
>
> ```bash
> ./scripts/install-lix.sh --trust-user
> ```
>
> This adds `extra-trusted-users = @admin` on macOS or
> `extra-trusted-users = $USER` on Linux. Do **not** use `--trust-user` on
> shared multi-user machines (trusted Nix users are effectively root-equivalent
> for `nix-daemon`). Any additional flags (such as `--no-confirm`) are forwarded
> to `lix-installer install`. You can also run
> `./scripts/install-lix.sh --verify-only` to verify TLS 1.3 downloads and
> SHA-256 checksums without modifying the system.

> **WSL2:** Make sure `systemd=true` is enabled under `[boot]` in
> `/etc/wsl.conf` and restart WSL (`wsl --shutdown`) before running the
> installer.

> **NixOS:** Do not run the installer on NixOS. Configure `nix.settings` in
> `/etc/nixos/configuration.nix` instead (see
> [NixOS configuration](#nixos-configuration) below).

## Verify and build PyQuokka

*(Optional)* Confirm that Nix/Lix sees `nix-command`, `flakes`, both
`cache.nixos.org` and `pyquokka.cachix.org`, and the PyQuokka signing key:

```bash
nix config show | grep -E '^(experimental-features|substituters|trusted-public-keys|trusted-users)'
```

You should see:

- `experimental-features` containing `nix-command` and `flakes`
- `substituters` containing both `https://cache.nixos.org` and
  `https://pyquokka.cachix.org`
- `trusted-public-keys` containing both `cache.nixos.org-1:...` and
  `pyquokka.cachix.org-1:ll9b9JtBhOSIJXjIV24ok1W02HlYjvFW1h4po/da4ew=`

Then enter the development shell and build PyQuokka from the repository root:

```bash
nix develop
make
```

The installer configures the cache and signing key in `/etc/nix/nix.conf`. The
flake does not request these settings, so `nix develop` needs neither a flake
trust prompt nor `--trust-user`. If you installed Nix or Lix another way,
[configure the cache once](#existing-nix-or-lix-installations).

On first use, Nix/Lix should download store paths (`copying path ... from
'https://pyquokka.cachix.org'`) rather than building `mpich` or `amrex` from
source. The shell automatically selects a local virtual environment under
`build/` that inherits the pinned Nix packages; no manual activation or `pip`
commands are needed. `make` installs both 1D and 2D backends in editable mode.
Use `make 1d` or `make 2d` if you only want to build a single dimension locally.

## Existing Nix or Lix installations

If you already have Nix or Lix installed without flakes or the PyQuokka binary
cache configured, append the settings to `/etc/nix/nix.conf` (always using the
`extra-*` prefixes so you **append** to Nix's defaults rather than overwriting
`https://cache.nixos.org`) and restart `nix-daemon`.

*(If you use Determinate Nix, put these lines in `/etc/nix/nix.custom.conf`
instead of `/etc/nix/nix.conf` and restart
`system/systems.determinate.nix-daemon` on macOS.)*

### Configure `/etc/nix/nix.conf` (macOS and non-NixOS Linux)

```bash
sudo tee -a /etc/nix/nix.conf >/dev/null <<'EOF'

# PyQuokka: enable flakes and prebuilt Cachix binary cache
extra-experimental-features = nix-command flakes
extra-substituters = https://pyquokka.cachix.org
extra-trusted-public-keys = pyquokka.cachix.org-1:ll9b9JtBhOSIJXjIV24ok1W02HlYjvFW1h4po/da4ew=
EOF
```

Optionally, on a personal workstation, trust your user account:

```bash
# macOS (or replace @admin with "$USER")
echo "extra-trusted-users = @admin" | sudo tee -a /etc/nix/nix.conf

# Linux
echo "extra-trusted-users = $USER" | sudo tee -a /etc/nix/nix.conf
```

### Restart `nix-daemon`

In a multi-user installation, `nix-daemon` reads `/etc/nix/nix.conf` only at
startup. **Changes do not take effect until you restart the daemon.**

```bash
# macOS
sudo launchctl kickstart -k system/org.nixos.nix-daemon

# Linux (systemd)
sudo systemctl restart nix-daemon
```

Then verify with `nix config show` in
[Verify and build PyQuokka](#verify-and-build-pyquokka). *(On Nix versions older
than 2.20, use `nix show-config` instead of `nix config show`.)*

### NixOS configuration

On NixOS, add the following to `/etc/nixos/configuration.nix` and run
`sudo nixos-rebuild switch`:

```nix
nix.settings = {
  experimental-features = [ "nix-command" "flakes" ];
  extra-substituters = [ "https://pyquokka.cachix.org" ];
  extra-trusted-public-keys = [
    "pyquokka.cachix.org-1:ll9b9JtBhOSIJXjIV24ok1W02HlYjvFW1h4po/da4ew="
  ];
  # Optional on personal machines:
  # extra-trusted-users = [ "your-username" ];
};
```

## Optional: auto-load with `direnv`

The repository includes `.envrc` (`use flake`). If you have `direnv` and
`nix-direnv` installed, run `direnv allow` once in the repository root after
completing setup and your initial build. You can then run `make`, `pyquokka`,
and `pytest` directly without entering `nix develop` first.

Do not run `direnv allow` while a manual `nix develop` is actively building, as
concurrent Nix evaluations can contend on the eval cache or store locks.

## Uninstalling Lix

If you installed via the Lix installer above, you can cleanly remove Lix (the
daemon, build users, shell hooks, and `/nix` store or APFS volume) at any time:

```bash
/nix/nix-installer uninstall
```

## Troubleshooting

### `error: experimental Nix feature 'nix-command' (or 'flakes') is disabled`

`nix-command` and `flakes` are not yet active in your existing Nix
configuration. Add `extra-experimental-features = nix-command flakes` to
`/etc/nix/nix.conf` and restart `nix-daemon` (see
[Existing Nix or Lix installations](#existing-nix-or-lix-installations)).

### `warning: ignoring untrusted substituter 'https://pyquokka.cachix.org', you are not a trusted user`

The daemon does not trust the cache requested by your client. Check that the
cache URL and signing key are configured for the daemon in `/etc/nix/nix.conf`,
not only in `~/.config/nix/nix.conf`. Follow
[Existing Nix or Lix installations](#existing-nix-or-lix-installations) and
restart the daemon, then retry `nix develop`.

### Standard packages start building from source (`cache.nixos.org` missing)

This happens if `substituters =` or `trusted-public-keys =` was used without
the `extra-` prefix, overwriting Nix's built-in defaults. Change those lines in
`/etc/nix/nix.conf` (and `~/.config/nix/nix.conf`, if present) to
`extra-substituters =` and `extra-trusted-public-keys =`, then restart
`nix-daemon`.

### `SQLite database '.../eval-cache-v6/....sqlite' is busy` or `waiting for lock on '/nix/store/...'`

Two Nix commands (for example, `direnv` in the background and a manual
`nix develop`, or an interrupted build whose daemon worker has not exited yet)
are accessing the same eval cache or store path simultaneously. Wait for the
other process to finish, or restart `nix-daemon` if an interrupted source build
is still holding the lock.
