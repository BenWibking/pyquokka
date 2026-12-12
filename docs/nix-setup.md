# Nix Setup (macOS and Linux)

PyQuokka's reproducible development shell and CI checks are defined in
[`flake.nix`](https://github.com/BenWibking/pyquokka/blob/main/flake.nix), with
prebuilt binaries for AMReX, MPICH, and the toolchain hosted on Cachix
(`https://pyquokka.cachix.org`).

A default Nix installation has two settings that commonly trip up first-time
users:

1. **Flakes and the modern CLI are disabled by default** in the official Nix
   installer, causing `nix develop` to fail with
   `experimental Nix feature 'nix-command' is disabled`.
2. **The multi-user `nix-daemon` ignores untrusted binary caches**, even if you
   answer `y` to Nix's interactive prompts for `flake.nix`'s `nixConfig`. When
   that happens, Nix prints `warning: ignoring untrusted substituter` and
   silently falls back to compiling MPICH and AMReX from source.

Follow the one-time setup below before running `nix develop`.

---

## 1. Install Nix

### macOS (Apple Silicon / Intel)

Install multi-user Nix using the official installer:

```bash
sh <(curl --proto '=https' --tlsv1.2 -L https://nixos.org/nix/install)
```

Close and reopen your terminal (or start a new login shell) so `nix` is on
`PATH`.

### Linux (non-NixOS)

Install multi-user Nix with the daemon enabled:

```bash
sh <(curl --proto '=https' --tlsv1.2 -L https://nixos.org/nix/install) --daemon
```

Close and reopen your terminal so `nix` is on `PATH`.

> **NixOS:** Do not edit `/etc/nix/nix.conf` directly. Add the equivalent
> settings under `nix.settings` in `/etc/nixos/configuration.nix` (see
> [NixOS configuration](#nixos-configuration) below) and run
> `sudo nixos-rebuild switch`.

---

## 2. Enable Flakes and the PyQuokka Binary Cache

Configure the Nix daemon system-wide so it enables `nix-command` and `flakes`
and trusts the `pyquokka` Cachix binary cache. Always use the `extra-*`
prefixes so you **append** to Nix's defaults rather than overwriting
`https://cache.nixos.org`.

### macOS and non-NixOS Linux (multi-user Nix)

```bash
sudo tee -a /etc/nix/nix.conf >/dev/null <<'EOF'

# PyQuokka: enable flakes and prebuilt Cachix binary cache
extra-experimental-features = nix-command flakes
extra-substituters = https://pyquokka.cachix.org
extra-trusted-public-keys = pyquokka.cachix.org-1:ll9b9JtBhOSIJXjIV24ok1W02HlYjvFW1h4po/da4ew=
EOF
```

### Optional: Trust your user account (personal workstations)

Because `flake.nix` declares `nixConfig` for the PyQuokka cache, Nix will
prompt once on your first `nix develop`:

- **Personal macOS or Linux workstation (recommended):** Add your user (or the
  macOS `@admin` group) to `extra-trusted-users` so Nix accepts flake cache
  settings and `cachix use` without warnings:

  ```bash
  # macOS (or replace @admin with "$USER")
  echo "extra-trusted-users = @admin" | sudo tee -a /etc/nix/nix.conf

  # Linux
  echo "extra-trusted-users = $USER" | sudo tee -a /etc/nix/nix.conf
  ```

  When `nix develop`
  prompts for `extra-substituters` and `extra-trusted-public-keys`, answer `y`
  and `y` to permanently trust them.

- **Shared multi-user machines:** Do **not** add unprivileged accounts to
  `extra-trusted-users` (trusted Nix users are effectively root-equivalent for
  the Nix daemon). Keep the `extra-substituters` and
  `extra-trusted-public-keys` lines in `/etc/nix/nix.conf` above. On your first
  `nix develop`, answer `N` (do not accept the per-flake override) and `y`
  (remember this choice): `nix-daemon` will still pull binaries from
  `https://pyquokka.cachix.org` via `/etc/nix/nix.conf` with no warnings.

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

---

## 3. Restart `nix-daemon`

In a multi-user installation, `nix-daemon` reads `/etc/nix/nix.conf` only at
startup. **Changes do not take effect until you restart the daemon.**

### macOS

```bash
sudo launchctl kickstart -k system/org.nixos.nix-daemon
```

### Linux (systemd)

```bash
sudo systemctl restart nix-daemon
```

---

## 4. Verify Before Running `nix develop`

Confirm that Nix sees `nix-command`, `flakes`, both `cache.nixos.org` and
`pyquokka.cachix.org`, and the PyQuokka signing key:

```bash
nix config show | grep -E '^(experimental-features|substituters|trusted-public-keys|trusted-users)'
```

*(On Nix versions older than 2.20, use `nix show-config` instead of
`nix config show`.)*

You should see:

- `experimental-features` containing `nix-command` and `flakes`
- `substituters` containing both `https://cache.nixos.org` and
  `https://pyquokka.cachix.org`
- `trusted-public-keys` containing both `cache.nixos.org-1:...` and
  `pyquokka.cachix.org-1:ll9b9JtBhOSIJXjIV24ok1W02HlYjvFW1h4po/da4ew=`

Once verified, build PyQuokka from the repository root:

```bash
nix develop
make
```

On first use, Nix should download store paths (`copying path ... from
'https://pyquokka.cachix.org'`) rather than building `mpich` or `amrex` from
source. The shell automatically selects a local virtual environment under
`build/` that inherits the pinned Nix packages. No manual activation or pip
commands are needed. `make` installs both 1D and 2D backends in editable mode.
Use `make 1d` or `make 2d` only if you want to install a single backend.

---

## 5. Optional: Auto-load with `direnv`

The repository includes `.envrc` (`use flake`). If you have `direnv` and
`nix-direnv` installed, run `direnv allow` once in the repository root after
completing Steps 1–4. Then use `make` without entering `nix develop` first.
Do not run `direnv allow` while a manual `nix develop` is
actively building, as concurrent Nix evaluations can contend on the eval cache
or store locks.

---

## Troubleshooting Common Footguns

### `error: experimental Nix feature 'nix-command' (or 'flakes') is disabled`

`nix-command` and `flakes` are not yet active in your Nix configuration. Add
`extra-experimental-features = nix-command flakes` as shown in Step 2 (or
`~/.config/nix/nix.conf` for client-only CLI use) and restart `nix-daemon`.

### `warning: ignoring untrusted substituter 'https://pyquokka.cachix.org', you are not a trusted user`

Your multi-user `nix-daemon` rejected the cache settings from `flake.nix` (or
`~/.config/nix/nix.conf`) and is falling back to compiling MPICH and AMReX from
source.

1. Press `Ctrl-C` to cancel the source build.
2. Add `extra-substituters` and `extra-trusted-public-keys` (and optionally
   `extra-trusted-users`) to `/etc/nix/nix.conf` as in Step 2.
3. Restart `nix-daemon` (Step 3) — this also clears any lingering local build
   activity from the interrupted run.
4. Verify with `nix config show` (Step 4), then re-run `nix develop`.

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
other process to finish, or restart `nix-daemon` (Step 3) if an interrupted
source build is still holding the lock.

### Resetting saved `nixConfig` prompt answers

Nix stores answers to interactive `flake.nix` trust prompts in
`~/.local/share/nix/trusted-settings.json`. Delete or edit that file if you
want Nix to prompt again after updating your daemon configuration.
