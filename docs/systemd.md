# Run Aximem as a systemd service

This guide runs the HTTP server of Aximem as a system service on a Linux host: its own unprivileged account, the program
outside every home directory, the settings and secrets in one protected file, and the NVIDIA GPU kept working under the
hardening of systemd. The example files are in [`contrib/systemd/`](../contrib/systemd/):

| File | What it is |
|---|---|
| [`aximem.service`](../contrib/systemd/aximem.service) | The server, commented line by line |
| [`aximem.env.example`](../contrib/systemd/aximem.env.example) | The template of `/etc/aximem/aximem.env`: settings and secrets |
| [`aximem-export.service`](../contrib/systemd/aximem-export.service), [`aximem-export.timer`](../contrib/systemd/aximem-export.timer) | A daily `aximem-admin export` (optional) |

They are examples to read and adapt, not a supported installer. The paths below are the ones the files use: change them in
both places.

## Prerequisites

- A Linux host with systemd, an NVIDIA GPU and a driver of version R580 or newer ([GPU models](gpu-models.md#host-requirements)).
  Check it with `nvidia-smi`.
- A Qdrant server of version 1.20.0 or newer that the host can reach, and its API key if it has one
  ([Qdrant](../README.md#qdrant)).
- [uv](https://docs.astral.sh/uv/) for the install, and about 5 GB under `/opt/aximem` (the TensorRT and CUDA libraries).
- Internet access for the first start, which fetches the two model files from Hugging Face once. Without it, copy the model
  directories first ([Model files and offline hosts](gpu-models.md#model-files-and-offline-hosts)).

## 1. Create the account and the directories

```bash
sudo useradd --system --user-group --home-dir /var/lib/aximem --shell /usr/sbin/nologin aximem
sudo install -d -m 0755 /opt/aximem
sudo install -d -o root -g aximem -m 0750 /etc/aximem
```

`/var/lib/aximem` is created by the unit (`StateDirectory=aximem`), owned by the account, with mode 0700. It holds the model
files, the TensorRT engines, the token-counter data and `aximem-admin backup` sets. Nothing in this setup lives in a home
directory, because the unit hides `/home` from the service.

## 2. Install the program

The program is a uv tool, installed as root into `/opt/aximem` so that the service can run it and cannot change it:

```bash
sudo env UV_TOOL_DIR=/opt/aximem/tool UV_TOOL_BIN_DIR=/opt/aximem/bin UV_PYTHON_INSTALL_DIR=/opt/aximem/python \
  "$(command -v uv)" tool install --managed-python --python 3.14 --extra-index-url https://pypi.nvidia.com aximem
/opt/aximem/bin/aximem --version
```

The install puts two commands in `/opt/aximem/bin`. `aximem-admin` is the operator's command: the unit runs `aximem-admin serve`,
and it reads the Qdrant key. `aximem` is the client: it talks to a running server over HTTP and never opens Qdrant, so it is the
one to give to an agent ([Security: Two CLIs](security.md#two-clis)). To let only the service account and root run `aximem-admin`,
change the mode of the script the link points to (an install again resets it, so repeat it after every install and upgrade):

```bash
sudo chown root:aximem "$(readlink -f /opt/aximem/bin/aximem-admin)"
sudo chmod 750 "$(readlink -f /opt/aximem/bin/aximem-admin)"
```

This stops a mistaken run by another account. It is not a wall: the wall is the account that holds the key and the mode of
`/etc/aximem/aximem.env`.

`--managed-python` puts the Python 3.14 that Aximem needs under `/opt/aximem/python`, so the host's Python is not used.
`--extra-index-url` is the NVIDIA index that holds the real TensorRT packages ([Installing the package](../README.md#installing-the-package)).
Run it with a root `umask` of `022`: the service account must be able to read and execute everything under `/opt/aximem`.

> **Note**: the first `aximem` release is pending (see the README). Until it is out, replace the last word of the command with
> `"git+https://github.com/Axiumine/aximem"`, or with the path of a built wheel.

## 3. Write the settings file

```bash
sudo install -o root -g aximem -m 0640 contrib/systemd/aximem.env.example /etc/aximem/aximem.env
sudoedit /etc/aximem/aximem.env
```

(Run the first command from a clone of the repository, or download the file from `contrib/systemd/` first.) Set `QDRANT_URL`
and, if Qdrant has a key, `QDRANT_API_KEY`. `AUTH_MODE` has no default and the server refuses to start without it; the
template sets `none`, which the server accepts only on a loopback bind, as the unit uses.

systemd reads this file as root, so the service account needs no access to it; the group read is for the operator commands
in [step 7](#7-run-an-operator-command-with-the-environment-of-the-service). The format is that of systemd: one `KEY=VALUE`
per line, **no comment after a value** (the `#` would be part of the value), and single quotes around JSON. The unit sets the
directories of the models and engines (`EMBEDDING_MODEL_DIR` and the like) and `TIKTOKEN_CACHE_DIR`; everything else is
here. Variables of the unit and of this file are in the environment of the process, so they take precedence over the
settings files the server also reads (`/var/lib/aximem/.config/aximem/.env`, and a `.env` in the working directory); when the
unit and this file set the same variable, this file wins.

## 4. Install the unit and start it

```bash
sudo install -m 0644 contrib/systemd/aximem.service /etc/systemd/system/aximem.service
sudo systemctl daemon-reload
sudo systemctl enable --now aximem
```

## 5. Check it

```bash
systemctl status aximem
journalctl -u aximem -f
curl http://127.0.0.1:8020/health
```

`/health` answers `{"status":"healthy", ...}` without a credential once both engines are loaded.

**The first start takes longer.** The server fetches the two model files, then builds a TensorRT engine for each model for
this GPU (about 6 to 9 seconds each, [Engine cache](gpu-models.md#engine-cache)): about half a minute in all on a fast
connection, and the service restarts on its own while the GPU or Qdrant is not ready. Later starts load the cached engines in
a few seconds. A new driver or TensorRT version, or a changed batch size, builds the engines again once.

## 6. Reach it from a client

Register `http://127.0.0.1:8020/mcp` in your MCP client; the HTTP sections of the [Connectivity Guide](connectivity_guide.md)
show the command for each client, for example
`claude mcp add --transport http --scope user aximem http://127.0.0.1:8020/mcp`. The terminal client reaches the same server:
`aximem auth login --server http://127.0.0.1:8020`, then `aximem memory search ...` (the [README](../README.md#cli) lists the verbs).

To let other hosts reach it, do not keep `AUTH_MODE=none`. In `/etc/aximem/aximem.env` choose `static`, `jwt` or
`introspection` (the template lists the settings of each; [Authentication](configuration.md#authentication-configuration)) and
turn on TLS, either with `SERVER_SSL_CERTFILE` and `SERVER_SSL_KEYFILE` (the files readable by the `aximem` account) or with a
reverse proxy that terminates it ([Serve TLS](configuration.md#serve-tls)). Then change `--host` in `ExecStart` (a drop-in
made with `sudo systemctl edit aximem`: an empty `ExecStart=` line first, then the new one), reload and restart. A client
then sends `Authorization: Bearer <token>`. The server logs a warning when it serves plain HTTP beyond loopback.

## 7. Run an operator command with the environment of the service

`aximem-admin backup`, `export`, `import` and `re-embed` read the same settings as the server. Run them as the service account with
the environment of the unit and of the settings file (a shell reads the file here, so keep its values plain: no `$` or
backquote):

```bash
sudo -u aximem env $(systemctl show -p Environment --value aximem) \
  sh -c 'set -a; . /etc/aximem/aximem.env; exec /opt/aximem/bin/aximem-admin "$@"' aximem-admin qdrant-check
```

Replace `qdrant-check` and what follows with the command. The same line serves every command below.

## Upgrade

Install again with the same variables and `--force`, then restart:

```bash
sudo env UV_TOOL_DIR=/opt/aximem/tool UV_TOOL_BIN_DIR=/opt/aximem/bin UV_PYTHON_INSTALL_DIR=/opt/aximem/python \
  "$(command -v uv)" tool install --managed-python --python 3.14 --extra-index-url https://pypi.nvidia.com --force aximem
sudo systemctl restart aximem
```

Read the [changelog](../CHANGELOG.md) first: a release can change a setting or the layout of the data.

## Change the embedding model

A server refuses to start on collections whose vectors another embedder made. To change the provider, the model or the
dimensions, edit `/etc/aximem/aximem.env`, stop the service, and re-embed with the line of [step 7](#7-run-an-operator-command-with-the-environment-of-the-service)
(`re-embed --dry-run` first, then `re-embed`, which starts at once and needs every server stopped), then start the service:

```bash
sudo systemctl stop aximem
# the line of step 7 with: re-embed --dry-run, then re-embed
sudo systemctl start aximem
```

Read [Embedding Migration](embedding_migration.md) before you do. Take an `aximem-admin backup` first if you want to be able to
go back.

## Back up

Two lines of defence ([Backups](../README.md#qdrant)): Qdrant snapshots (`aximem-admin backup`, written to `BACKUP_DIR`, which the unit
sets to `/var/lib/aximem/backups`) and the JSON lines export, which holds the memories and links without vectors. The example
timer writes the export every day, to one file per weekday, so seven files at most:

```bash
sudo install -d -o aximem -g aximem -m 0700 /var/backups/aximem
sudo install -m 0644 contrib/systemd/aximem-export.service contrib/systemd/aximem-export.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now aximem-export.timer
sudo systemctl start aximem-export.service      # a first run now
systemctl list-timers aximem-export.timer
```

The export reads from Qdrant only, so it runs beside the server and needs no GPU. With writers running it is a moving picture
(it prints a warning when the data changed during the run). Copy `/var/backups/aximem` off the host: a backup on the disk it
protects is not one.

## Prometheus

Metrics are off by default. In `/etc/aximem/aximem.env` set `METRICS_ENABLED=true` (and `METRICS_LISTEN` if the default
`127.0.0.1:9464` is not what you want), restart, and look at `curl http://127.0.0.1:9464/metrics`. The endpoint is a server of its
own, has no credential, and its series carry no tenant, project, key or text ([Metrics](configuration.md#metrics)), but it names
the version and shows how busy the server is. Keep it on loopback, with Prometheus on the same host:

```yaml
scrape_configs:
  - job_name: aximem
    static_configs:
      - targets: ["127.0.0.1:9464"]
```

For a Prometheus on another host, bind `METRICS_LISTEN` to a LAN address of this host (for example `192.0.2.10:9464`) and admit
only the Prometheus host in the firewall, for example with nftables (adapt the table and chain to your rule set):

```bash
sudo nft add rule inet filter input ip saddr 192.0.2.20 tcp dport 9464 accept
sudo nft add rule inet filter input tcp dport 9464 drop
```

and scrape `192.0.2.10:9464`.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Error: the embedder cannot start: no NVIDIA GPU is visible to CUDA` | The service account cannot open the GPU. Try `sudo -u aximem nvidia-smi` and `ls -l /dev/nvidia*`. If the devices belong to a group, add `SupplementaryGroups=` with it to the unit. If `/dev/nvidia-uvm` does not exist, create it at boot with `nvidia-modprobe -u -c=0` (or run `nvidia-persistenced`): a service cannot load kernel modules. Do not add `PrivateDevices=yes`. Other causes: [Startup refusal causes](gpu-models.md#startup-refusal-causes) |
| `status=203/EXEC` or `Permission denied` on `/opt/aximem/bin/aximem-admin` | The program is missing or not readable by the account. Install it again with a `umask` of `022`, or `sudo chmod -R go+rX /opt/aximem` |
| `status=226/NAMESPACE` | A path the unit needs does not exist, usually `/var/backups/aximem` for the export; create it (step "Back up") |
| `Permission denied` on a file of `/var/lib/aximem` | The directory was made by hand as another owner. Stop the service and `sudo chown -R aximem:aximem /var/lib/aximem` |
| `address already in use` | Another process holds port 8020 (`ss -ltnp 'sport = :8020'`), or `METRICS_LISTEN` is taken: `Error: METRICS_LISTEN cannot be served on ...`. Stop it or change the port |
| `Qdrant collection <name> does not match the settings: ...` | `QDRANT_COLLECTION_PREFIX`, `QDRANT_SHARD_NUMBER`, `QDRANT_REPLICATION_FACTOR` or `QDRANT_WRITE_CONSISTENCY_FACTOR` in `aximem.env` differs from the collection that exists. The server never changes a collection silently: set the file back, or run `re-embed` with the service stopped ([Qdrant](configuration.md#qdrant-configuration)) |
| `Qdrant collection <name> holds vectors made with ...` | The embedder settings differ from the ones that made the vectors. Set them back, or [change the embedding model](#change-the-embedding-model) |
| `Error: Qdrant refused the request (HTTP 401)` | `QDRANT_API_KEY` is missing or wrong. A change of the file needs `sudo systemctl restart aximem` |
| `No authentication mode is configured` or `AUTH_MODE=none is accepted only when the HTTP server is bound to a loopback address` | `AUTH_MODE` is missing, or `none` is set with a `--host` that is not loopback. See [step 6](#6-reach-it-from-a-client) |
| The service restarts every ten seconds | That is `Restart=on-failure` with `StartLimitIntervalSec=0`: read the cause with `journalctl -u aximem -n 50`. It stops being noise once the GPU, the driver and Qdrant are up |

To see what the hardening leaves open, run `systemd-analyze security aximem.service`.
