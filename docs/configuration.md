# Configuration Guide

This guide explains all available environment variables for configuring Aximem.

## Quick Start

All configuration is optional except authentication: Aximem uses sensible defaults from `app/config/settings.py` when no `.env` file exists, but the server refuses to start until `AUTH_MODE` is set (see [Authentication Configuration](#authentication-configuration)). For a local server, `AUTH_MODE=none` is enough on stdio or with `SERVER_HOST=127.0.0.1`.

To customize configuration, copy the reference file from the repository root and edit it. Aximem reads
`.env` from the directory it is started in and `~/.config/aximem/.env` (the user config file, which
outranks the local one). The one exception is `AXIMEM_SERVER`, the server the `aximem` client talks to: the client
does not take it from the `.env` of the directory it is started in (see [`AXIMEM_SERVER`](#aximem_server)):

```bash
cp .env.example .env
# Edit .env with your values (set AUTH_MODE; the example file uses AUTH_MODE=none and SERVER_HOST=127.0.0.1)
uv run main.py --transport http
```

[`.env.example`](../.env.example) lists every setting with its default (most of them commented out) and the provider blocks. It leaves `SERVICE_VERSION` unset on purpose: a copied value would be reported for every release.

To run the HTTP server as a service, with the settings and secrets in a file that only root and the service account can read, see [Run Aximem as a systemd service](systemd.md) and its example files in [`contrib/systemd/`](../contrib/systemd/).

---

## Application Info

### `SERVICE_NAME`
- **Default**: `Aximem`
- **Description**: Display name for the service in logs and metrics
- **Example**: `SERVICE_NAME=MyMemoryService`

### `SERVICE_VERSION`
- **Default**: The installed package version
- **Description**: Version identifier for the service
- **Example**: `SERVICE_VERSION=v1.2.3`

### `SERVICE_DESCRIPTION`
- **Default**: `Aximem Memory Service`
- **Description**: Human-readable description of the service
- **Example**: `SERVICE_DESCRIPTION="My custom memory MCP server"`

---

## Server Configuration

### `SERVER_HOST`
- **Default**: `0.0.0.0`
- **Description**: Network interface the server binds to
- **Values**:
  - `0.0.0.0` - Listen on all interfaces (default). Needs `AUTH_MODE=jwt`, `introspection` or `static`. Without `SERVER_SSL_CERTFILE` it serves plain HTTP, and the start logs a warning that says so (see [TLS](#serve-tls))
  - A loopback address: any address of `127.0.0.0/8` (`127.0.0.1` and the like) or `::1` - Listen only on this machine. The only HTTP binds that accept `AUTH_MODE=none`; a host name such as `localhost` is not accepted for it
- **Example**: `SERVER_HOST=127.0.0.1`

### `SERVER_PORT`
- **Default**: `8020`
- **Description**: Port number the MCP server listens on
- **Note**: If changed, update your MCP client configuration
- **Example**: `SERVER_PORT=8020`

### `SERVER_SSL_CERTFILE`, `SERVER_SSL_KEYFILE`, `SERVER_SSL_KEYFILE_PASSWORD`
- **Default**: empty, empty, empty: the HTTP server speaks plain HTTP, as it always did. These settings change no default: the bind is still `0.0.0.0` and a server is still allowed to speak plain HTTP
- **Description**: The path of a PEM file with the certificate of the server (and its chain) and the path of a PEM file with its private key. With both set, this process serves HTTPS on `SERVER_PORT` (the HTTP transport: `aximem-admin serve`, `--transport http`). `SERVER_SSL_KEYFILE_PASSWORD` is the password of a private key that is encrypted; it is a secret like `QDRANT_API_KEY` (held as a secret, never logged, never repeated in an error) and is needed only for such a key
- **Fails closed**: both files or neither. The start ends with `Error: <cause>` and exit code 1, and never falls back to plain HTTP, when only one of the two files is set, when `SERVER_SSL_KEYFILE_PASSWORD` is set without them, when a file does not exist or cannot be read, and when the two cannot be loaded as a certificate and a private key that belong together (not PEM, a key of another certificate, an encrypted key with a missing or wrong password). This is checked before anything is bound. Stdio serves no HTTP and ignores the three settings
- **What a client can negotiate**: TLS 1.2 or later (SSLv3, TLS 1.0 and TLS 1.1 are not offered: that is the minimum of the server context of Python 3.10 and later), and for TLS 1.2 only ECDHE key exchange with AES-GCM or ChaCha20-Poly1305 (forward secrecy and authenticated encryption); the TLS 1.3 suites are not restricted. uvicorn's own default cipher string would drop every AES-GCM suite and keep CBC and SHA-1 suites, so Aximem replaces it. No client certificate is asked for; the bearer token of `AUTH_MODE` is the credential. The files are read at start: restart the server after renewing a certificate
- **Note**: Aximem builds no URL from its settings (it has no OAuth metadata, redirect or discovery route), so there is no scheme to follow; the only effect of TLS on the answers is the `Strict-Transport-Security` header, see [Security headers](#security-headers-of-the-http-server). The how-to, with the reverse-proxy alternative, is below: [Serve TLS](#serve-tls)
- **Example**: `SERVER_SSL_CERTFILE=/etc/aximem/aximem.pem`, `SERVER_SSL_KEYFILE=/etc/aximem/aximem-key.pem`

### `REQUEST_BODY_MAX_BYTES`
- **Default**: `4194304` (4 MiB), at least `1024`
- **Description**: The largest request body the HTTP server accepts, for the REST routes and for `/mcp`. A request that declares a larger `Content-Length` is answered `413` without being read; a body that declares none (chunked) is counted as it arrives and answered `413` when it passes the limit. The server used to read any body whole into memory before looking at it
- **Note**: The default is far above what the limits of a memory allow (a memory with every field at its maximum is well under 1 MiB). Raise it only together with `MEMORY_CONTENT_MAX_LENGTH` or the other limits below if you raise those by a large factor
- **Example**: `REQUEST_BODY_MAX_BYTES=4194304`

### `CORS_ENABLED`, `CORS_ORIGINS`, `CORS_ALLOW_CREDENTIALS`
- **Default**: `false`, `["*"]`, `false`
- **Description**: Adds CORS headers to the HTTP server for browser clients. `CORS_ORIGINS` is a JSON list of the origins that may call it. With `AUTH_MODE=none` and `CORS_ENABLED=true` the origins you name here (a `*` does not count) also pass the `Host`/`Origin` check of a credential-free server, see [Authentication Configuration](#authentication-configuration); any other cross-origin request is refused with `403`. `CORS_ALLOW_CREDENTIALS=true` adds `Access-Control-Allow-Credentials: true` for the origins you name, so that a page of one of them may send cookies and read the answers; it is off by default, and the settings refuse it together with a `*` in `CORS_ORIGINS` (the start ends with `Error: CORS_ALLOW_CREDENTIALS=true needs CORS_ORIGINS to name the origins it trusts`)
- **Note**: The default `["*"]` allows every origin, and the server answers with `Access-Control-Allow-Origin: *` and no `Access-Control-Allow-Credentials`, so once CORS is enabled any web page may call the server and read the answers of a request that carries the token itself, while the browser sends no cookie along. An earlier build sent `Access-Control-Allow-Credentials: true` whatever `CORS_ORIGINS` said, which let any page make credentialed calls. The bearer token is still required in a credential mode, and with `AUTH_MODE=none` the loopback guard ignores a `*`; name the origins you trust all the same
- **Example**: `CORS_ENABLED=true`, `CORS_ORIGINS=["http://localhost:3001"]`, and with cookies `CORS_ALLOW_CREDENTIALS=true`

### `AXIMEM_ALLOWED_HOSTS`
- **Default**: `[]`
- **Description**: A JSON list of host names, besides `localhost` and the loopback addresses, that a server running `AUTH_MODE=none` answers to (compared without regard to case and port; a blank entry or `*` names nothing). Needed when a client reaches the server under another name, such as `host.docker.internal` from a container on the same machine; without it that request is refused with `421`. Never list a name that a page you do not control can point at your machine
- **Example**: `AXIMEM_ALLOWED_HOSTS=["host.docker.internal"]`

### Security headers of the HTTP server
Every answer of the HTTP server carries the headers below. They have no setting: they are always on, and they are on the answers that refuse a request too (the `421` and `403` of the loopback guard, the `413` of the body limit, the `401` and `403` of the credential and scope checks, a `404` or `405`), since the middleware that adds them is the outermost one of the stack.

| Header | Value | What it does |
|---|---|---|
| `X-Content-Type-Options` | `nosniff` | A browser never takes a body for another media type than the one declared |
| `X-Frame-Options` | `DENY` | The answer is never framed |
| `Content-Security-Policy` | `default-src 'none'; frame-ancestors 'none'` | A body that a browser did render could load and run nothing, and nothing frames it. The server has no HTML page, no documentation UI and no OAuth discovery route, so the policy breaks nothing |
| `Referrer-Policy` | `no-referrer` | A link followed from an answer reveals no address |
| `Cache-Control` | `no-store` | Memories are kept by no cache |
| `Cross-Origin-Resource-Policy` | `same-origin` | A page of another origin cannot embed an answer with a `no-cors` request. A browser applies it to `no-cors` requests only, so CORS clients and every program that is not a browser are unaffected. It is left out with `CORS_ENABLED=true`, where the operator has invited other origins in |
| `Strict-Transport-Security` | `max-age=31536000` | Only when this process serves TLS (`SERVER_SSL_CERTFILE` is set), and not on an answer to a loopback `Host` (`localhost`, `127.0.0.1`, `::1`): a browser pins a host name whatever the port, so it would force `https` onto every other server on `localhost`. No `includeSubDomains` and no `preload`: they commit a whole domain, which is your decision. Behind a TLS-terminating proxy the proxy knows whether the client came in over TLS, and sends it |

A header that a route sets itself is kept as it is: the MCP event stream keeps its own `Cache-Control: no-cache, no-transform`, and a streamed body is passed on as it is produced. The headers are added by `SecurityHeadersMiddleware` ([security_headers.py](../app/middleware/security_headers.py)), installed first by `_http_middleware` in `main.py`. An unhandled exception is answered by Starlette outside every middleware, and that `500` has none of them.

### Serve TLS
Aximem can serve HTTPS itself, or sit behind a reverse proxy that does. Plain HTTP stays the default, so the choice is yours: a server that is reachable beyond one machine without either sends its bearer tokens and its memories in clear text. When the server speaks plain HTTP on an address that is not loopback (`localhost` counts as loopback here), it logs one `WARNING` at start that says so and names both ways out.

**In this process.** Get a certificate for the name your clients use from your certificate authority (a certificate that browsers and operating systems trust, for example from Let's Encrypt), or make a self-signed one for a test:

```bash
openssl req -x509 -newkey rsa:3072 -nodes -days 90 -keyout aximem-key.pem -out aximem.pem \
  -subj "/CN=aximem.example" -addext "subjectAltName=DNS:aximem.example,IP:127.0.0.1"
chmod 600 aximem-key.pem
```

Then point the server at the two files (the key readable by the account that runs the server only), with a credential mode:

```bash
AUTH_MODE=static AUTH_STATIC_TOKEN_HASHES='{"alice":"<sha256 of the token>"}' \
SERVER_SSL_CERTFILE=/etc/aximem/aximem.pem SERVER_SSL_KEYFILE=/etc/aximem/aximem-key.pem \
uv run main.py serve --transport http --host 0.0.0.0 --port 8020
```

A client must verify the certificate. The `aximem` client does (`--server https://aximem.example:8020`, or `AXIMEM_SERVER`); for a certificate that a private authority or yourself signed, tell it which authority to trust with `SSL_CERT_FILE=/etc/aximem/aximem.pem aximem tools list --server https://aximem.example:8020`. Without it the command ends with `Error: Client failed to connect: [SSL: CERTIFICATE_VERIFY_FAILED] ...`. An MCP client has a trust setting of its own; Aximem never asks a client to skip the check.

**Behind a reverse proxy.** Bind the server to a loopback address (`SERVER_HOST=127.0.0.1`), let the proxy terminate TLS and forward to `http://127.0.0.1:8020`, and use a credential mode: with `AUTH_MODE=none` the proxy would make every caller the default tenant (see [Authentication Configuration](#authentication-configuration)). Let the proxy send `Strict-Transport-Security`, do not let it buffer the responses of `/mcp` (they are an event stream), and set its own request-size and rate limits.

### `LOG_LEVEL`
- **Default**: `INFO`
- **Description**: Logging verbosity level
- **Values**: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`
- **Note**: Matched case-insensitively, like `LOG_FORMAT`. Any other value stops every command with `Error: ...` naming `LOG_LEVEL` and exit code 1; an empty value keeps the default. Log messages and the values of `extra` fields are scanned for secrets (tokens, passwords, API keys, credentials in URLs) before they are written, and a text longer than 32768 characters is shortened to its head and tail first
- **Example**: `LOG_LEVEL=DEBUG` (for troubleshooting)

### `LOG_FORMAT`
- **Default**: `console`
- **Description**: Log output format
- **Values**:
  - `console` - Human-readable format (recommended for development)
  - `json` - Structured JSON format (recommended for production)
- **Colour**: `console` colours the level name only when stderr is a terminal and `NO_COLOR` is unset or empty (any other value turns colour off, see https://no-color.org); a pipe, a file or a log collector gets plain text
- **Note**: Matched case-insensitively. Any other value stops startup with an error naming the setting; an empty value keeps the default
- **Example**: `LOG_FORMAT=json`

### Metrics
#### `METRICS_ENABLED`, `METRICS_LISTEN`
- **Default**: `false`, `127.0.0.1:9464`
- **Description**: With `METRICS_ENABLED=true` the server also serves its own numbers in the Prometheus text format, on a small HTTP server of its own (`prometheus_client`, GET `/metrics`), apart from the MCP and REST server on `SERVER_PORT`. `METRICS_LISTEN` is `host:port` (`[::1]:9464` for an IPv6 address), the port from 1 to 65535. Off, nothing listens and every report of the server is a call that does nothing.
- **Fails closed**: a value that is not `host:port` stops every command with `Error: METRICS_LISTEN must be host:port ...`; an address that is already taken stops `aximem-admin serve` with `Error: METRICS_LISTEN cannot be served on <host>:<port>: <cause>` and exit code 1. Only a server starts the endpoint: a command that builds a runtime of its own (the in-process tool commands of `aximem-admin`) never takes the port of the server beside it.
- **No credential, no data**: the endpoint has no authentication, and needs none, because no series carries a tenant, a project, a key, a memory or query text, or a tool name that a client made up. Every label value is of a fixed set: the name of a registered tool, an outcome, a search step or a kind of GPU memory. It still names the version and shows how busy the server is, so keep it on loopback or let a firewall rule admit the scraper only (for example `METRICS_LISTEN=192.168.100.10:9464` and a rule for the host of Prometheus).
- **Dashboard**: [contrib/grafana/](../contrib/grafana/README.md) holds a Grafana dashboard for these series, with the Prometheus jobs it reads.
- **Example**: `METRICS_ENABLED=true`, `METRICS_LISTEN=127.0.0.1:9464`

| Series | Type and labels | What it counts |
|---|---|---|
| `aximem_tool_calls_total` | counter: `tool`, `outcome` | Calls of a registered tool, over MCP and over REST (a REST route counts as the tool it stands for, once its credential and scope are accepted). `outcome` is `ok`, `rejected` (the request was refused for what it said: an argument, a missing memory, a memory over the token limit, an HTTP 4xx), `conflict` (HTTP 409 on REST) or `error` (anything else) |
| `aximem_tool_call_duration_seconds` | histogram: `tool` | Time of those calls, every outcome together |
| `aximem_conflicts_total` | counter | The calls that ended in `conflict`, as one series for an alert |
| `aximem_search_step_duration_seconds` | histogram: `step` | Time of a step of a memory query: `dense` (the vector request, when `LEXICAL_SEARCH_ENABLED=false`), `hybrid` (the one Qdrant request that runs the dense leg, the keyword legs and their fusion, so these three cannot be told apart) and `rerank` (the reranker, when it ran) |
| `aximem_embed_batch_duration_seconds`, `aximem_rerank_batch_duration_seconds` | histogram | One batch on the local TensorRT engine, tokenizing included (a text or a query is a batch of one; the start-up warm-up is not counted). A remote embeddings provider or rerank service is not timed here |
| `aximem_memories_refused_token_limit_total` | counter | Memories refused for having more tokens than the models read (create and update) |
| `aximem_queries_cut_total` | counter | Queries answered with `query_cut` |
| `aximem_keyed_saves_total`, `aximem_superseded_versions_total` | counter | Memories saved under a `key`, and the older live versions that such saves retired |
| `aximem_gpu_memory_bytes` | gauge: `kind` | GPU memory measured once, when the engines had loaded: `process` (held by this process: the engines and their one CUDA context; absent when NVML cannot say), `device_used` and `device_total` |
| `aximem_build_info` | gauge: `version` | The version of the running server, always 1 |

The library's own `process_*`, `python_gc_*` and `python_info` series are served too, and every counter and histogram has its `_created` series. Histogram buckets are in seconds.

### `MCP_DESCRIPTOR_MODE`

- **Default**: `verbose`
- **Description**: Controls how much guidance is embedded in the MCP meta-tool descriptions exposed to clients
- **Values**:
  - `verbose` - Include detailed inline guidance in `discover_aximem_tools` and `execute_aximem_tool`
  - `compact` - Keep meta-tool descriptions short and use `how_to_use_aximem_tool` for detailed schemas and examples
- **Example**: `MCP_DESCRIPTOR_MODE=compact`

---

## Secrets from Infisical

Optional. Aximem can read its credentials from an [Infisical](https://infisical.com) instance (Cloud or self-hosted)
with its Python SDK, as a machine identity with Universal Auth. Without the settings below it is never contacted.

| Setting | Meaning |
|---|---|
| `INFISICAL_URL` | URL of the instance. `https://`, or `http://` on a loopback address only: the client secret travels to it |
| `INFISICAL_CLIENT_ID`, `INFISICAL_CLIENT_SECRET` | Universal Auth credentials of the machine identity |
| `INFISICAL_PROJECT_ID` | ID of the project; the identity has to be added to the project |
| `INFISICAL_ENVIRONMENT` | Slug of the environment (`dev`), not its display name |
| `INFISICAL_SECRET_PATH` | Folder that holds the secrets (default `/`; subfolders are not read) |
| `INFISICAL_TIMEOUT_SECONDS` | How long to wait for the instance (default 30) |

Setting any of the URL, client ID, client secret or project ID switches it on; the environment is then required too.

**What is taken.** Only these names, written in Infisical as here: `QDRANT_API_KEY`, `AUTH_STATIC_TOKEN_HASHES` (the same
JSON text as in a settings file), `FASTMCP_SERVER_AUTH_INTROSPECTION_CLIENT_SECRET`, `SERVER_SSL_KEYFILE_PASSWORD`,
`AZURE_API_KEY`, `GOOGLE_AI_API_KEY`, `OPENAI_API_KEY`, `GATEWAY_TOKEN` and `RERANKING_API_KEY`. Anything else the folder
holds is ignored, so Infisical cannot change an address, a mode or a limit.

**Precedence.** A value in Infisical wins over the process environment and the settings files. It replaces the whole
setting (token hashes are not merged). A name that Infisical does not hold, or holds blank, keeps its local value. A
secret of the folder wins over one it imports.

**Failure.** Configured and unusable ends the start with `Error: <cause>` and exit code 1: a missing setting, an instance
that does not answer, refused credentials, a value the identity may not read or one that does not validate. Nothing falls
back to the local values. No message repeats the URL, a credential or a secret.

**Who reads it.** `serve`, `re-embed`, `backup`, `restore`, `export`, `import`, `qdrant-check` and the tool commands that
run locally, once per process: a changed secret takes effect at the next start. `--help`, `auth` and the commands sent to
a remote server do not contact it.

**Private certificate authority.** The SDK trusts the bundle of `certifi`, not the system store. Set
`REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt` (or your CA file) in the process environment; a line in a
settings file does not reach it.

A `.env` in the working directory can set `INFISICAL_URL`, as it can `QDRANT_URL`: run local commands only in
directories whose settings file you trust.

---

## Qdrant Configuration

Qdrant is the only datastore. It holds the memories, their links and their vectors. Aximem needs Qdrant 1.20.0 or
newer (the tests pin `qdrant/qdrant:v1.20.3`) and checks the version of every node that answers at start. There is no SQL database
and no migration: the collections are created at start, and a change of the stored layout is a re-embed or an
export and import.

### `QDRANT_URL`
- **Default**: `http://127.0.0.1:6333`
- **Description**: The REST address of the Qdrant node, or of every node of a cluster separated by commas
- **Notes**:
  - Each entry starts with `http://` or `https://`. Requests are spread over the nodes and move on to the next one when a node cannot be reached
  - Several URLs must be the nodes of one cluster; listing separate Qdrant instances would split the data
- **Example**: `QDRANT_URL=http://q1.internal:6333,http://q2.internal:6333,http://q3.internal:6333`

### `QDRANT_API_KEY`
- **Default**: empty (no key)
- **Description**: The API key every node requires (`QDRANT__SERVICE__API_KEY` on the node)
- **Notes**:
  - A secret: it is held as a secret value and never logged, printed or returned
  - The key is instance wide. It admits every tenant, so tenant isolation is enforced by Aximem and by nothing in Qdrant: run one Qdrant per trust domain
  - On a cluster also set `QDRANT__SERVICE__ENFORCE_INTERNAL_AUTH=true` on the nodes so they authenticate to each other
- **Example**: `QDRANT_API_KEY=<long random value>`

### `QDRANT_COLLECTION_PREFIX`
- **Default**: `aximem`
- **Description**: Prefix of the collection names. `<prefix>_memories` is an alias onto the live generation of the memories (`<prefix>_memories_<generation>`), `<prefix>_links` holds the links
- **Values**: 1 to 64 letters, digits, underscores or hyphens
- **Note**: Two deployments that share a Qdrant need different prefixes

### `QDRANT_SHARD_NUMBER`, `QDRANT_REPLICATION_FACTOR`, `QDRANT_WRITE_CONSISTENCY_FACTOR`
- **Default**: `1`, `1`, `1` (one node)
- **Description**: The layout of a collection, fixed when the collection is created
- **Cluster profile** (verified by the cluster tests on three nodes): `3`, `3`, `2`. Writes are acknowledged by two of the three replicas, with strong write ordering, and a read-back uses quorum consistency
- **Notes**:
  - The write consistency factor cannot exceed the replication factor
  - An existing collection whose layout differs from these settings stops the server with `Qdrant collection <name> does not match the settings: ...`. The server never changes a collection silently: change the settings back, or run `aximem-admin re-embed` (server stopped). A re-embed prints the layout the new collection gets, fills a new generation in it, and rebuilds the links collection in the same layout through a staging copy (`<prefix>_links_relayout`) that is removed when it is done; a run that stopped half way is finished by running it again, which copies the staged links back before it embeds anything (until then `aximem-admin serve`, `aximem-admin import`, `aximem-admin backup` and `aximem-admin export` refuse to run: the links are in the staging copy, and a new empty links collection is never taken for them)

### `QDRANT_TIMEOUT_SECONDS`
- **Default**: `30`
- **Description**: Timeout of one request to Qdrant. Keep it above the 7 to 8 seconds a cluster can need to forward a write to the leader of a shard

### `QDRANT_WRITE_ATTEMPTS`
- **Default**: `3` (1 to 10)
- **Description**: How many times one write is tried after an ambiguous failure (timeout, connection reset, 5xx). Every retry reuses the same claim token, so a write that did land is recognised and not applied twice

### `BACKUP_DIR`
- **Default**: empty (the `backups` directory in the platform data directory)
- **Description**: Where `aximem-admin backup` writes its snapshot sets. `aximem-admin export <file>` does not use it: it writes exactly the file you name (the parent directory must exist; **a file that already has that name is replaced without asking**), owner-only like a backup, so keep exports in a directory that is as safe as this one
- **Notes**:
  - Created as `0700` if missing; the files themselves are `0600`
  - Must be persistent storage
- **Example**: `BACKUP_DIR=/var/backups/aximem`

### Operating a cluster

> **Warning: four commands described below replace data or can leave you with a backup you cannot rely on. Read this before you run them.**
>
> - **`aximem-admin restore <dir> --yes` replaces the memories and links of every tenant in Qdrant with the snapshot's.** What was
>   written after the snapshot was taken is no longer in the live data, and the command keeps no copy of it. Stop every server
>   and take a fresh `aximem-admin backup` (and `aximem-admin export`) first. Without `--yes` it prints an error, exits with code 2 and
>   changes nothing.
> - **`aximem-admin export <file>` replaces a file that already has that name, and `<file>.partial`, without asking.** Give it a
>   new name.
> - **`aximem-admin re-embed` starts at once, with no confirmation, and needs every server stopped.** It keeps the previous memory
>   generation, but when the `QDRANT_SHARD_NUMBER`, `QDRANT_REPLICATION_FACTOR` or `QDRANT_WRITE_CONSISTENCY_FACTOR` settings
>   changed it moves the links into a new collection and removes the old links collection. Run `--dry-run` first, and take
>   an `aximem-admin backup` if you want to be able to go back ([Embedding Migration](embedding_migration.md)).
> - **`aximem-admin backup --force` skips the check that the nodes agree** (a check made only with a replication factor above 1).
>   A set taken from nodes that disagree mixes states of different instants, and nothing ties the snapshot of one node to
>   another's: do not trust such a set for a restore. The command does not change the data in Qdrant.

- **Consistency**: every write waits for Qdrant (`wait=true`) and uses strong ordering. A write that must not overwrite another writer (an update, an obsolete mark, a restore) is conditional on the version it read, and a lost race is retried a bounded number of times and then answered with 409 (`ConflictError`). Reads that decide a write or copy data away use quorum consistency (a majority of the replicas), so they still answer while one node is down: the memory an edit or an obsolete mark works on, the read-back of the outcome, the check that a superseding memory, a link or an imported memory exists, `get_memory_by_id`, `export`, `import` and the scans of a re-embed. Qdrant returns a point from a quorum read only while the replicas asked hold the same version of it, so a memory that is being rewritten at that moment can be missing from one answer: the reads that answer for one memory (an edit, an obsolete mark, a link, `get_memory_by_id`, and the read-back of the outcome of a write) repeat the read a few times and answer 409 (`ConflictError`, try again) when the replicas never agree, instead of reporting the memory missing or the write lost, on every REST route and as a tool error over MCP (for a read-back the answer says the outcome is unknown, the write may have been applied: read the memory and repeat the change if it is missing). The scans (`export`, `import` and the copy of a `re-embed`) are complete or fail: a page of a scan is listed by id with a plain read, which a point being rewritten never drops out of, and the content of the listed memories is then fetched with the repeating quorum read above, so a scan ends with 409 (`ConflictError`, a one-line `Error:` on the command line) when the replicas never agree about a memory, and never leaves one out silently (a quorum scan that asked for the content directly dropped about one memory in three rounds beside eight writers on three nodes in the cluster tests). With writers running a scan is still a moving picture: a memory created while it runs may or may not be in it, and one that is edited meanwhile is in it in a version it had during the scan. `export` therefore counts the memories before it starts and refuses (no file is written) when the file would hold fewer than the collection held then, since memories are never deleted; when the collections hold other numbers at the end than the file does it writes the file and prints `Warning: writers changed the data while the export ran. ...` on stderr. The closing counts are taken before the file is put in place, so a count that fails (Qdrant went away) ends the export with an error and no file. Stop the writers and every server for an exact copy. `aximem-admin qdrant-check` is not one of these scans: it reads each node on its own, never by quorum, so a point being rewritten does not drop out of its counts. Each point remembers the claim tokens of its 16 latest versions, so a write that landed and was then overtaken by other writers is still recognised as applied and is not replayed over their changes. If more than 16 writes landed before the writer could read its own back, the call fails with 409 and says the outcome is unknown: read the memory and repeat the change if it is missing.
- **`aximem-admin qdrant-check`** reads every node on its own (local reads) and lists the points on which the nodes differ. It only reports and exits with 1 when the nodes differ or a node cannot be read. A node that cannot be read is named (`<url>: unreadable (<error>)`) and the report says `N of M nodes could not be read, so the nodes were not compared in full: start them and run the check again.` The sentence `The nodes that answered do not agree on N points.` appears only when the nodes that answered differ. It never changes anything. Repair is the operator's decision.
- **Backups** are taken per node: a node's snapshot holds the shards that node stores, which with a replication factor below the number of nodes is only some of them. Quiesce the writers, run `aximem-admin qdrant-check` until the nodes agree (with a replication factor above 1 `aximem-admin backup` refuses to start while they do not), then `aximem-admin backup` snapshots every node into one set; the snapshot is deleted from the node as soon as it is downloaded (or when the download fails), and one that cannot be deleted is named in the log; a snapshot request that fails (an error answer, a timeout beyond the 3600 seconds the client waits, a connection that dropped) is followed by a look at the snapshots of that node and the collection: the ones that did not exist before the request are deleted, and after a timeout or a dropped connection, when none shows up yet, the command looks for up to 5 minutes more because the node goes on with a snapshot the client gave up on. The command ends with the original error. A snapshot that the node finishes after those 5 minutes stays on it: the log then lists the snapshots that existed before, so the new one is the one it does not name (delete it with the Qdrant API); a node that cannot list or delete is named in the log too. This assumes nobody else takes a snapshot of the same collection on the same node during a backup. `aximem-admin backup` and `aximem-admin export` refuse to run while the links of an unfinished `aximem-admin re-embed` wait in `<prefix>_links_relayout` (a set would leave them out), and `aximem-admin restore` removes that collection once the restored data is live. Restore (`aximem-admin restore <dir> --yes`, server stopped) uploads every node's files back to the node they came from, with the snapshot as the source of truth, and then points the live alias at the restored generation. `QDRANT_URL` must therefore list the nodes the backup was taken from, in the same order, and the manifest must hold exactly one memories and one links snapshot for each (a backup of other nodes, or of the same addresses in another order, is refused before anything is uploaded; the manifest records the address each file was taken from, and a node that has moved to a new address is restored by its number). Each upload makes Qdrant mark the other replicas of the shards it restored for recovery (`Dead`, `Recovery`, `Partial`), and they catch up by shard transfers; `aximem-admin restore` therefore waits after every file, up to 10 minutes, until all replicas of that collection are `Active`, and only then uploads the next one (files uploaded while another node is still recovering its replicas can leave every replica of a shard `Dead`, which nothing recovers by itself). A replica that is still not `Active` after 90 seconds (Qdrant can leave the replica of a shard it just restored in `ManualRecovery` for good when its own re-sync claims the shard at that moment, seen after a restore into an emptied Qdrant) makes `aximem-admin restore` upload that file once more, which activates it. If the replicas still do not settle it stops and says which states it saw: look at the cluster, then run the restore again (it is repeatable). Run `aximem-admin qdrant-check` before the writers start. This is covered by the cluster tests for replication factors 3, 2 and 1, over existing collections and over an emptied Qdrant, which also check that the embedder the memory generation records (`aximem_embedder` in the collection metadata) comes back with the snapshot; on four nodes (4 shards with replication factors 4, 2 and 1, and 2 shards with replication factor 3 over an emptied Qdrant); and into a second three-node cluster whose containers, ports and peer ids are other than those of the backup and whose addresses are listed in the reverse order of its start (replication factors 3, 2 and 1), where node N of the backup goes to the N-th address and the cluster places the replicas itself. A backup of four nodes is refused on a list of three addresses, and the reverse, before anything is uploaded. On a loaded host the replicas can take minutes to settle after each file (the wait above is the bound); a restore that ends with the replicas not `Active` can be run again. Aliases are not stored in snapshots; `aximem-admin restore` points the live alias at the restored generation.
- **Second line of defence**: `aximem-admin export <file>` writes every memory and link as JSON lines without vectors; `aximem-admin import <file>` embeds each memory again with the configured provider. Keep exports as well as snapshots.
- **Embedding changes**: `EMBEDDING_DIMENSIONS`, the model, the provider, the local engine's precision (`EMBEDDING_TF32`) or the gateway backend and model changed means `aximem-admin re-embed` builds a new generation next to the live one and switches the alias when it is complete. Each memory generation records the embedder that made its vectors, and the server refuses to start on one that another embedder made, even when the width is the same: `Qdrant collection <name> holds vectors made with <provider, model, ...>, but the settings describe <...>`. A collection made before this record existed is taken to be the configured embedder's and records it with a warning. Stop every server before `aximem-admin re-embed` and start them after it: a server that keeps running when the alias moves to a generation of another embedder refuses every write that carries a vector (create, edit, targeted rebuild, import) with a 409 that names both embedders and says to restart it, and writes nothing (reads keep working); the check is made once per generation a process sees. A create or an edit that was already being written when the alias moved did land, in the previous generation, and the catch-up copy of `aximem-admin re-embed` may carry it into the new one: its 409 says so instead of "Nothing was written", and the memory is to be looked for before the request is repeated. An `aximem-admin import` that the alias overtook stored what it had written the same way: it ends with `Error:` and a text that says that the import was written, wholly or in part, and the import is repeated after the restart, which leaves a memory that exists as it is. A failed run leaves the live generation untouched. The previous generation is kept after success; delete it by hand once you no longer need it (see [Embedding Migration](embedding_migration.md)).

---

## Authentication Configuration

Aximem fails closed. The server has no default authentication mode: with `AUTH_MODE` unset it
**refuses to start**, so a server can never come up open by accident. Choose one mode:

| `AUTH_MODE` | Credential | Tenant comes from |
|---|---|---|
| `jwt` | Signed JWT in `Authorization: Bearer` | Token claims (order below) |
| `introspection` | Opaque token checked at an RFC 7662 endpoint | Introspection claims (order below) |
| `static` | Fixed token per tenant, configured as a SHA-256 hash | The tenant the token is configured for |
| `none` | No credential | `DEFAULT_TENANT` (every request is that one tenant) |

`AUTH_MODE=none` is accepted **only** when the server binds a loopback address (any address of `127.0.0.0/8`, such as
`127.0.0.1`, or `::1`; hostnames such as `localhost` do not count) or runs on stdio. On any other bind (`0.0.0.0`, a LAN
address) the server exits with an error instead of serving anonymous requests. The credential modes
(`jwt`, `introspection`, `static`) need a bearer token, so they are refused on stdio, which carries none.

The loopback check looks at the bind address only. Anything that forwards traffic to that loopback port (a reverse
proxy on the same host, an SSH port forward, a container port mapping) makes every caller the `DEFAULT_TENANT`
with no credential, so `AUTH_MODE=none` is safe only while nothing forwards to the port. A proxied or otherwise
exposed deployment must use `jwt`, `introspection` or `static`.

A web page on the same machine can reach a loopback port too, so with `AUTH_MODE=none` the HTTP server (the REST
routes and `/mcp`) also looks at the request itself. A request whose `Host` is not `localhost` or a loopback address
(or that `AXIMEM_ALLOWED_HOSTS` does not name) is answered `421` (DNS rebinding makes a page's own host name resolve to `127.0.0.1`), and a request that carries an
`Origin` which is neither a loopback origin (`http://localhost:5173`, `http://127.0.0.1:3000`) nor one of the origins
named in `CORS_ORIGINS` (with `CORS_ENABLED=true`) is answered `403` (a cross-origin `no-cors` POST needs no preflight; `Origin: null` is
refused; a `*` in `CORS_ORIGINS` does not count). MCP clients, the `aximem` client, `curl` and other programs that are not
browsers send neither, so they are not affected. The credential modes do not use this check: a page cannot attach a
bearer token.

The GitHub and Google OAuth providers and the browser login of the `aximem` client are removed. Use a token issued
by your identity provider (`jwt`, `introspection`) or a static token.

---

### Tenants

Every user of the server is a **tenant**: the unit of ownership and isolation. A tenant can read and
change only its own memories, on every access path (MCP tools, REST routes, CLI). Another tenant's
memory id answers exactly like an id that does not exist.

The tenant of a request is read from the verified token claims in this order, first non-blank claim wins:

1. `tenant_id`
2. `tenant`
3. `sub`

A token with none of the three is refused. A claim that is not a string or integer, or is longer than
255 characters, is refused rather than skipped. A tenant needs no record: its identity is derived from its name,
so it exists from its first request.
Names are compared exactly, so `Acme` and `acme` are two tenants.

---

### Static tokens (`AUTH_MODE=static`)

One fixed bearer token per tenant, for deployments without an identity provider. The configuration holds
only the **SHA-256 hash** of each token, never the token.

```bash
# Generate a token and its hash; hand the token to the tenant, keep only the hash
TOKEN=$(openssl rand -hex 32)
printf '%s' "$TOKEN" | sha256sum | cut -d' ' -f1
```

```bash
# .env
AUTH_MODE=static
AUTH_STATIC_TOKEN_HASHES={"acme": "<64 hex characters>", "globex": "<64 hex characters>"}
```

The client sends `Authorization: Bearer <token>`. A presented token is hashed and compared with every
configured hash in constant time; the token never appears in logs or error messages. One token belongs
to one tenant: the server refuses to start if two tenants share a hash, if a value is not a 64-character
hexadecimal digest, or if no tenant is configured. A static token does not expire; to revoke it, remove
its hash and restart. To rotate, replace the hash.

---

### JWT verification (`AUTH_MODE=jwt`)

Validates JWTs with a JWKS endpoint or a public key.

```bash
# .env
AUTH_MODE=jwt
FASTMCP_SERVER_AUTH_JWT_JWKS_URI=https://auth.yourcompany.com/.well-known/jwks.json
FASTMCP_SERVER_AUTH_JWT_ISSUER=https://auth.yourcompany.com
FASTMCP_SERVER_AUTH_JWT_AUDIENCE=aximem-api
FASTMCP_SERVER_AUTH_JWT_REQUIRED_SCOPES=api:read,api:write
```

Either `FASTMCP_SERVER_AUTH_JWT_JWKS_URI` or `FASTMCP_SERVER_AUTH_JWT_PUBLIC_KEY` is required, and so are
`FASTMCP_SERVER_AUTH_JWT_ISSUER` and `FASTMCP_SERVER_AUTH_JWT_AUDIENCE`: the server refuses to start without them,
because a token that the same identity provider issued for another application would otherwise be accepted. A token
is accepted when its signature, `iss`, `aud` and `exp` check out (and it carries the required scopes); an expired
token, a token without an `exp` claim (it would never expire), a token of another issuer or audience and an invalid
one get `401`. `nbf` (not before) is not checked.

### Token introspection (`AUTH_MODE=introspection`)

Validates opaque bearer tokens at an introspection endpoint (OAuth 2.0 RFC 7662).

```bash
# .env
AUTH_MODE=introspection
FASTMCP_SERVER_AUTH_INTROSPECTION_URL=https://auth.yourcompany.com/oauth/introspect
FASTMCP_SERVER_AUTH_INTROSPECTION_CLIENT_ID=aximem-resource-server
FASTMCP_SERVER_AUTH_INTROSPECTION_CLIENT_SECRET=your-client-secret
FASTMCP_SERVER_AUTH_INTROSPECTION_REQUIRED_SCOPES=api:read,api:write
FASTMCP_SERVER_AUTH_INTROSPECTION_AUDIENCE=aximem-api
```

A token the endpoint reports as inactive, or whose `exp` has passed, gets `401`, and so does one that lacks a
required scope. With `FASTMCP_SERVER_AUTH_INTROSPECTION_AUDIENCE` set, the `aud` of the endpoint's answer (a string or
a list) must name that audience, so an active token that the authorization server issued for another resource
server is refused; leave it unset only when the authorization server issues tokens for this server alone, because
nothing else tells the two apart. The issuer is not checked: the endpoint is the authority that says whether the
token is valid. Answers are cached for `TOKEN_CACHE_TTL_SECONDS` (see below), and that is the only cache in this mode,
so a revoked token is accepted for at most that long.

---

### Configuration Reference

#### `AUTH_MODE`
- **Default**: unset (the server refuses to start)
- **Values**: `none`, `jwt`, `introspection`, `static` (case-insensitive)
- **Example**: `AUTH_MODE=static`

#### `DEFAULT_TENANT`
- **Default**: `default`
- **Description**: The tenant of every request when `AUTH_MODE=none`. 1 to 255 characters; surrounding whitespace is trimmed.
- **Example**: `DEFAULT_TENANT=workstation`

#### `AUTH_STATIC_TOKEN_HASHES`
- **Default**: `{}`
- **Description**: JSON object of tenant name to the SHA-256 hex digest of that tenant's token. Required when `AUTH_MODE=static`.
- **Example**: `AUTH_STATIC_TOKEN_HASHES={"acme": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"}`

#### `FASTMCP_SERVER_AUTH_JWT_ISSUER`, `FASTMCP_SERVER_AUTH_JWT_AUDIENCE`
- **Default**: unset
- **Description**: Required when `AUTH_MODE=jwt` (the server refuses to start without both): the `iss` and the `aud` that a token must carry.
- **Example**: `FASTMCP_SERVER_AUTH_JWT_ISSUER=https://auth.yourcompany.com`, `FASTMCP_SERVER_AUTH_JWT_AUDIENCE=aximem-api`

#### `FASTMCP_SERVER_AUTH_INTROSPECTION_AUDIENCE`
- **Default**: empty (the audience of the introspection answer is not checked)
- **Description**: With `AUTH_MODE=introspection`, the audience that the `aud` of the introspection answer (a string or a list) must name. A token for another audience gets `401`.
- **Example**: `FASTMCP_SERVER_AUTH_INTROSPECTION_AUDIENCE=aximem-api`

#### `TOKEN_CACHE_ENABLED`, `TOKEN_CACHE_TTL_SECONDS`, `TOKEN_CACHE_MAX_SIZE`
- **Default**: `true`, `300`, `1000`
- **Description**: Cache of verified tokens. With `jwt` it spares the REST routes the signature check and keeps the tenant and the token's scopes; with `introspection` it is the verifier's own cache of the endpoint's answers, shared by MCP and REST (there is no second cache on top, so revocation takes at most one TTL); a static token is a hash lookup and needs no cache. Set `TOKEN_CACHE_ENABLED=false` for revocation to take effect on the next request.

#### Removed settings
`FASTMCP_SERVER_AUTH`, `FASTMCP_SERVER_AUTH_GITHUB_*`, `FASTMCP_SERVER_AUTH_GOOGLE_*`, `OAUTH_STORAGE_PATH`
and `DEFAULT_USER_ID`, `DEFAULT_USER_NAME`, `DEFAULT_USER_EMAIL` no longer exist. Replace
`FASTMCP_SERVER_AUTH=...JWTVerifier` with `AUTH_MODE=jwt` (and `...IntrospectionTokenVerifier` with
`AUTH_MODE=introspection`), and `DEFAULT_USER_ID` with `DEFAULT_TENANT`. The FastEmbed and ONNX Runtime settings
(`FASTEMBED_*`, `EMBEDDING_ONNX_PROVIDERS`, `RERANKING_ONNX_PROVIDERS`, `RERANKING_THREADS`) and the caps and
switches of the removed features (files, planning, skills, activity, documents, entities, code artifacts) are gone
too. `FORGETFUL_SERVER`, `FORGETFUL_TOKEN` and `FORGETFUL_SCOPES` became `AXIMEM_SERVER`, `AXIMEM_TOKEN` and
`AXIMEM_SCOPES`. The names of the release candidates are not read: `~/.config/axmem`, `~/.local/share/axmem` and the collection prefix `axmem` are not looked at, and any variable `AXMEM_*` in the environment or in a settings file stops the start of the server (`aximem-admin serve`, or the launcher with `--transport`) and of the tool commands of `aximem-admin` that run in this process (the other `aximem-admin` commands and the `aximem` client do not use the scope ceiling and do not check) with `Error: Variables of the old product name are set and are not read any more: AXMEM_SCOPES (now AXIMEM_SCOPES), ...` (every variable named, never a value), because the rename to Aximem is a hard one and an ignored `AXMEM_SCOPES` would allow every tool. What the release candidates wrote is still read: an export file whose header says `axmem-export` imports, and a memory collection that records its embedder under `axmem_embedder` is judged by that record. The first entry under `[Unreleased]` in [CHANGELOG.md](../CHANGELOG.md) tells how to keep existing data. The server names every removed setting it finds in the environment or a dotenv file at start (names are
matched without regard to case). The settings file of the old configuration directory (`~/.config/forgetful/.env` on Linux, the directory the platform gives the old name elsewhere) and `docker/.env` of the working directory are not read at all any more; when one exists, the start logs one warning that names the file and the settings in it (never their values) and says which files are read now (`~/.config/aximem/.env` and the settings file of the working directory). The old file is left as it was: move what you still need into the new one, under the names this version uses. A `FORGETFUL_SCOPES` that `AXIMEM_SCOPES` does not replace is the one that stops the
start of the server and of the in-process tool commands of `aximem-admin`: it used to limit the tools, and `AXIMEM_SCOPES` defaults to `*`, so the instance would allow every tool without
a word. Set `AXIMEM_SCOPES` to the old value, or to `*` to allow every tool on purpose. The SQL databases are gone and nothing
is migrated in place, and `aximem-admin import` reads only the `aximem-export` JSON lines format that `aximem-admin export` writes (and the header
`axmem-export` of the release candidates, same version), which no deployment of Forgetful produced: memories held in SQL cannot be carried over by a command and are created again (or
converted by hand to that format).

---

### Security Best Practices

1. **Production deployments**:
   - Pick a credential mode (`jwt`, `introspection` or `static`); use `none` only on a loopback bind that nothing forwards to (a proxy, a tunnel or a port mapping would make every caller the default tenant)
   - Use HTTPS for all endpoints (put a TLS-terminating proxy in front)
   - Rotate client secrets and static tokens regularly
   - Keep tokens out of the configuration: static tokens are stored as hashes only

2. **Token scopes**:
   - Define required scopes: `FASTMCP_SERVER_AUTH_*_REQUIRED_SCOPES`
   - Implement least-privilege access
   - `AXIMEM_SCOPES` and the scopes of a token limit the REST routes exactly as they limit the MCP tools: a route
     answers `403` when the tool it stands for (listed in the [API reference](api_reference.md#scopes-and-routes))
     is not permitted, so a read-only instance cannot create, change, link or obsolete a memory over REST either.
   - Aximem narrows the tools a token can use from its `scope` (or `scp`) claim, given as a
     space-separated string or a list. Aximem scopes are `*`, `read`, `write`, `read:<category>`
     and `write:<category>`, applied within the `AXIMEM_SCOPES` ceiling. Any other scope
     (`openid`, `email`, another API's scope) is ignored.
   - A token that carries scopes but none of the Aximem ones is denied every tool, so add one
     (for example `*`) to tokens whose scopes are only verifier requirements such as `api:read`.
     A token with no scope claim at all gets the full `AXIMEM_SCOPES` ceiling. A static token
     carries no scopes and gets the ceiling.

3. **Development vs production**:
   ```bash
   # Development - one local tenant, loopback bind only
   AUTH_MODE=none
   SERVER_HOST=127.0.0.1

   # Production - JWT required
   AUTH_MODE=jwt
   FASTMCP_SERVER_AUTH_JWT_JWKS_URI=https://auth.company.com/.well-known/jwks.json
   FASTMCP_SERVER_AUTH_JWT_ISSUER=https://auth.company.com
   FASTMCP_SERVER_AUTH_JWT_AUDIENCE=aximem-prod
   ```

---

### Troubleshooting

**"No authentication mode is configured, so the server will not start"**:
- Set `AUTH_MODE` (see the table above). For a local server, `AUTH_MODE=none` with `SERVER_HOST=127.0.0.1`

**"AUTH_MODE=none is accepted only when the HTTP server is bound to a loopback address"**:
- Bind `SERVER_HOST=127.0.0.1` (or `::1`), or choose `jwt`, `introspection` or `static`

**"Authentication required but no bearer token provided" / "Missing or invalid Authorization header"**:
- Client must send `Authorization: Bearer <token>`
- Check MCP client configuration

**"Token contains no 'tenant_id', 'tenant' or 'sub' claim"**:
- The token names no tenant; configure the identity provider to include one of those claims
- Verify the token with a JWT debugger

**401 Unauthorized**:
- Token expired, without an `exp` claim, invalid signature, wrong issuer or audience, inactive at the introspection endpoint, or not a configured static token
- Enable debug logging: `LOG_LEVEL=DEBUG` (tokens are never logged)

**"AUTH_MODE=jwt requires both FASTMCP_SERVER_AUTH_JWT_ISSUER and FASTMCP_SERVER_AUTH_JWT_AUDIENCE"**:
- Set both to the `iss` and `aud` that your identity provider puts in the tokens for Aximem
- Only `aximem-admin serve` refuses (it prints `Error: ...` and exits with code 1). `aximem-admin backup`, `export`, `re-embed` and its tool commands never serve a request and run with the same environment. The same goes for the other modes that lack settings: `static` without `AUTH_STATIC_TOKEN_HASHES`, `introspection` without its URL, client id or client secret

**403 "Tool '...' is not permitted under current scopes" from a REST route**:
- `AXIMEM_SCOPES`, or the `scope`/`scp` claim of the token, does not permit the tool the route stands for; give the token a scope that does (for example `read` or `write:memories`)

**415 "Content-Type must be application/json"**:
- A REST request with a body must send `Content-Type: application/json`

**421 / 403 from a server running `AUTH_MODE=none`**:
- The request came with a `Host` that is not `localhost` or a loopback address (`421`), or an `Origin` that is not a loopback origin and not in `CORS_ORIGINS` with `CORS_ENABLED=true` (`403`). Reach the server through `127.0.0.1`, `::1` or `localhost` (or list the name in `AXIMEM_ALLOWED_HOSTS`); a browser app on another origin must be named in `CORS_ORIGINS`. This is how a web page is kept from a credential-free server

**"FORGETFUL_SCOPES is set but is not read any more"**:
- Printed by `aximem-admin serve` and by the tool commands of `aximem-admin` (`memory`, `tools`, `call`, which run in process); the other `aximem-admin` commands (`backup`, `restore`, `export`, `import`, `qdrant-check`, `re-embed`) and the `aximem` client, which calls a server, do not use the scope ceiling and do not check it
- Set `AXIMEM_SCOPES` (to the old value, or `*` to allow every tool on purpose) and remove `FORGETFUL_SCOPES`

---

## CLI Configuration

Two commands come from the one package. `aximem` is the client: it executes the same tool registry as the MCP server
against a server, over HTTP, and never reaches Qdrant. `aximem-admin` is the operator's command: `serve`, `re-embed`,
`backup`, `restore`, `export`, `import`, `qdrant-check`, and `memory`, `tools` and `call` run in process. The settings
below belong to the client. `aximem-admin` reads the server settings of this guide (Qdrant, models, authentication) from the
environment and the settings files, as the server does, and has no `--server` and no `AXIMEM_SERVER`. Why the split exists,
and what it does not protect against: [Security: Two CLIs](security.md#two-clis).

### `AXIMEM_SERVER`

- **Default**: unset. The client has no local mode: with neither `--server URL` nor `AXIMEM_SERVER` it ends with exit code 1
  and this line on stderr, and it never opens Qdrant:

  ```text
  Error: no server set: run `aximem auth login --server URL` (or set AXIMEM_SERVER, or pass --server)
  ```

- **Purpose**: Server URL the `aximem` client executes against. The URL is normalized
  before use:
  - **Scheme**: when omitted, `http://` is assumed for loopback hosts
    (`localhost`, `127.0.0.1`, `[::1]`) and `https://` for every other host (secure by
    default). An explicit `http://`/`https://` scheme is kept (and lower-cased, so
    `HTTPS://host` works); any other scheme (e.g. `ftp://`) is rejected.
  - **Mount path**: when the URL has no path, the default `/mcp` mount path is set. An
    explicit path is left untouched, and a query string or fragment is preserved, so
    normalizing an already-normalized URL changes nothing.

  So `localhost:8020` becomes `http://localhost:8020/mcp` and `aximem.example.com`
  becomes `https://aximem.example.com/mcp`.

  Do not put credentials in the URL (`https://user:password@host`). `aximem auth
  login` drops them before saving the URL, and `auth status` and CLI error messages mask
  them. Use `AXIMEM_TOKEN` (below) to authenticate.
- **Set by**: `aximem auth login --server URL` (written to `~/.config/aximem/.env`),
  the `AXIMEM_SERVER` environment variable, or `--server URL` on a command. **Not** the
  `.env` file of the working directory: the client ignores `AXIMEM_SERVER` there (any
  spelling of the line: `export`, quotes, lower case, `${}`), because a cloned repository
  could otherwise name a server of its own and receive `AXIMEM_TOKEN` and every memory the
  client saves or searches. When that file names a server and nothing else does, the client
  ends with the no-server error above and adds this line (the value that was ignored is never repeated):

  ```text
  Note: ./.env sets AXIMEM_SERVER, which the CLI ignores in the settings file of the working directory. Use --server, the AXIMEM_SERVER environment variable or <your user settings file> (written by `aximem auth login`).
  ```

  If you relied on a `.env` in the working
  directory to choose the server, move the line to the environment, to `--server` or to the
  user's file (`aximem auth login --server URL` writes it). Every other setting of that
  `.env`, and the file as a whole for `aximem-admin serve` run in that directory, is read as
  before.

### `AXIMEM_TOKEN`

- **Default**: unset
- **Purpose**: Bearer token the `aximem` client sends to a server (a JWT, an introspected
  token or a static token, as the server is configured). Read from the shell environment
  only - deliberately never stored in `.env` files or anywhere else. When unset, the client
  sends no credential, which only a server running `AUTH_MODE=none` accepts. The token names
  the tenant, so the client reaches only that tenant's memories. The tool commands of
  `aximem-admin` run in process and are the `DEFAULT_TENANT` tenant; they send no token. Surrounding whitespace (such as a trailing newline from an env file or CI secret) is
  stripped and a blank value counts as unset. A value that still contains control or
  non-ASCII characters is rejected with an error that does not repeat the token.

### Remote request timeouts

The client bounds how long it waits on a server, so a URL that answers with a
non-MCP page (reverse-proxy error page, SPA catch-all, wrong `--server`) fails with
`Error: ...` and exit code 1 instead of hanging. The MCP handshake gets 30 seconds and
each request 300 seconds.

### Configuration precedence (highest wins)

1. Per-invocation flag: `--server URL`
2. Shell environment: `AXIMEM_SERVER`, `AXIMEM_TOKEN`
3. User config file: `~/.config/aximem/.env` (`aximem auth login --server URL` saves `AXIMEM_SERVER` there)
4. Nothing: the client ends with exit code 1 and the login line (there is no default server and no local mode)

This list is for `AXIMEM_SERVER`, the one setting that names a server for the client. The `.env` of the
working directory is not on it: it cannot set `AXIMEM_SERVER` (see above). For every other setting, which the server and
`aximem-admin` read, the order is the environment, then the user config file, then the `.env` of the working directory,
then the defaults.

### Moved and removed

| Before | Now |
|---|---|
| `aximem serve`, `re-embed`, `backup`, `restore`, `export`, `import`, `qdrant-check` | `aximem-admin <verb>`; `aximem <verb>` ends with exit code 2 and the line "moved to `aximem-admin <verb>`" |
| bare `aximem`, `aximem --transport ...`, `aximem --re-embed ...` (the launcher) | `aximem-admin` with the same arguments, or `uv run main.py`; bare `aximem` prints its help |
| `aximem ... --local`, or no server set (the client opened Qdrant) | removed: `--local` is an unknown flag; `aximem-admin memory\|tools\|call` run in process |

### `aximem auth`

`aximem auth login --server URL` checks the connection (sending `AXIMEM_TOKEN`, if set) and saves
`AXIMEM_SERVER` to the user config file. There is no interactive sign-in and nothing is cached on
disk. `aximem auth status` is read-only: it reports the active server and sends
`AXIMEM_TOKEN` (or nothing) as a plain bearer to prove the credentials work. A `401` is reported as
not authenticated.

---

## Memory Configuration

These settings control the atomic memory system's behavior and constraints.

The length and count limits below are checked when a memory is created or updated. Lowering
one later does not make memories that were stored under the old limit unreadable.

### `MEMORY_TITLE_MAX_LENGTH`
- **Default**: `200`
- **Description**: Maximum characters for memory titles
- **Rationale**: Titles must be "easily titled" and scannable at a glance
- **Atomic Memory Principle**: Force concise, clear titles
- **Example**: `MEMORY_TITLE_MAX_LENGTH=200`

### `MEMORY_CONTENT_MAX_LENGTH`
- **Default**: `2000`
- **Description**: Maximum characters for memory content, a first and cheap check
- **Rationale**: Enforces single-concept atomic memories (Zettelkasten principle)
- **Note**: The real limit is in tokens (see `MEMORY_QUERY_RESERVED_TOKENS`): about 1,200 characters of technical text.
  For longer content, split it into several atomic memories and link them. With no tokenizer held for any model (a remote
  embedder and a remote or no reranker, with no `EMBEDDING_TOKENIZER` or `RERANKING_TOKENIZER` named) this character limit,
  and the ones of the other fields, are the only size limits
- **Example**: `MEMORY_CONTENT_MAX_LENGTH=2000`

### `MEMORY_QUERY_RESERVED_TOKENS`
- **Default**: `64` (0 to 508)
- **Description**: Tokens of the reranker's window that are kept for its query when a memory is checked for size. A memory
  may have the reranker's window (512 for the default models) minus this value minus the special tokens of the reranker's
  pair (3 for a BERT reranker, 4 for XLM-RoBERTa), counted with the reranker's own tokenizer: 445 tokens with the default
  models and this default, 444 with `BAAI/bge-reranker-base`; a reranker that reads a longer window leaves a longer limit
- **Effect**: `create_memory` and `update_memory` refuse a memory over that count, naming the model that counted (`counted
  with the reranker's tokenizer`), the count and the limit. The embedder has a limit of its own that this value does not
  touch: its window less the special tokens of a single text and the tokens of its document prefix (510 for the default
  embedder, 508 for e5, 254 for MiniLM-L6), counted on the embedding text. The number clients are told in the server
  instructions and the tool descriptions is the smaller of the limits the server holds, and the start-up log line `memory
  size limit: ...` says which, once the models have loaded (none: only the character limits apply when no tokenizer is
  held). Raising the value shrinks the memories that are accepted and keeps more of a long query in the reranker; it never
  makes the reranker cut a memory. A value that leaves a reranker's window no room for one token of a memory refuses the start
- **Applies to**: each model whose tokenizer the server holds (the local TensorRT models, and a remote model whose
  tokenizer `EMBEDDING_TOKENIZER` or `RERANKING_TOKENIZER` names, or tiktoken knows for an OpenAI model); a model with none
  has no view; see [GPU models](gpu-models.md#the-size-of-a-memory), which lists the expected number for each setup
- **Example**: `MEMORY_QUERY_RESERVED_TOKENS=64`

### `MEMORY_CONTEXT_MAX_LENGTH`
- **Default**: `500`
- **Description**: Maximum characters for memory context field
- **Purpose**: Brief explanation of WHY this memory matters, HOW it relates, WHAT implications
- **Example**: `MEMORY_CONTEXT_MAX_LENGTH=500`

### `MEMORY_KEYWORDS_MAX_COUNT`
- **Default**: `10`
- **Description**: Maximum number of keywords per memory
- **Purpose**: Semantic clustering and search optimization
- **Example**: `MEMORY_KEYWORDS_MAX_COUNT=10`

### `MEMORY_TAGS_MAX_COUNT`
- **Default**: `10`
- **Description**: Maximum number of tags per memory
- **Purpose**: Categorization and filtering
- **Example**: `MEMORY_TAGS_MAX_COUNT=10`

### `MEMORY_KEYWORD_MAX_LENGTH`
- **Default**: `100`
- **Description**: Maximum characters for a single memory keyword (after trimming whitespace)
- **Purpose**: Keywords are search terms, not sentences. Bounding each item also bounds the text that is embedded and token-counted for every search that returns the memory
- **Note**: Applies when memories are created or updated; memories stored earlier with longer keywords stay readable
- **Example**: `MEMORY_KEYWORD_MAX_LENGTH=100`

### `MEMORY_TAG_MAX_LENGTH`
- **Default**: `100`
- **Description**: Maximum characters for a single memory tag (after trimming whitespace)
- **Purpose**: Tags are short category labels; see `MEMORY_KEYWORD_MAX_LENGTH` for why each item is bounded
- **Note**: Applies when memories are created or updated; memories stored earlier with longer tags stay readable
- **Example**: `MEMORY_TAG_MAX_LENGTH=100`

### `MEMORY_SOURCE_FILE_MAX_LENGTH`
- **Default**: `4096`
- **Description**: Maximum characters for a single `source_files` path (after trimming whitespace)
- **Purpose**: Keeps provenance paths bounded; the default matches the Linux `PATH_MAX`
- **Note**: Applies when memories are created or updated; memories stored earlier stay readable
- **Example**: `MEMORY_SOURCE_FILE_MAX_LENGTH=4096`

### `MEMORY_SOURCE_FILES_MAX_COUNT`
- **Default**: `50`
- **Description**: Maximum number of `source_files` paths per memory (REST and MCP, create and update). The paths count towards the size of the stored memory but not towards the token budget of a search, so without a cap a memory could be arbitrarily large and still look small
- **Note**: Applies when memories are created or updated; memories stored earlier stay readable
- **Example**: `MEMORY_SOURCE_FILES_MAX_COUNT=50`

### `MEMORY_QUERY_MAX_LENGTH`, `MEMORY_QUERY_CONTEXT_MAX_LENGTH`
- **Default**: `2000`, `2000`
- **Description**: Maximum characters of a search `query` and of its `query_context` (REST and MCP). Both go through the embedder and the reranker, whose time grows with their length and which serve every tenant through one worker each; a text above the limit is refused (`400` over REST, a tool error over MCP) before any model runs
- **Example**: `MEMORY_QUERY_MAX_LENGTH=2000`

### `MEMORY_OBSOLETE_REASON_MAX_LENGTH`
- **Default**: `500`
- **Description**: Maximum characters of the reason given to `mark_memory_obsolete` or `DELETE /api/v1/memories/{id}`. The reason must be a text that is not blank and can be encoded as UTF-8; a number, an object, a blank text or one above the limit is refused (`400` over REST, a tool error over MCP) and the memory stays as it was. The reason is stored and returned with every read of the memory
- **Example**: `MEMORY_OBSOLETE_REASON_MAX_LENGTH=500`

### `MEMORY_LINKS_MAX_PER_REQUEST`
- **Default**: `50`
- **Description**: Most memory ids that one `link_memories` or `unlink_memories` call, or one `POST /api/v1/memories/{id}/links`, may name (duplicates and the memory itself are dropped before counting on MCP)
- **Example**: `MEMORY_LINKS_MAX_PER_REQUEST=50`

### `MEMORY_TOKEN_BUDGET`
- **Default**: `8000`
- **Description**: Maximum tokens for query results (protects LLM context window)
- **Behavior**: System prioritizes by importance, then truncates to fit budget (`truncated: true` in the response)
- **Note**: Increase if you have larger context windows; decrease for smaller models. A REST search request can lower the budget with `token_context_threshold` but never exceed this value
- **Example**: `MEMORY_TOKEN_BUDGET=8000`

### `TIKTOKEN_LOAD_TIMEOUT_SECONDS`
- **Default**: `30`
- **Description**: Seconds the start-up waits for the tiktoken encoding that counts the tokens of a query result. The server (and every command that builds the runtime in process) loads it before it reports ready, so the first query never waits for it. tiktoken fetches its data from the network on first use, and a host that drops the packets of outbound connections would otherwise leave that first query waiting for the operating system's connect timeout (minutes)
- **Behavior**: When the encoding is not loaded in time, or cannot be loaded, the process exits with code 1 and one line that names `TIKTOKEN_CACHE_DIR` and the command that fills it: `Error: the token counter cannot start: the tiktoken encoding of the token counter cannot be loaded (...)` for `serve`, and `Error: the tiktoken encoding of the token counter cannot be loaded (...)` for the commands that run the tools in process (`aximem-admin memory`, `aximem-admin call`, `aximem-admin tools`). A host whose `TIKTOKEN_CACHE_DIR` already holds the data loads it from disk and opens no connection
- **Note**: `TIKTOKEN_CACHE_DIR` is read by tiktoken from the process environment, never from a settings file; the offline setup is in [GPU models](gpu-models.md#pre-seeding-an-offline-host)
- **Example**: `TIKTOKEN_LOAD_TIMEOUT_SECONDS=30`

### `MEMORY_MAX_MEMORIES`
- **Default**: `20`
- **Description**: Maximum number of memories returned per query
- **Behavior**: Hard limit regardless of token budget; memories dropped by this limit are reported with `truncated: true`
- **Example**: `MEMORY_MAX_MEMORIES=20`

### `MEMORY_NUM_AUTO_LINK`
- **Default**: `3`
- **Description**: Number of similar memories to automatically link on creation
- **Values**:
  - `0` - Disable auto-linking
  - `1-10` - Number of links to create
- **Rationale**: Builds knowledge graph automatically
- **Example**: `MEMORY_NUM_AUTO_LINK=5`

### `MEMORY_SIMILARITY_THRESHOLD`
- **Default**: `0.7`
- **Description**: Minimum cosine similarity required for an automatic memory link
- **Behavior**: Applies on creation and embedding rebuild; existing links are not removed
- **Example**: `MEMORY_SIMILARITY_THRESHOLD=0.8`

### `OBSOLETE_WARNING_ENABLED`
- **Default**: `true`
- **Description**: Warn when a created memory is similar to superseded memories
- **Behavior**: Warning-only in response payload, max 3 matches, same tenant, all project scopes; never blocks creation; adds one vector query per `create_memory`; when `false`, `obsolete_matches` is always `[]` and no query runs
- **Example**: `OBSOLETE_WARNING_ENABLED=false`

### `OBSOLETE_WARNING_THRESHOLD`
- **Default**: `0.89`
- **Description**: Minimum cosine similarity for obsolete-memory warnings
- **Behavior**: Validated in (0, 1]; ignored when OBSOLETE_WARNING_ENABLED is false
- **Example**: `OBSOLETE_WARNING_THRESHOLD=0.92`

---

## Project Scope

A project is an optional free-form scope label on a memory (the `project` argument of `create_memory`,
`update_memory`, `query_memory` and `get_recent_memories`; `-p/--project` on the `aximem` and `aximem-admin` memory commands). It is trimmed, 1 to
500 characters, and created the first time it is used. There is nothing to configure and no project records
to manage. Each tenant has its own scopes: the same label used by two tenants is two separate scopes.

---

## Provenance Defaults

These settings allow you to stamp every object created through an Aximem server instance with identifying information about the agent and software doing the encoding. Useful when multiple agents or tools write to the same knowledge base.

Values are checked at startup against the length limits of the fields they are copied into (noted per setting below); an over-long value stops startup with an error naming the setting, instead of failing every create later.

### `ENCODING_AGENT`
- **Default**: `""` (empty, not applied)
- **Description**: Software or tool running the agent (e.g., the AI coding tool or script)
- **Note**: At most 100 characters
- **Example**: `ENCODING_AGENT=OpenCode`

### `ENCODING_VERSION`
- **Default**: `""` (empty, not applied)
- **Description**: Version of the encoding software
- **Note**: At most 50 characters
- **Example**: `ENCODING_VERSION=1.3.13`

### `AGENT_ID`
- **Default**: `""` (empty, not applied)
- **Description**: Identity of the agent doing the encoding (logical name, not an instance ID)
- **Note**: At most 100 characters
- **Example**: `AGENT_ID=CodeAgentUltra`

### `AGENT_VERSION`
- **Default**: `""` (empty, not applied)
- **Description**: Version of the agent
- **Note**: At most 50 characters
- **Example**: `AGENT_VERSION=1.0`

### `AGENT_MODEL`
- **Default**: `""` (empty, not applied)
- **Description**: LLM model the agent is running on
- **Note**: At most 100 characters
- **Example**: `AGENT_MODEL=claude-sonnet-4-6`

### `ENFORCE_ENV_OVERWRITE`
- **Default**: `false`
- **Description**: When `true`, environment-level provenance values override any values provided by the calling agent. Use this to enforce consistent provenance across a shared server regardless of what individual agents pass in.
- **Values**: `true`, `false`
- **Example**: `ENFORCE_ENV_OVERWRITE=true`

### Example Configuration

```bash
# Tag all writes from this server with the encoding agent and model
ENCODING_AGENT=OpenCode
ENCODING_VERSION=1.3.13
AGENT_ID=CodeAgentUltra
AGENT_VERSION=1.0
AGENT_MODEL=claude-sonnet-4-6
# Prevent individual agents from overriding these values
ENFORCE_ENV_OVERWRITE=true
```

---

## Search Configuration

### `EMBEDDING_PROVIDER`
- **Default**: `TensorRT`
- **Description**: Embedding generation provider
- **Current Support**: TensorRT | Azure | Google | OpenAI | Ollama | gateway
- **Values**:
  - `TensorRT` - The model runs in the server process on an NVIDIA GPU with TensorRT, in strict fp32 (the default model pools by CLS and gives unit-length vectors; see the [supported models](gpu-models.md#supported-models)). No other service is needed. There is no CPU path and no fallback: a server that cannot start the engine refuses to start and says why. See [GPU models](gpu-models.md)
  - `Azure`, `Google`, `OpenAI`, `Ollama` - Remote providers, configured below
  - `gateway` - An optional HTTP embeddings gateway, configured below
- **Note**: Matched case-insensitively. Any other value (including the removed `FastEmbed`) stops startup with an error naming the setting; an empty value keeps the default. Changing the provider needs a re-embed of all existing memories, see the [Embedding Migration Guide](./embedding_migration.md). `gateway` is optional: no `GATEWAY_*` setting is used or required while another provider is selected, and the default configuration needs no network access once the model files and the tiktoken data are on disk
- **Example**: `EMBEDDING_PROVIDER=TensorRT`

### `EMBEDDING_MODEL`
- **Default**: `BAAI/bge-small-en-v1.5`
- **Description**: Embedding model identifier
- **Properties**: 384 dimensions, optimized for semantic similarity
- **Note**: For `TensorRT`, a Hugging Face repository id (`owner/name`) holding `onnx/model.onnx` and `tokenizer.json`. Any embedder of the [supported models](gpu-models.md#supported-models) can be named (the bge, e5, multilingual-e5, nomic, mxbai, arctic, all-MiniLM, all-mpnet and bge-m3 families): its pooling, prefixes and window are read from the model's own files, and `EMBEDDING_DIMENSIONS` must be its width. The supported models are fetched at a pinned revision and checked against pinned SHA-256 digests (`Xenova/bge-small-en-v1.5` is the same file as the default). Any other repository is fetched at `main`, warned about at every start, and refused with the cause `model-unsupported` unless its own files say how to use it (see [Models that are not listed](gpu-models.md#models-that-are-not-listed)). For the other providers it is the model name that provider expects. Changing this requires re-embedding all existing memories. See [Embedding Migration Guide](./embedding_migration.md)
- **Example**: `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`

### `EMBEDDING_DIMENSIONS`
- **Default**: `384`
- **Description**: Vector dimensions for embeddings
- **Note**: Must match the model's output dimensions, or, for a model that can be cut to narrower widths (Matryoshka: `nomic-ai/nomic-embed-text-v1.5`, `mixedbread-ai/mxbai-embed-large-v1`, `Snowflake/snowflake-arctic-embed-m-v1.5`), one of the widths that its line in the [supported models](gpu-models.md#matryoshka-widths) lists. With `TensorRT` the server embeds one text at startup and refuses to start with an error that names both widths (or the widths the model can be cut to) when they differ; with `gateway`, `Azure`, `Google`, `OpenAI` and `Ollama` every reply is checked (the vector must be exactly this wide and hold no NaN or infinite number; a wrong width is refused with `<provider> returned N-dimensional embeddings but EMBEDDING_DIMENSIONS is M`, and a re-embedding then records the batch as failed at once). Changing it for existing memories needs `--re-embed`
- **Example**: `EMBEDDING_DIMENSIONS=384`

### `EMBEDDING_POOLING`
- **Default**: blank (the model's own files, else its line in the supported models: CLS for the bge models; a model that states none is refused)
- **Values**: `cls`, `mean`, blank
- **Description**: How the local embedder turns the token vectors of a text into one vector: the vector of the first token (`cls`, what the bge models define) or the mean of all of them over the attention mask (`mean`, what e5, nomic and the sentence-transformers models define)
- **Note**: Only used when `EMBEDDING_PROVIDER=TensorRT`. A blank value takes the pooling the model's own `1_Pooling/config.json` states, else its line of the [supported models](gpu-models.md#what-the-server-reads-from-a-model); a model that states none is refused (`model-unsupported`). A set value wins over both. A change makes every stored vector differ from a new one: the server refuses to start on a collection made with another pooling until you run `aximem-admin re-embed` ([embedding migration](embedding_migration.md))
- **Example**: `EMBEDDING_POOLING=mean`

### `EMBEDDING_QUERY_PREFIX` and `EMBEDDING_DOCUMENT_PREFIX`
- **Default**: blank (the model's own prompts; none for the bge models)
- **Description**: The text written before a search query and before a stored text when it is embedded, for models that were trained with one (`query: ` and `passage: ` for e5, `search_query: ` and `search_document: ` for nomic)
- **Note**: Used by every embeddings provider (the remote adapters write them before the text too). A blank value is the model's own prefix for `TensorRT` (its `prompts`, else its line of the [supported models](gpu-models.md#prefixes)) and no prefix for the other providers; a set value replaces the model's prefix and is written verbatim, with no trimming. A search embeds its query with the query prefix and a save embeds the text with the document prefix. A prefix counts against the size limit of a memory, whose limit is the embedder's window less its special tokens and less the tokens of the document prefix (508 instead of 510 for `passage: `), and against the room of a search query, which the query prefix takes from. A change of either prefix is refused at start until you run `aximem-admin re-embed` ([embedding migration](embedding_migration.md#changing-the-model-the-pooling-or-a-prefix))
- **Example**: `EMBEDDING_DOCUMENT_PREFIX=passage: `

### `MODEL_WINDOW_CAP`
- **Default**: `512`
- **Values**: Integers from 8
- **Description**: The most tokens a local model reads: the lower of this and the model's own window. A model with a longer window (8192 for nomic and bge-m3) is read up to this many tokens, which keeps the GPU memory of its engine as it is for a 512-token model
- **Note**: Only used for the local TensorRT models; a local reranker always reads 512 tokens and ignores it. The window of a model is the lowest of the limits its files give, and this value only lowers it. The engine reserves GPU memory for the longest text it is built for, so a higher cap costs more GPU memory than the [table](gpu-models.md#supported-models) says. Changing it builds a new engine once. It is not part of the record of the memory collection: it only changes how many tokens of a long text are read
- **Example**: `MODEL_WINDOW_CAP=512`

### `EMBEDDING_TF32`
- **Default**: `false`
- **Values**: `true`, `false`
- **Description**: Let the embeddings engine build use TF32 tensor-core math, which is faster on recent NVIDIA GPUs and no longer bit-exact fp32
- **Note**: Only used when `EMBEDDING_PROVIDER=TensorRT`. The default builds a strict fp32 engine (the TensorRT TF32 flag is cleared explicitly). fp16 and bf16 are not supported at all. Changing the value changes the engine fingerprint and rebuilds the engine on the next start
- **Example**: `EMBEDDING_TF32=true`

### `EMBEDDING_MAX_BATCH`
- **Default**: `8`
- **Values**: Positive integers
- **Description**: The largest batch of texts the embedder engine is built for. An execution context reserves GPU memory for the largest shape in the engine, so this is the main lever on the GPU memory of the embedder
- **Note**: Only used when `EMBEDDING_PROVIDER=TensorRT`. A search or a save embeds one text per call and is not affected; `aximem-admin import` and `aximem-admin re-embed` embed longer lists in chunks of this size, so a lower value means more passes and a slower run, and a higher value the reverse at the cost of GPU memory. The sequence length stays at the window of the model (512 tokens for the default). The value is part of the engine fingerprint: changing it builds a new engine once (about 6 to 8 seconds) and never loads one built for another batch. See [Choosing the batch sizes](../README.md#choosing-the-batch-sizes)
- **Example**: `EMBEDDING_MAX_BATCH=16`

### `EMBEDDING_MODEL_DIR`
- **Default**: `models/embedder` in the platform user data directory (e.g., `~/.local/share/aximem/models/embedder`)
- **Description**: Where the TensorRT embedder keeps the model files (`onnx/model.onnx`, `tokenizer.json`, the file of weights `onnx/model.onnx_data` of a model that has external data, and the small metadata files that say how the model is used) and a `manifest.json` with their SHA-256, under a directory named after the repository (`BAAI--bge-small-en-v1.5`)
- **Note**: Only used when `EMBEDDING_PROVIDER=TensorRT`. Files already present are never downloaded, so a host without internet access can be seeded by copying the directory, and `HF_HUB_OFFLINE=1` then keeps the Hugging Face client from trying (see [Model files and offline hosts](gpu-models.md#model-files-and-offline-hosts)). A file that no longer matches its recorded SHA-256 stops startup
- **Example**: `EMBEDDING_MODEL_DIR=/var/lib/aximem/models/embedder`

### `EMBEDDING_ENGINE_CACHE_DIR`
- **Default**: `models/tensorrt` in the platform user data directory (e.g., `~/.local/share/aximem/models/tensorrt`), the same default as `RERANKING_ENGINE_CACHE_DIR`
- **Description**: Where the built embeddings engine is cached, one directory per fingerprint, inside a directory named after the model
- **Note**: Only used when `EMBEDDING_PROVIDER=TensorRT`. The fingerprint covers the model SHA-256 (and that of its external data file), TensorRT version, GPU name, compute capability, driver major version, `EMBEDDING_TF32` and the optimization profile (batch 1 to `EMBEDDING_MAX_BATCH`, sequence 2 to the window of the model); a change in any of them rebuilds the engine. The pooling and the prefixes are not part of it. The embedder and the reranker may share one cache directory because each engine has a directory of its own. See [GPU models](gpu-models.md#engine-cache)
- **Example**: `EMBEDDING_ENGINE_CACHE_DIR=/var/lib/aximem/models/tensorrt`

### `EMBEDDING_REQUEST_TIMEOUT_SECONDS`
- **Default**: `60`
- **Values**: Positive number of seconds
- **Description**: Per-request timeout for the remote embedding providers (Azure, Google, OpenAI, Ollama and the gateway), so a server that accepts a connection but never answers fails the request instead of hanging it
- **Note**: Ignored by TensorRT (local). The OpenAI and Azure SDK clients retry failed requests twice, so a single call can take up to three times this value; the gateway adapter makes up to four attempts per request. Raise it if your server needs longer to answer, for example while an Ollama model is loading
- **Example**: `EMBEDDING_REQUEST_TIMEOUT_SECONDS=120`

### `EMBEDDING_TOKENIZER`
- **Default**: blank
- **Values**: A tiktoken encoding name (`cl100k_base`), the path of a Hugging Face `tokenizer.json`, or blank
- **Description**: The tokenizer the server counts a memory with for a **remote** embedder (Azure, Google, OpenAI, Ollama and the gateway), so that a memory the model would cut is refused instead of stored with its end unreadable by meaning. Blank asks tiktoken for the encoding of the OpenAI and Azure OpenAI models by name (`EMBEDDING_MODEL`, then `AZURE_DEPLOYMENT` for Azure): `text-embedding-3-small`, `text-embedding-3-large` and `text-embedding-ada-002` use `cl100k_base`
- **Note**: Ignored by `TensorRT`, which holds its own tokenizer. With a blank value and a model tiktoken does not know (any model of Ollama, Google or the gateway, an OpenAI-compatible server with a model of its own) the server holds no tokenizer for the embedder and keeps no token limit for it, only the character limits; the start-up line `memory size limit: ...` says so and names this setting. A tokenizer file is downloaded by you from the model's page and its path given here (the server fetches nothing for it); a path that is not a file or a file that cannot be parsed refuses the start with one line. Any encoding other than `cl100k_base` is fetched by tiktoken on first use (`TIKTOKEN_CACHE_DIR` holds it on a host without a network, `TIKTOKEN_LOAD_TIMEOUT_SECONDS` bounds the wait). See [GPU models](gpu-models.md#remote-models-embedding_tokenizer-and-reranking_tokenizer)
- **Example**: `EMBEDDING_TOKENIZER=/opt/models/nomic-embed-text/tokenizer.json`

### `EMBEDDING_WINDOW`
- **Default**: blank (8191 with a tiktoken encoding, 512 with a tokenizer file)
- **Values**: Integers from 8, or blank
- **Description**: The most tokens the remote embedder reads of one text, special tokens and prefix included. A memory may have this many tokens minus the special tokens the tokenizer adds around a text and minus the tokens of `EMBEDDING_DOCUMENT_PREFIX`
- **Note**: Only used for a remote embedder whose tokenizer is held (see `EMBEDDING_TOKENIZER`). Set it for a model that reads more than 512 tokens or fewer (the model card, or the context length the server runs it with, says how many). The local TensorRT embedder reads its window from the model's files (see `MODEL_WINDOW_CAP`)
- **Example**: `EMBEDDING_WINDOW=2048`

### `DENSE_SEARCH_CANDIDATES`
- **Default**: `20`
- **Description**: Number of candidates each leg of a search (the dense leg, and each field of the keyword leg) retrieves before the fusion and the reranker
- **Performance**: Higher values = better recall, slower queries
- **Note**: A search for `k` results always fetches at least `k` candidates, so values below `k` never reduce the number of results. Reranking only reorders candidates when there are more of them than `k`
- **GPU memory**: With the `TensorRT` reranker and no `RERANKING_MAX_BATCH`, this is also the largest batch the reranker engine is built for, so a higher value makes the engine reserve more GPU memory (and builds a new engine once)
- **Example**: `DENSE_SEARCH_CANDIDATES=100`

### `LEXICAL_SEARCH_ENABLED`
- **Default**: `true`
- **Description**: Whether `query_memory` runs a keyword leg beside the dense leg and fuses the two by reciprocal rank fusion before reranking
- **Effect**: The keyword leg finds the exact tokens (`#2335`, `db2`, `ADR-0042`) that a dense embedding blurs. `false` goes back to the dense leg alone, with no change to the stored data (the full-text indexes are then no longer made at start, and existing ones are left as they are). Needs Qdrant 1.20.0 or newer, which is the minimum for every setting
- **Note**: Automatic linking and the obsolete-memory warning always use the dense leg. See [Search](search.md)
- **Example**: `LEXICAL_SEARCH_ENABLED=false`

### `LEXICAL_SEARCH_FIELDS`
- **Default**: `["content"]`
- **Description**: The memory fields that get a full-text index (the `word` tokenizer, BM25 scoring) and a keyword leg; a JSON list of `title`, `content`, `context` and `keywords`. `tags` cannot be named: its payload index serves the filters, and a field has one index
- **Note**: On a corpus of 684 agent notes the content alone did best; a leg on the title, or on the keywords, added noise (see the evaluation in the changelog)
- **Effect**: Each field is one more leg in the fusion, with one more index that Qdrant keeps up to date on every write. A field added to the list gets its index on the live collection at the next start, built from the stored memories; a field taken off leaves its index in place. A start refuses an index that has no BM25 scoring or another tokenizer
- **Example**: `LEXICAL_SEARCH_FIELDS=["content","title"]`

### `LEXICAL_SEARCH_DENSE_WEIGHT`
- **Default**: `2.0` (a number above 0)
- **Description**: How much the dense leg counts against each keyword leg when Qdrant fuses them by reciprocal rank fusion (its `weights`; a keyword leg counts 1)
- **Effect**: Higher keeps the memories the vector search ranks first nearer the top; lower lets an exact token outweigh them. Qdrant's weighted fusion saturates, so a large weight does not silence a keyword match
- **Example**: `LEXICAL_SEARCH_DENSE_WEIGHT=1.0`

### Azure Embedding Provider Configuration

**Note**: These settings only apply when `EMBEDDING_PROVIDER=Azure`. `AZURE_ENDPOINT`, `AZURE_DEPLOYMENT`, `AZURE_API_VERSION` and `AZURE_API_KEY` are all required: startup fails with an error naming the missing ones.

#### `AZURE_ENDPOINT`
- **Default**: (empty string)
- **Description**: Azure OpenAI service endpoint URL
- **Format**: `https://<resource-name>.openai.azure.com/`
- **Example**: `AZURE_ENDPOINT=https://my-openai.openai.azure.com/`

#### `AZURE_DEPLOYMENT`
- **Default**: (empty string)
- **Description**: Azure OpenAI embedding model deployment name
- **Example**: `AZURE_DEPLOYMENT=text-embedding-ada-002`

#### `AZURE_API_VERSION`
- **Default**: (empty string)
- **Description**: Azure OpenAI API version to use
- **Example**: `AZURE_API_VERSION=2023-05-15`

#### `AZURE_API_KEY`
- **Default**: (empty string)
- **Description**: Azure OpenAI API authentication key
- **Security**: **Keep this secret** - never commit to version control
- **Example**: `AZURE_API_KEY=your-azure-api-key-here`

#### `AZURE_SUPPORTS_DIMENSIONS`
- **Default**: `true`
- **Description**: Whether the deployment supports the `dimensions` parameter (`EMBEDDING_DIMENSIONS` is sent with every request when enabled)
- **Note**: Set to `false` for `text-embedding-ada-002` deployments, which reject the parameter with an HTTP 400. `text-embedding-3-*` deployments support it
- **Example**: `AZURE_SUPPORTS_DIMENSIONS=false`

### Google Embedding Provider Configuration

**Note**: These settings only apply when `EMBEDDING_PROVIDER=Google`

#### `GOOGLE_AI_API_KEY`
- **Default**: (empty string)
- **Description**: Google AI API key for embedding generation
- **Security**: **Keep this secret** - never commit to version control
- **Example**: `GOOGLE_AI_API_KEY=your-google-api-key-here`

### OpenAI Embedding Provider Configuration

**Note**: These settings only apply when `EMBEDDING_PROVIDER=OpenAI`

> **Dimension mismatch warning**: If switching from another provider (e.g., TensorRT at 384 dimensions) to OpenAI, existing memory embeddings will be incompatible. You must re-embed all existing memories after changing providers. See the [Embedding Migration Guide](./embedding_migration.md) for instructions.

#### `OPENAI_API_KEY`
- **Default**: (empty string)
- **Description**: OpenAI API key for embedding generation
- **Security**: **Keep this secret** - never commit to version control
- **Example**: `OPENAI_API_KEY=sk-your-openai-api-key-here`

#### `OPENAI_BASE_URL`
- **Default**: (empty string)
- **Description**: Custom base URL for OpenAI-compatible endpoints (llama.cpp, vLLM, LiteLLM)
- **Note**: When set, `OPENAI_API_KEY` becomes optional (a placeholder is used automatically)
- **Tip**: See the [llama.cpp migration scenario](./embedding_migration.md#openai-compatible-local-server-llamacpp-vllm) for server configuration tips (batch size, etc.)
- **Example**: `OPENAI_BASE_URL=http://localhost:8080/v1`

#### `OPENAI_SUPPORTS_DIMENSIONS`
- **Default**: `true`
- **Description**: Whether the endpoint supports the `dimensions` parameter
- **Note**: Set to `false` for endpoints that error on the dimensions param (e.g. llama.cpp)
- **Example**: `OPENAI_SUPPORTS_DIMENSIONS=false`

### Ollama Embedding Provider Configuration

**Note**: These settings only apply when `EMBEDDING_PROVIDER=Ollama`

> Ollama uses native async via the `ollama` Python SDK. No API key required (Ollama runs locally). The SDK is a core dependency, installed with the server; the package has no optional extras.

#### `OLLAMA_BASE_URL`
- **Default**: `http://localhost:11434`
- **Description**: Ollama server URL
- **Example**: `OLLAMA_BASE_URL=http://localhost:11434`

### Gateway Embedding Provider Configuration

**Note**: These settings only apply when `EMBEDDING_PROVIDER=gateway`; they are loaded with the other settings but only the gateway provider uses them (a blank or malformed `GATEWAY_METADATA` cannot stop another provider). `GATEWAY_URL`, `GATEWAY_BACKEND`, `GATEWAY_MODEL` and `GATEWAY_AGENT_ID` are required: startup fails with an error naming the missing ones.

The provider posts JSON to an HTTP embeddings gateway: `POST {GATEWAY_URL}{GATEWAY_PATH}` with the fields `request_id`, `agent_id`, `backend`, `model`, `input` (1 to 256 texts, in order), `metadata` and, when enabled, `dimensions`. The reply carries one vector per text in input order. A call with more than 256 texts is split into requests of at most 256. Each request has a fresh `request_id`, an `X-Idempotency-Key` that stays the same when that request is retried, and an `X-Correlation-Id` shared by all requests of one call.

A reply is checked before anything is stored: the number of vectors must equal the number of texts, every vector must be exactly `EMBEDDING_DIMENSIONS` numbers wide, and no number may be NaN or infinite. Otherwise the call fails with an error that names the mismatch. Statuses 429 and 503 are retried, waiting for `Retry-After` (at most 30 seconds), and 502, 504 and network errors are retried with a growing wait, up to four attempts in all. 403 (for example a budget or model refusal), 422 and every other status fail at once. Error messages carry the status and the gateway's `code` only, never the response body, the token or the texts.

> **Re-embed required**: vectors from the gateway's model are not comparable with vectors from any other model. After switching to or from `gateway`, set `EMBEDDING_DIMENSIONS` to the width the gateway's model returns and run `aximem-admin re-embed`. See the [Embedding Migration Guide](./embedding_migration.md).

#### `GATEWAY_URL`
- **Default**: (empty string)
- **Description**: Base URL of the gateway, `http://` or `https://`
- **Note**: Must not contain credentials, a query or a fragment (an empty `?` or `#` counts: the path would be appended after it); use `GATEWAY_TOKEN` and `GATEWAY_PATH`
- **Example**: `GATEWAY_URL=https://embeddings.example.net`

#### `GATEWAY_PATH`
- **Default**: `/api/v1/embeddings`
- **Description**: Path appended to `GATEWAY_URL`
- **Example**: `GATEWAY_PATH=/api/v1/embeddings`

#### `GATEWAY_TOKEN`
- **Default**: (empty string)
- **Description**: Credential for the gateway. With the default `GATEWAY_AUTH_HEADER` it is sent as `Authorization: Bearer <token>`; with any other header name the raw token is sent. Nothing is sent when it is empty
- **Security**: **Keep this secret** - never commit to version control. It is held as a secret value, so it does not appear in the settings' representation or in logs. It must be printable ASCII
- **Example**: `GATEWAY_TOKEN=your-gateway-token-here`

#### `GATEWAY_AUTH_HEADER`
- **Default**: `Authorization`
- **Description**: Name of the header that carries the token
- **Example**: `GATEWAY_AUTH_HEADER=X-Api-Key`

#### `GATEWAY_TENANT_HEADER`
- **Default**: `X-Tenant-Id`
- **Description**: Name of the header that carries `GATEWAY_TENANT`
- **Example**: `GATEWAY_TENANT_HEADER=X-Tenant-Id`

#### `GATEWAY_TENANT`
- **Default**: (empty string)
- **Description**: Tenant the gateway should account the requests to. The header is sent only when this is set
- **Example**: `GATEWAY_TENANT=acme`

#### `GATEWAY_BACKEND`
- **Default**: (empty string)
- **Description**: Value of the request's `backend` field: which of the gateway's backends serves the model
- **Example**: `GATEWAY_BACKEND=local`

#### `GATEWAY_MODEL`
- **Default**: (empty string)
- **Description**: Value of the request's `model` field. `EMBEDDING_MODEL` is not used by this provider
- **Example**: `GATEWAY_MODEL=embed-small`

#### `GATEWAY_AGENT_ID`
- **Default**: (empty string)
- **Description**: Value of the request's `agent_id` field, the caller identity the gateway sees
- **Example**: `GATEWAY_AGENT_ID=aximem`

#### `GATEWAY_METADATA`
- **Default**: `{}`
- **Description**: JSON object of string values sent as the request's `metadata` field. Aximem adds no values of its own
- **Note**: Read as text, so a blank or malformed value stops only the `gateway` provider (with `GATEWAY_METADATA must be a JSON object of string values`), never a server that uses another provider; a blank value means no metadata
- **Example**: `GATEWAY_METADATA={"team": "memory"}`

#### `GATEWAY_SUPPORTS_DIMENSIONS`
- **Default**: `false`
- **Description**: Send `EMBEDDING_DIMENSIONS` as the request's optional `dimensions` field, for models that can return a shorter vector
- **Note**: The returned width must equal `EMBEDDING_DIMENSIONS` whether or not the field is sent
- **Example**: `GATEWAY_SUPPORTS_DIMENSIONS=true`

### Re-ranking Configuration

#### `RERANKING_ENABLED`
- **Default**: `true`
- **Description**: Enable re-ranking of search results for improved relevance
- **Values**: `true`, `false`
- **Note**: Improves search quality at the cost of additional processing. With the default `TensorRT` provider, `true` means an NVIDIA GPU is required: see [GPU models](gpu-models.md). `false` needs no GPU and no TensorRT libraries
- **Example**: `RERANKING_ENABLED=true`

#### `RERANKING_PROVIDER`
- **Default**: `TensorRT`
- **Description**: Re-ranking model provider
- **Current Support**: `TensorRT` | `HTTP`
- **Values**:
  - `TensorRT` - Local cross-encoder run directly on an NVIDIA GPU with TensorRT, in strict fp32. There is no CPU path and no fallback: a server that cannot start the engine refuses to start and says why
  - `HTTP` - Any server exposing a `/v1/rerank`-compatible endpoint (Jina, Cohere, vLLM, llama.cpp, Infinity, etc.)
- **Note**: Matched case-insensitively. Any other value (including the removed `FastEmbed`) stops startup with an error naming the setting; an empty value keeps the default
- **Example**: `RERANKING_PROVIDER=HTTP`

#### `RERANKING_MODEL`
- **Default**: `Xenova/ms-marco-MiniLM-L-12-v2`
- **Description**: Re-ranking model identifier
- **Purpose**: Optimized for search result re-ranking
- **Note**: For `TensorRT`, a Hugging Face repository id (`owner/name`) holding `onnx/model.onnx` and `tokenizer.json` of a cross-encoder with one logit per pair, or two (not relevant, relevant: the second is the score); any reranker of the [supported models](gpu-models.md#supported-models) is fetched at a pinned revision, any other at `main` with a warning at every start. The score is on the scale of the model, so only the order of the results is meant to be compared. The tokenizer can be of any family: the pad token (`[PAD]` or `<pad>`), the special tokens of a pair and the inputs the model takes are read from the model, so `BAAI/bge-reranker-base` (XLM-RoBERTa) works as well as the BERT default; see [GPU models](gpu-models.md#other-models). For HTTP provider, set to the model name your endpoint expects (e.g., `jina-reranker-v2-base-multilingual`)
- **Example**: `RERANKING_MODEL=Xenova/ms-marco-MiniLM-L-12-v2`

#### `RERANKING_WORKERS`
- **Default**: `1`
- **Values**: Positive integers
- **Description**: Maximum reranking jobs running concurrently on one local adapter. Each worker owns one TensorRT execution context and CUDA stream on the shared engine
- **Note**: Only used when `RERANKING_PROVIDER=TensorRT`; does not limit HTTP requests. The embedder and one reranker worker together cost about 1.3 GiB of GPU memory per server process with the default largest batches (one shared CUDA context) and every further worker about 0.56 GiB more, because an execution context reserves memory for the largest shape in the engine profile, which `RERANKING_MAX_BATCH` sets (see [GPU models](gpu-models.md#gpu-memory))
- **Example**: `RERANKING_WORKERS=2`

The worker limit bounds active jobs, not the waiting queue. Cancelling a request cannot stop
inference already running in a thread; that worker stays occupied until inference finishes.
Restart the service after changing it. Each server process has its own adapter, engine and limits,
so several server processes on one GPU multiply the memory use. HTTP reranking already uses
asynchronous requests. Its processing capacity and rate limits are controlled by the remote
service, not this local setting.

#### `RERANKING_MAX_BATCH`
- **Default**: not set, which follows [`DENSE_SEARCH_CANDIDATES`](#dense_search_candidates) (`20`)
- **Values**: Positive integers; a blank value means not set
- **Description**: The largest batch of (query, memory) pairs the reranker engine is built for. An execution context reserves GPU memory for the largest shape in the engine, so this is the main lever on the GPU memory of the reranker
- **Note**: Only used when `RERANKING_PROVIDER=TensorRT`. Unset, it equals the candidate count, so a search is scored in one pass and raising `DENSE_SEARCH_CANDIDATES` never splits it into several. Below the candidate count every search takes several passes and gets slower; above it nothing is gained and GPU memory is spent. More pairs than the largest batch are scored in chunks of this size. The sequence length stays at 512 tokens. The value is part of the engine fingerprint: changing it (or the candidate count, when it follows it) builds a new engine once (about 6 to 8 seconds). See [Choosing the batch sizes](../README.md#choosing-the-batch-sizes)
- **Example**: `RERANKING_MAX_BATCH=32`

#### `RERANKING_TF32`
- **Default**: `false`
- **Values**: `true`, `false`
- **Description**: Let the engine build use TF32 tensor-core math. TF32 keeps the 8-bit exponent of fp32 but only 10 mantissa bits in the multiplications, which is faster on recent NVIDIA GPUs and no longer bit-exact fp32
- **Note**: Only used when `RERANKING_PROVIDER=TensorRT`. The default builds a strict fp32 engine (the TensorRT TF32 flag is cleared explicitly). fp16 and bf16 are not supported at all. Changing the value changes the engine fingerprint and rebuilds the engine on the next start
- **Example**: `RERANKING_TF32=true`

#### `RERANKING_MODEL_DIR`
- **Default**: `models/reranker` in the platform user data directory (e.g., `~/.local/share/aximem/models/reranker`)
- **Description**: Where the TensorRT reranker keeps the model files (`onnx/model.onnx`, `tokenizer.json`) and a `manifest.json` with their SHA-256
- **Note**: Only used when `RERANKING_PROVIDER=TensorRT`. Files already present are never downloaded, so an offline host can be seeded by copying the directory (see [Model files and offline hosts](gpu-models.md#model-files-and-offline-hosts)). A file that no longer matches its recorded SHA-256 stops startup
- **Example**: `RERANKING_MODEL_DIR=/var/lib/aximem/models/reranker`

#### `RERANKING_ENGINE_CACHE_DIR`
- **Default**: `models/tensorrt` in the platform user data directory (e.g., `~/.local/share/aximem/models/tensorrt`)
- **Description**: Where built TensorRT engines are cached, one directory per fingerprint
- **Note**: Only used when `RERANKING_PROVIDER=TensorRT`. The fingerprint covers the model SHA-256 (and that of its external data file), TensorRT version, GPU name, compute capability, driver major version, `RERANKING_TF32` and the optimization profile (batch 1 to the largest batch, `RERANKING_MAX_BATCH`, sequence 2 to 512); a change in any of them rebuilds the engine, and directories of other fingerprints are removed and logged. See [GPU models](gpu-models.md#engine-cache)
- **Example**: `RERANKING_ENGINE_CACHE_DIR=/var/lib/aximem/models/tensorrt`

#### `RERANKING_URL`
- **Default**: (empty string)
- **Description**: HTTP endpoint URL for re-ranking requests
- **Note**: Only used when `RERANKING_PROVIDER=HTTP`, where it is required: Aximem refuses to start with `RERANKING_ENABLED=true` and an empty URL
- **Examples**:
  - Jina: `https://api.jina.ai/v1/rerank`
  - Cohere: `https://api.cohere.com/v2/rerank`
  - Local llama.cpp: `http://localhost:8012/v1/rerank`
  - Local vLLM: `http://localhost:8000/v1/rerank`
- **Example**: `RERANKING_URL=https://api.jina.ai/v1/rerank`

#### `RERANKING_API_KEY`
- **Default**: (empty string)
- **Description**: API key for authenticated re-ranking endpoints
- **Note**: Only used when `RERANKING_PROVIDER=HTTP`. Leave empty for local servers that don't require authentication
- **Security**: **Keep this secret** - never commit to version control
- **Example**: `RERANKING_API_KEY=your-api-key-here`

#### `RERANKING_TIMEOUT`
- **Default**: `60`
- **Values**: Positive number of seconds
- **Description**: How long an HTTP re-ranking request may take (connect, send, and wait for the response) before the search fails
- **Note**: Only used when `RERANKING_PROVIDER=HTTP`. Raise it for CPU-only rerank servers or services that load their model on first use, since each search scores up to `DENSE_SEARCH_CANDIDATES` documents in one request. Earlier versions allowed only 5 seconds and this was not configurable
- **Example**: `RERANKING_TIMEOUT=120`

#### `RERANKING_TOKENIZER`
- **Default**: blank
- **Values**: A tiktoken encoding name (`cl100k_base`), the path of a Hugging Face `tokenizer.json`, or blank
- **Description**: The tokenizer the server counts a memory with for the HTTP reranker, so that a memory the service's model would cut is refused instead of stored. Blank: no tokenizer, so no token limit for the reranker (only the character limits, or the embedder's limit)
- **Note**: Only used when `RERANKING_PROVIDER=HTTP`. A rerank service does not say which tokenizer its model uses: name the tokenizer file of that model (a BERT model adds 3 special tokens around a query and a document, an XLM-RoBERTa one 4). The start-up line `memory size limit: ...` says when the reranker has none. See [GPU models](gpu-models.md#remote-models-embedding_tokenizer-and-reranking_tokenizer)
- **Example**: `RERANKING_TOKENIZER=/opt/models/jina-reranker/tokenizer.json`

#### `RERANKING_WINDOW`
- **Default**: blank (512)
- **Values**: Integers from 8, or blank
- **Description**: The most tokens the HTTP reranker's model reads of a query and a memory together. A memory may have this many tokens minus `MEMORY_QUERY_RESERVED_TOKENS` minus the special tokens of a pair
- **Note**: Only used when `RERANKING_PROVIDER=HTTP` and `RERANKING_TOKENIZER` is set
- **Example**: `RERANKING_WINDOW=8192`

---

## Configuration Hierarchy

Settings are resolved in this order (highest priority first):

1. **Environment variables** (from `.env` file or system environment)
2. **Defaults** (from `app/config/settings.py`)

---

## Common Configuration Scenarios

### Local Development
```bash
# .env
AUTH_MODE=none
SERVER_HOST=127.0.0.1
SERVER_PORT=8020
QDRANT_URL=http://127.0.0.1:6333
LOG_LEVEL=DEBUG
LOG_FORMAT=console
```

### Production
```bash
# .env
AUTH_MODE=jwt
FASTMCP_SERVER_AUTH_JWT_JWKS_URI=https://auth.example.com/.well-known/jwks.json
FASTMCP_SERVER_AUTH_JWT_ISSUER=https://auth.example.com
FASTMCP_SERVER_AUTH_JWT_AUDIENCE=aximem
SERVER_PORT=8020
SERVER_HOST=127.0.0.1
QDRANT_URL=http://q1.internal:6333,http://q2.internal:6333,http://q3.internal:6333
QDRANT_API_KEY=<strong-random-value>
QDRANT_SHARD_NUMBER=3
QDRANT_REPLICATION_FACTOR=3
QDRANT_WRITE_CONSISTENCY_FACTOR=2
LOG_LEVEL=WARNING
LOG_FORMAT=json
```

### High-Volume / Large Context
```bash
# .env
MEMORY_TOKEN_BUDGET=16000
MEMORY_MAX_MEMORIES=50
DENSE_SEARCH_CANDIDATES=100
```

---

## Security Best Practices

1. **Always set a Qdrant API key in production**
   ```bash
   QDRANT_API_KEY=<use-a-long-random-value>
   ```
   The key is instance wide; do not share one Qdrant between trust domains.

2. **Use localhost binding for security**
   ```bash
   SERVER_HOST=127.0.0.1
   ```
   Binding another address requires an authentication mode other than `none`.

3. **Use structured logging in production**
   ```bash
   LOG_FORMAT=json
   LOG_LEVEL=WARNING
   ```

4. **Keep `.env` out of version control**
   - Already configured in `.gitignore`
   - Use `.env.example` as template

---

## Troubleshooting

### Qdrant Connection Issues
- The server refuses to start with `Error: Qdrant at <url> cannot be reached or did not report its version` when no node answers: check `QDRANT_URL` and that the node runs. Qdrant answers its version request without a key, so a wrong or missing API key is found by the first real request and ends the start (and `re-embed`, `backup`, `export` and the other operator commands) with `Error: Qdrant refused the request (HTTP 401): check QDRANT_API_KEY` (HTTP 403 the same). The checks `serve` makes before it binds anything (the scope ceiling parses, the embedder and the reranker build, Qdrant answers and holds the layout the settings describe) all end as one `Error: <cause>` line with exit code 1, never as a traceback. A node that does not answer while another one does is logged (`A Qdrant node did not answer; going on with the others`) and skipped, so a cluster that lost a node still starts; every node that answers must still be version 1.20.0 or later
- `The settings file <path> of an earlier version is not read any more, so its N setting(s) do not apply (...)` at start: `~/.config/forgetful/.env` or `docker/.env` exists and is no longer read; move the settings you still need into `~/.config/aximem/.env` (or the settings file of the working directory), under the names this version uses
- `Settings of an earlier version are ignored (...)` at start: the environment or a dotenv file still names a setting of the SQL store, the OAuth providers, `DEFAULT_USER_*`, the FastEmbed and ONNX providers, a removed feature, or `FORGETFUL_SCOPES`, `FORGETFUL_SERVER` or `FORGETFUL_TOKEN`. Aximem reads none of them; the warning names each one and what replaces it (an old `FORGETFUL_SCOPES` without `AXIMEM_SCOPES` stops the start instead, see above). Data held in a SQL database is not read or migrated
- `Qdrant <version> at <url> is too old: version 1.20.0 or later is required`: upgrade the node
- `Qdrant collection <name> does not match the settings`: the shard, replica or vector layout of the existing collection differs from `QDRANT_*` or `EMBEDDING_DIMENSIONS`; see above
- A `409` on an update means another writer changed the memory in the same moment, or that the replicas of a cluster kept holding different versions of it; read it again and repeat the change (a `409` that says the outcome cannot be told means the change may have been applied: read the memory before repeating it)

### Port Conflicts
- Change `SERVER_PORT` if the default conflicts
- Update MCP client configuration

### Embedder or Reranker Does Not Start
- The server refuses to start with `Error: the embedder cannot start: <cause>` when `EMBEDDING_PROVIDER=TensorRT` cannot run, and with `Error: the reranker cannot start: <cause>` when `RERANKING_PROVIDER=TensorRT` cannot: no NVIDIA GPU visible to CUDA, TensorRT or CUDA Python libraries missing, driver too old, model files unavailable, an engine build failure, or (embedder only) an `EMBEDDING_DIMENSIONS` that differs from the model's width
- The server refuses to start with `Error: the token counter cannot start: <cause>` when the tiktoken encoding is not in `TIKTOKEN_CACHE_DIR` and cannot be downloaded within `TIKTOKEN_LOAD_TIMEOUT_SECONDS` (the cause names the setting and the command that pre-loads the data once, see [Model files and offline hosts](gpu-models.md#pre-seeding-an-offline-host)); `aximem-admin memory`, `aximem-admin call` and `aximem-admin tools` (the in-process commands) print the same cause as `Error: the tiktoken encoding of the token counter cannot be loaded (...)`, without the prefix
- A start or a command ends with `Error: <service> ...` when a service other than Qdrant refuses it: the message names the service that was called (the embeddings gateway, the rerank service, the token introspection endpoint, Ollama, Google, OpenAI or Azure OpenAI) and the cause (a rejected key, a missing model, a refused connection), never the URL or the key; a failure of the web server's lifespan is reported the same way, with exit code 1 and no traceback
- There is no CPU fallback. Fix the host (see [GPU models](gpu-models.md)), or choose another `EMBEDDING_PROVIDER` and set `RERANKING_PROVIDER=HTTP` or `RERANKING_ENABLED=false`

### Search Performance
- Increase `DENSE_SEARCH_CANDIDATES` for better results
- Decrease for faster queries
- Adjust `MEMORY_TOKEN_BUDGET` based on your LLM's context window

### Debug Mode
```bash
LOG_LEVEL=DEBUG
```
� **Warning**: Very verbose output, use only for troubleshooting

---

## Additional Resources

- [README.md](../README.md) - Getting started guide
- [Connectivity Guide](connectivity_guide.md) - Connecting MCP clients
- [Search Documentation](search.md) - Search architecture details
- [Settings Source](../app/config/settings.py) - Default values and validation
