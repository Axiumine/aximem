# Aximem architecture

Reviewable, agent-authored overview, checked against source on 2026-10-08, with boundary changes checked on 2026-10-17
and the structure re-verified on 2026-10-19 against the `quality-gates` branch (`37ee70f`), then updated for the
removal of the graph REST view and subgraph traversal, of plans and tasks, of skills, of files, of documents and
code artifacts, of entities, of the activity bus and stream, and of the container deployment, and for tenants,
fail-closed authentication and projects reduced to a scope string, and for batched embedding with the optional
`gateway` embeddings provider, and for the direct TensorRT 11 reranker on the NVIDIA GPU (replacing the FastEmbed
cross-encoder), and for the in-process TensorRT embeddings provider that is now the default, and for the removal of
ONNX Runtime and the FastEmbed CPU embedder, and for Qdrant as the only store (SQLite, PostgreSQL, SQLAlchemy and
Alembic are gone; memory ids are UUIDs; tenants have no stored record), and for the rename of the product, package, CLI
and environment variables to Axmem, and for the rename of Axmem to Aximem (2026-12-05; names only, no structure changed), and for the documentation that positions Aximem as a standalone memory server (no
code changed), and for the review of authentication and the REST routes (token verifiers, scope checks on the REST routes,
the loopback guard, the refusal of an old `FORGETFUL_SCOPES`, an incomplete auth mode that refuses only `serve`), and for the review of the TensorRT and
provider errors (an unparsable tokenizer, the engine cache, an unavailable engine, the GPU probe, the width check of the remote providers, `BACKUP_DIR`), and for the review of the documentation (line anchors re-derived from the code, the link id with its tenant, the tiktoken pre-load), and for CI that runs only the static checks on hosted runners while the pre-push hook runs the GPU suites, and for the teardown of the TensorRT engines after a failure, and for the review of cluster-scale behaviour (complete scans, snapshot clean-up, the write-time embedder check, four nodes and a restore into another cluster), and for the security headers and the TLS option of the HTTP server, and for the server instructions of the MCP initialize answer, and for keyed living notes (both 2026-12-05), and for the token limit of a memory with the query cut report, for hybrid search (a keyword leg beside the dense leg) and for the largest batch of each TensorRT engine as a setting (`EMBEDDING_MAX_BATCH`, `RERANKING_MAX_BATCH`), and for the Prometheus metrics endpoint that is off by default (2026-12-07), and for the reranker that reads its pad token, its pair's special tokens and its inputs from the model, with a size check that counts the reranker's own tokens (2026-12-08), and for the size limit that follows each model's window, special tokens and prefix and counts a remote model with a tokenizer named for it (2026-12-11), on the local branch that was then called `axmem` and is now `main`.
This is a selective interpretation, not an exhaustive dependency inventory.
The component groupings below are inferred for readability; the described execution paths
and wiring were verified against source. Line numbers are inspection starting points and may drift.

Aximem provides persistent, semantically searchable memories and related knowledge through
MCP tools, HTTP endpoints, and two CLIs: `aximem`, the client, and `aximem-admin`, the operator's. Its intended boundary is
**routes → services → protocols → repositories/adapters**, as described in [AGENTS.md](AGENTS.md).
Protocols are Python contracts, not an extra runtime process: services call injected implementations.
Qdrant, provider clients, and the HTTP clients of remote providers normally stay behind those contracts.
Operational exceptions are called out below rather than hidden by the diagram.
The server runs natively (`uv run main.py`, see the README); the repository ships no container image or compose files.
Docker appears only as a test dependency (the real Qdrant nodes the suites run against).
Aximem is a standalone memory server: besides Qdrant it needs no other service. The remote embeddings providers, the
HTTP rerank provider and the `jwt` and `introspection` credential modes reach out only when selected. With
`AUTH_MODE=static`, the model files present and no `INFISICAL_*` setting, the server contacts nothing but Qdrant, which
[test_standalone_e2e.py](tests/e2e/test_standalone_e2e.py) proves with a connection guard.

## Component view

```mermaid
flowchart TD
    MCP["MCP: three meta-tools"] --> Registry["ToolRegistry"]
    Local["aximem-admin: local executor"] --> Registry
    Remote["aximem: remote executor"] --> MCP
    Registry --> ToolAdapters["Tool adapters: one module per domain, identity, models, results"]
    ToolAdapters --> Services["Domain services"]
    Headers["SecurityHeadersMiddleware: security headers on every answer, outermost"] --> Guard
    Guard["LoopbackGuardMiddleware: Host and Origin check, AUTH_MODE=none only"] --> HTTP
    HTTP["HTTP custom routes"] --> Access["rest_route: credential, the scope of the tool the route stands for, JSON body"]
    Access --> Services
    Server["AximemMCP: typed holder of services, registry, scope ceiling"]
    HTTP -->|reads services from| Server
    MCP -->|reads registry and scopes from| Server
    Server -->|holds| Services
    Services --> Contracts["Repository protocols"]
    Qdrant["Qdrant repository: memory repository composed of mixins"] -. implements .-> Contracts
    Qdrant --> Store["QdrantStore: the one holder of the connections; adds the tenant to every filter and write; wait=True and strong ordering"]
    Qdrant --> Schema["QdrantSchema: collections, payload indexes, generations, the live alias"]
    Store --> Pool["NodePool: failover between nodes, retry of ambiguous failures with the same claim token"]
    Schema --> Pool
    Pool --> QdrantDB["Qdrant 1.20 or newer: one node or a cluster"]
    Qdrant --> Providers["Embedding and rerank adapters"]
    Providers --> TensorRT["TensorRT embedder and reranker: fp32 engines on the NVIDIA GPU, one CUDA context, cached per fingerprint"]
    Lifespan["main.lifespan"] -->|calls| Bootstrap["bootstrap.build_runtime"]
    Lifespan -->|attaches runtime to| Server
    Bootstrap -->|constructs and injects| Services
    Bootstrap -->|registers implementations| Registry
    Bootstrap -->|builds the stack| Qdrant
    Metrics["Metrics contract: NO_METRICS until METRICS_ENABLED, then the Prometheus adapter, with a small HTTP server of its own"]
    Registry -->|tool calls| Metrics
    Access -->|REST calls| Metrics
    Services -->|queries cut| Metrics
    Qdrant -->|search steps, refusals, keyed saves| Metrics
    Providers -->|engine batches| Metrics
    Bootstrap -->|builds and hands out| Metrics
    Lifespan -->|serves, only a server| Metrics
```

Boxes combine multiple classes/files; unless a label names a module or package, they are not declared
packages or separate deployments.
Solid arrows show source-verified use or explicitly labelled startup wiring. Dotted arrows mean
structural implementation of a contract, not inheritance or a request passing through a protocol.
Only the memory repository uses the embedding/rerank branch; archive, backup and inspector adapters (see "Other domain
and operational components") use the same store and pool. Health/auth routes and operational
commands have additional paths omitted here; the diagram does not assert universal layering.

## Entry points and lifecycle

| Inspection point | Responsibility |
|---|---|
| [main.py:54](main.py#L54) | Server lifespan configures logging, calls `build_runtime`, attaches the model health probe (`engine_failures`), services, registry and scopes to the typed `AximemMCP` instance ([server_state.py](app/routes/server_state.py)), then disposes the runtime on normal shutdown. Logging is deferred to protect STDIO transport; `_serve` therefore runs the TensorRT warm-up inside `logging_while_starting` ([logging_config.py](app/config/logging_config.py)), which sends log records to stderr for that time, so the engine build and the cause of a refusal are visible before the lifespan configures logging. A failure of `build_runtime` that an operator can fix (`operator_failure` knows it) is not left to uvicorn's traceback: the lifespan records the cause (`_startup_refusal`) and raises `StartupRefusedError`, `_serve` prints `Error: <cause>` and returns 1, and `_refusals_without_traceback` keeps uvicorn from logging the stack of that one exception (a bug keeps its traceback); this covers the race in which Qdrant or a provider fails between `check_runtime_start` and the lifespan. |
| [main.py:114](main.py#L114), [main.py:135](main.py#L135), [main.py:522](main.py#L522) | Build the authentication provider when the module is imported, which every `aximem-admin` command does (`_auth_provider_or_refusal`: a mode whose settings are incomplete, or that FastMCP's own constructor refuses, yields no provider and keeps the refusal as an `AuthConfigError`, so `backup`, `export`, `re-embed` and the tool commands do not die in a traceback), and construct the typed FastMCP subclass with it; `_serve` first asks `ensure_startup_allowed` ([auth.py:176](app/config/auth.py#L176)), reports the kept refusal of the provider and asks `ensure_no_axmem_variables` (any `AXMEM_*` variable of the old product name) and `ensure_legacy_scopes_replaced`, and exits with code 1 and `Error: <cause>` when any of them refuses the configuration (see "MCP, HTTP, and identity"), then loads the token counter (`_start_refusal` calls `load_token_counter` ([bootstrap.py](app/bootstrap.py)), which runs `preload_token_counter` of [token_counter.py](app/utils/token_counter.py): the tiktoken encoding is read from `TIKTOKEN_CACHE_DIR` or downloaded in a daemon thread that `TIKTOKEN_LOAD_TIMEOUT_SECONDS` bounds, so a host that drops packets is refused at start-up instead of stalling the first query) and builds the embeddings adapter of any provider (`get_embedding_adapter`) and the reranker (`get_reranker_adapter`), exits with code 1 and `Error: the token counter cannot start: <cause>` (one line that names `TIKTOKEN_CACHE_DIR` and the pre-load command), `Error: the embedder cannot start: <cause>` or `Error: the reranker cannot start: <cause>` when one cannot be built (a TensorRT engine that cannot run: no GPU, missing libraries, driver, model, build failure or an embedding width that is not `EMBEDDING_DIMENSIONS`, see "Contracts, storage, and implementation variants"; a provider without its key or URL; a provider package that is not installed), and then runs `check_runtime_start` ([bootstrap.py:230](app/bootstrap.py#L230)) for what the lifespan would otherwise refuse inside the web server as a traceback (the scope ceiling parses; Qdrant answers, accepts the API key and holds the layout the settings describe) and prints `Error: <cause>` with exit code 1. `operator_failure` ([bootstrap.py:198](app/bootstrap.py#L198)) turns the failures an operator can fix (a model or provider that cannot start, Qdrant down or refusing the key or the layout, a failed HTTP call or SDK error named for the service that was called (Qdrant, the embeddings gateway, the rerank service, the token introspection endpoint, Ollama, Google, OpenAI or Azure OpenAI: `describe_service_failure` in [service_failures.py](app/repositories/service_failures.py) tells them apart by the settings and never echoes a URL or a key), a file that cannot be read or written, a bad value or JSON file, a package that is not installed) into that one line, and returns nothing for a bug, which keeps its traceback; `_run_reembed` uses it too. Only then does it run the app over STDIO or HTTP. Both HTTP branches run the app under Uvicorn directly, with one set of options, so lifespan teardown (`dispose_runtime`) completes before a shutdown signal is re-raised and a stream held open cannot delay it past `timeout_graceful_shutdown`; both branches build the app with the Starlette middleware of `_http_middleware` ([main.py:370](main.py#L370)): the security headers (always, outermost, see "Credential-free HTTP"), then the loopback guard when `AUTH_MODE=none`, then CORS when it is enabled (`Access-Control-Allow-Credentials` is sent only for `CORS_ALLOW_CREDENTIALS=true`, which the settings refuse together with `*` in `CORS_ORIGINS`), then the body limit ([body_limit.py](app/middleware/body_limit.py): `413` above `REQUEST_BODY_MAX_BYTES`, by `Content-Length` or by counting a chunked body; the route then reads a disconnect, which `DELETE`, the one route with an optional body, answers with `400` instead of taking it for an empty body, so nothing is marked obsolete). |
| [main.py:655](main.py#L655) | Console entry point `cli` of `aximem-admin` (also `uv run main.py`): a known subcommand of the operator tree (`serve`, `re-embed`, `backup`, `restore`, `export`, `import`, `qdrant-check`, and the in-process `tools`, `call`, `memory`) goes to `admin.dispatch` ([admin.py](app/routes/cli/admin.py)); any other argv falls through to the permanent legacy launcher (`--transport`, `--re-embed`, ...), which rejects the re-embed-only flags when `--re-embed` is absent. |
| [client.py](app/routes/cli/client.py) | Console entry point of `aximem` (not `main.py`): the client tree (`tools`, `call`, `memory`, `auth`, `--version`) with `RemoteExecutor` only. With neither `--server` nor `AXIMEM_SERVER` it ends with exit code 1 and one line that names `aximem auth login --server URL`; an operator verb, `--transport` or `--re-embed` ends with exit code 2 and `moved to aximem-admin <verb>`; there is no `--local`. The import-linter contract `cli-client` keeps `app.bootstrap`, `app.routes.cli.local_executor`, `app.routes.cli.operator_commands`, `app.routes.cli.admin`, `app.repositories` and `qdrant_client` out of its imports (and a test checks that importing it loads `main` neither), so the client has no code path to Qdrant ([Security: Two CLIs](docs/security.md#two-clis)). |
| [bootstrap.py:302](app/bootstrap.py#L302) | Composition root: load the token counter in a worker thread (`load_token_counter`, for the in-process commands that did not go through `_serve`), refuse any `AXMEM_*` variable of the old product name, which is not read (`ensure_no_axmem_variables`), and an old `FORGETFUL_SCOPES` that `AXIMEM_SCOPES` does not replace (`ensure_legacy_scopes_replaced`, which would otherwise leave the ceiling at `*`) and warn about the other settings of earlier versions that are ignored now (`warn_about_legacy_settings`, [legacy_settings.py](app/config/legacy_settings.py): exact names, matched without regard to case, of the SQL store, the OAuth providers, `DEFAULT_USER_*`, the FastEmbed and ONNX settings, removed feature caps and the three `FORGETFUL_` variables (`FORGETFUL_SCOPES`, `FORGETFUL_SERVER`, `FORGETFUL_TOKEN`) in the environment or a dotenv file, with what replaces each; `warn_about_old_config_files` adds the settings file of the old configuration directory and `docker/.env`, which are not read any more, naming the settings they hold (never a value) and the files that are read now; `build_runtime` is what the server lifespan and the in-process tool commands call, so `backup`, `restore`, `export`, `import`, `qdrant-check`, `re-embed` and the remote tool commands, which do not use the ceiling, do not check it), choose providers, connect to Qdrant and make the collections exist (`QdrantSchema.ensure` checks the server version of every node that answers, logs and skips a node that does not while another one does, and refuses a layout that differs from the settings), construct the repository, read its `MemorySizeLimit` (which tokenizers the server holds, known only now) and log it in one line, construct the services, the tool registry (whose `create_memory` and `update_memory` descriptions tell that limit) and the server instructions built from it (`Runtime.size_limit` and `Runtime.instructions`), and instance scope ceiling, and log what the TensorRT models did at start-up together with the GPU memory they hold and the one CUDA context they share (`log_tensorrt_models`). The `Runtime` it returns also carries the adapters, and `engine_failures` ([bootstrap.py:251](app/bootstrap.py#L251)) asks each local one whether its engine has met a CUDA error it cannot recover from (the `/health` route reports it). |
| [bootstrap.py:266](app/bootstrap.py#L266) | `Services` and `Runtime` (the services, the registry and the `QdrantStack` to close) collect the instances for front doors. This is explicit constructor injection, not a DI container. |
| [parser.py:299](app/routes/cli/parser.py#L299) | Builds the two argparse trees from shared pieces (`build_client_parser`, `build_admin_parser`) and runs the tool commands on the executor each entry passes in: the operator tree (`serve`, `re-embed`, tool discovery/calls and memory verbs that always run in process, and the operator commands) and the client tree (tool discovery/calls, memory verbs and the `auth login` / `auth status` commands, which go to a server). Memory verbs take a `-p/--project` scope string, no project resolver, UUID memory ids. The operator commands `backup`, `restore`, `export`, `import` and `qdrant-check` ([operator_commands.py](app/routes/cli/operator_commands.py)), which talk to Qdrant directly and end a failure an operator can fix as `Error: <cause>` with exit code 1 (`_with_service` asks `operator_failure`); `restore` reads the manifest as untrusted input (a manifest that is not JSON, is nested too deeply or is not UTF-8 is one `Error:` line) and refuses a file outside the set or a collection that is not this deployment's before it uploads anything, and `export` writes through a descriptor it created itself (`open_new_private_text_file`), so a link planted at the `.partial` name is not followed. `backup` and `export` first ask `require_links_whole` (`_with_service(links_whole=True)`) and refuse while the links of an unfinished `re-embed` wait in their staging collection; `import` gets the same refusal from `ensure()`. |

The bootstrap factories build one `QdrantStack` ([create_qdrant_stack:52](app/bootstrap.py#L52): pool, store and schema)
and the memory repository on it, passing embedding and rerank adapters. There is nothing to select: no other store exists.
Settings live in [settings.py:95](app/config/settings.py#L95); [canonical_choice:71](app/config/settings.py#L71) resolves provider,
log-format and log-level choices case-insensitively and raises on a typo instead of silently selecting a default.
[load_settings:433](app/config/settings.py#L433) builds them when the module is imported, which every command does: a value
that does not validate, a settings file that cannot be read or is not UTF-8 ends the process with `Error: <one line naming
the setting>` and exit code 1 instead of a traceback, and never repeats a configured value.

The [local executor:22](app/routes/cli/local_executor.py#L22) builds the same runtime, supplies a
CLI context, checks the instance's permitted tools, and executes the registry in process; only `aximem-admin` uses it.
The [remote executor:106](app/routes/cli/remote_executor.py#L106) calls the server's three meta-tools
through an MCP client; it does not build a second local Qdrant stack, and it is the only executor of `aximem`.
Both conform to [ToolExecutor:14](app/protocols/executor.py#L14).

**Secrets from Infisical (optional).** [`load_secrets`](app/bootstrap.py) runs before anything reads a credential: first in
`_serve` (which then builds the auth provider again, since the one of the import did not have the secrets), in `_run_reembed`,
in `build_runtime` and in the operator commands. With no `INFISICAL_*` setting it does nothing. Otherwise the adapter
[infisical_secrets.py](app/repositories/infisical_secrets.py) reads the folder in a thread bounded by
`INFISICAL_TIMEOUT_SECONDS`, and `apply_secrets` ([settings.py](app/config/settings.py)) writes the names of `SECRET_SETTINGS`
into the shared `settings` object through their validators: Infisical wins over every local source. A failure is a
`SecretsUnavailableError`, one `Error:` line; Infisical is asked once per process.

## MCP, HTTP, and identity

The active MCP surface is registered by [meta_tools.py:355](app/routes/mcp/meta_tools.py#L355):

1. `discover_aximem_tools` lists permitted tool metadata, optionally by category.
2. `how_to_use_aximem_tool` returns detailed metadata for a permitted tool.
3. `execute_aximem_tool` rejects argument names that are not identifiers
   ([line 313](app/routes/mcp/meta_tools.py#L313)), checks the name/permissions
   ([line 322](app/routes/mcp/meta_tools.py#L322)), injects context, and dispatches it.

The server also sends instructions ([instructions.py](app/routes/mcp/instructions.py), `server_instructions(size_limit)`) with its MCP
`initialize` answer, and it tells a client's model how to query (a short phrase, the reason in `query_context`, the project,
`query_cut` when the query was cut) and how to save (one concept per memory, within the token limit the server enforces, split and
`link_memories` otherwise, a `key` for a living note), in the names of the meta-tools and of the memory tools behind them. The size
limit depends on which tokenizers the server holds locally, which is known only once the models have loaded, so the text is not
fixed at import: `build_runtime` builds it (and the descriptions of `create_memory` and `update_memory`, through the one wording of
[size_limit_text.py](app/routes/mcp/size_limit_text.py)) from the repository's `MemorySizeLimit` after the models and the repository
exist and logs the one `memory size limit: ...` line, and `main.lifespan` sets it on the server (`mcp.instructions`, a setter of
FastMCP that a session reads when it starts, which is after the lifespan has run). A test
([test_server_instructions.py](tests/integration/test_server_instructions.py)) checks that every name in it is registered or is a
field of the query answer, and that its limit and its advice are the ones the tool descriptions give, for every model setup;
[test_memory_size_limit_advertised.py](tests/integration/test_memory_size_limit_advertised.py) checks, with the real composition
root and lifespan, that a memory of exactly the advertised size is stored and one token more is refused.

Failures leave the meta-tools through [tool_errors.py:34](app/routes/mcp/tool_errors.py#L34): domain and
argument errors keep their authored message, while Qdrant and other unexpected errors are logged
server-side and reach the client only as a short generic sentence. The `linking` category of
`discover_aximem_tools` is a tag filter across the memory link tools.
Caller-supplied names are logged with `%r` and quoted with `!r` inside `ToolError` text (FastMCP 3.4
logs a failed tool call as `Error calling tool '<name>'`: a `ToolError` without a traceback and
without its text, any other exception with its traceback); argument names are screened first
because CPython copies an unknown keyword verbatim into the `TypeError` that the logs and
traceback would carry.

The full operation set is dynamic: scopes affect what a caller sees.
[tool_metadata_registry.py:788](app/routes/mcp/tool_metadata_registry.py#L788) constructs adapter
callables and registers metadata/implementations together. Despite its filename, this is a module
of registration helpers, not a second `ToolMetadataRegistry` class.
[ToolRegistry.execute:187](app/routes/mcp/tool_registry.py#L187) looks up and awaits the callable.
The adapters live in [app/routes/mcp/adapters](app/routes/mcp/adapters) (memory only; the project and user
adapters are gone), with argument coercion shared in
[arguments.py](app/routes/mcp/adapters/arguments.py);
[tool_adapters.py](app/routes/mcp/tool_adapters.py) only re-exports them so the metadata registry
and the tests keep one import path.
[MemoryToolAdapters.create_memory:64](app/routes/mcp/adapters/memory.py#L64) illustrates identity
resolution, argument conversion, model construction, service delegation, and response formatting.
`main.py` mounts only `meta_tools` ([line 156](main.py#L156)); there are no per-category MCP tool
modules (the seven unmounted `*_tools.py` modules were removed), so every operation is reachable
only through the registry and these three meta-tools.

HTTP endpoints are FastMCP custom routes accepting Starlette requests, rather than a separate
FastAPI application despite the opening docstring in `main.py`.
The services, registry and scope ceiling that the lifespan attaches are declared once on
[AximemMCP:31](app/routes/server_state.py#L31), a `FastMCP` subclass; routes, middleware and
`register(mcp)` take that type, and [server_of:45](app/routes/server_state.py#L45) narrows an MCP
request context to it (the in-process CLI passes a duck-typed shim carrying only the attributes adapters read).
[main.py:152](main.py#L152) mounts health, auth info, and the memory routes.
The root service-info route starts at
[main.py:138](main.py#L138). Route modules share small helpers so bad client input answers
4xx instead of 500: [request_utils.py](app/routes/api/request_utils.py) (`read_json_object`, `path_id`,
`handle_request_errors`, which also answers a `ConflictError` as 409, and `require_json_content_type`, a 415 for a body that is not declared as JSON),
[query_params.py](app/routes/api/query_params.py) (strict integer and
ISO 8601 query parsing) and [validation.py](app/routes/api/validation.py) (`validation_error_response`
renders pydantic errors as a safe 400). Every memory route is registered through `rest_route`
([access.py:71](app/routes/api/access.py#L71)), which is the REST counterpart of the meta-tool scope check: see
"Authentication fails closed" and "Tenants". Examples:

| Surface | Source and path |
|---|---|
| Health / auth discovery | [health.py:24](app/routes/api/health.py#L24) `/health` (`503` while the services are not attached and again once a TensorRT engine is unusable after a CUDA error, so that a probe restarts the server); [auth.py:27](app/routes/api/auth.py#L27) `/api/v1/auth/info` reports whether a credential is required and which mode. |
| Memory operations | [memories.py:171](app/routes/api/memories.py#L171) validates a create request and calls `MemoryService` directly with the tenant that `rest_route` resolved; the other memory routes follow this broad shape. |
| Route to tool | [ROUTE_TOOLS](app/routes/api/access.py#L36) maps each (method, path) to the registry tool it stands for (`POST /api/v1/memories` is `create_memory`, `POST /api/v1/memories/search` is `query_memory`); `rest_route` looks the tool up when the route is registered, so a route without an entry fails at start-up. |

**Authentication fails closed.** `AUTH_MODE` has no default and names the credential mode
([build_auth_provider:137](app/config/auth.py#L137)): `jwt` (JWT verification), `introspection` (RFC 7662
introspection) or `static` ([StaticTokenVerifier](app/middleware/static_token.py#L22), one token per tenant,
configured only as SHA-256 hashes and compared in constant time), or `none` (no provider, one local tenant).
The GitHub and Google OAuth providers and the CLI browser login are gone. The `jwt` and `introspection` providers are not
FastMCP's own classes but two thin subclasses in [token_verifiers.py](app/middleware/token_verifiers.py) that close
what FastMCP leaves optional: `ExpiringJWTVerifier` ([line 29](app/middleware/token_verifiers.py#L29)) refuses a token without
`exp`, and `_build_jwt` refuses to build without an issuer and an audience; `AudienceIntrospectionVerifier`
([line 52](app/middleware/token_verifiers.py#L52)) checks the `aud` of the introspection answer against
`FASTMCP_SERVER_AUTH_INTROSPECTION_AUDIENCE` when it is set. Neither mode checks `nbf`, and introspection never checks the
issuer. `/api/v1/auth/info` names the mode by the provider's class name, so a new verifier class has to be added to its map.
[ensure_startup_allowed:176](app/config/auth.py#L176) runs first in `_serve` and refuses to start when `AUTH_MODE`
is unset, when a credential mode is asked to run on STDIO (which carries no bearer token), and when `none` is asked
to serve HTTP on anything but a loopback literal (an address of `127.0.0.0/8`, or `::1`; hostnames do not count). A request-level
backstop in the identity code raises when no provider is attached and the mode is not `none`. The same backstop is what
keeps a mode that could not build its provider from serving open: `main` builds the provider on import, so that
mode (`jwt` without an issuer and an audience, `static` without hashes, `introspection` without its endpoint) is caught
as an `AuthConfigError` and kept, `_serve` reports it as `Error: <cause>` with exit code 1, and every other command runs.

**Tenants.** A request acts as one tenant, a string. MCP identity comes from the validated token claims, or from
`DEFAULT_TENANT` when `AUTH_MODE=none` ([get_tenant_from_auth:195](app/middleware/auth.py#L195)); HTTP identity has
its own bearer-token verification/cache path ([_verify_bearer_token](app/middleware/auth.py),
[get_identity_from_request:278](app/middleware/auth.py#L278)) that answers a `RequestIdentity` (the tenant and the Aximem
scopes of the token), whose cache entries never outlive the token's own expiry and keep the scopes. The REST `TokenCache` is
attached by the lifespan for every mode but `introspection`, whose verifier already caches its answers for MCP and REST alike;
a second cache on top would add its TTL to the first. [tenant_from_claims](app/middleware/auth.py) reads the tenant from the claim `tenant_id`, else
`tenant`, else `sub`; a blank claim falls through to the next, and a claim of another type or over 255 characters
is refused. A tenant has no stored record: [Tenant](app/models/tenant_models.py) is its name, and its id is the UUIDv5 of the
name under a fixed namespace, so the same name is the same tenant on every instance. Services receive that id and every
repository query filters on it. A Qdrant API key is instance wide and admits every tenant, so isolation is this service's
job: [store.py](app/repositories/qdrant/store.py) builds every filter in one function (`scoped`) and adds the tenant to it,
[test_tenant_chokepoint.py](tests/integration/test_tenant_chokepoint.py) proves that no repository method skips it, and a
memory that belongs to another tenant is indistinguishable from a missing one on every path.
[effective_permitted_tools:164](app/routes/mcp/scope_resolver.py#L164) intersects token permissions with
the instance ceiling, for the MCP meta-tools (`get_effective_scopes`) and for the REST routes alike. Token scopes come from the
`scope`/`scp` claim ([token_scopes_from_claims:264](app/routes/mcp/scope_resolver.py#L264)); unrecognised scopes are
ignored, and a claim with scopes but none recognised permits nothing. Its empty-ceiling fallback
permits all registered tools; do not interpret an empty ceiling as deny-all. The REST routes inherit the same check because
`rest_route` ([authorize_request:49](app/routes/api/access.py#L49)) runs it before the handler: 401 for a missing or invalid credential,
403 when the tool the route stands for is not permitted, 415 for a body that is not JSON. The routes are enumerated by an
end-to-end test ([test_rest_scopes_e2e.py](tests/e2e/test_rest_scopes_e2e.py)) that fails for any route which is neither in `ROUTE_TOOLS`
nor public (`/`, `/health`, `/api/v1/auth/info`), so a new route cannot silently skip the check.

**Credential-free HTTP.** `AUTH_MODE=none` is accepted on a loopback bind only, and the bind is its only protection, which a
web page on the same machine can still reach (DNS rebinding, or a no-cors cross-origin POST).
[LoopbackGuardMiddleware](app/middleware/loopback_guard.py#L100) is therefore installed by `_http_middleware` for that mode only,
outside CORS and in front of every route including `/mcp`: a `Host` that is neither a loopback name nor listed in
`AXIMEM_ALLOWED_HOSTS` is answered 421, an `Origin` that is neither loopback nor named in `CORS_ORIGINS` (counted only with `CORS_ENABLED`) is answered 403 (the MCP SDK has
a check of this kind that FastMCP does not pass to its HTTP transport). The credential modes need none, since a page cannot attach
a bearer token. This overview is not a security audit.

**Transport security.** [SecurityHeadersMiddleware](app/middleware/security_headers.py) is the first, so the outermost, entry of
`_http_middleware` in every mode: a plain ASGI middleware that fills `nosniff`, `X-Frame-Options`, `Referrer-Policy`,
`Content-Security-Policy`, `Cache-Control: no-store` and (not with `CORS_ENABLED`) `Cross-Origin-Resource-Policy` into the response start
and never overwrites a header the application set, so the refusals of the layers inside it carry them too and the MCP event stream keeps
its own `Cache-Control` and is not buffered. An unhandled exception is answered by Starlette outside every middleware and has none.
TLS is opt-in ([app/config/tls.py](app/config/tls.py)): `SERVER_SSL_CERTFILE` and `SERVER_SSL_KEYFILE` (both or neither) make `_run_server` pass
`uvicorn_tls_options()` (TLS 1.2 or later, ECDHE with AES-GCM or ChaCha20 for 1.2) to uvicorn and add `Strict-Transport-Security` to the
headers except to a loopback `Host`; `_configuration_refusal` calls `ensure_tls_usable` first, so one file, a password alone or a pair that cannot be loaded
ends the start with `Error:` and exit code 1 instead of serving plain HTTP, and `_serve` logs `plaintext_exposure_warning` when plain HTTP is served beyond
loopback. Without the settings nothing changes: plain HTTP, as before.

## Memory write, retrieval, and linking

**Create:** route/tool adapter → `MemoryService.create_memory` → repository → embedding provider
and Qdrant. [memory_service.py](app/services/memory_service.py) applies provenance
defaults, persists the memory, then optionally finds similar memories and creates links in a batch.
The repository first checks the size of the memory (`_ensure_fits`: each model the server holds the tokenizer of counts the one text it really reads, with its own tokenizer, against what it leaves (`size_views`): the embedder counts `build_embedding_text`, through the `TextWindow` protocol (`count_tokens`, `text_special_tokens` and `profile`, whose `window` and `document_prefix` it reads; the TensorRT embedder implements it, and so does `RemoteTextWindow` for a remote embedder, see below), against its profile's window minus its special tokens minus the tokens of its document prefix (`text_room`: 510 for bge-small, 508 for e5, 254 for MiniLM-L6, 2042 for nomic read up to 2048), and the reranker counts `build_memory_text`, through the `PairWindow` protocol (`count_tokens`, `pair_special_tokens` and `window`; the TensorRT reranker implements it, and so does `RemotePairWindow`), against `memory_token_limit` = its window - `MEMORY_QUERY_RESERVED_TOKENS` - the special tokens of that model's pair (444 for XLM-RoBERTa, 445 for BERT; a reranker has no prefix); a limit under one token is a `ValueError` that refuses the start; a model with no tokenizer here (a remote one with none named, or a reranker that is off) has no view; it refuses a memory over any of the limits, naming the view that is furthest over and the model that counted, with `MemoryTooLongError`, a `ValueError` that MCP shows as written and `handle_request_errors` answers as 400; an edit that leaves the text alone is not checked; `size_limit()` builds the `MemorySizeLimit` that the instructions, the descriptions and the start-up log read from those very views: the told number is the smaller one, and the remote model with no tokenizer is named in `uncounted` for the start-up line), then builds the embedding text, generates a time-ordered UUID (UUIDv7) and inserts one point with `insert_only`,
so a repeated request after a timeout cannot overwrite what the first stored
([memory_writes.py](app/repositories/qdrant/memory_writes.py)). A memory is one point in `<prefix>_memories`: the vector is
its embedding and the payload holds every other field; a link is a point of its own in `<prefix>_links` whose id is the UUIDv5
of the tenant id and the two memory ids, the two sorted so that either order gives the same id (`link_id`, [payloads.py](app/repositories/qdrant/payloads.py)); the same two memories linked by two tenants are two points.
Memory creation and subsequent automatic linking are separate repository calls, not one service-wide transaction.

**Keyed living notes.** `create_memory` takes an optional `key` (a payload field with a keyword index; the scope of a key is the
tenant, the project and the key). Qdrant has no unique constraint, so the rule "one live memory per key" is kept after the insert
by `_settle_key` ([memory_writes.py](app/repositories/qdrant/memory_writes.py)), which every keyed save runs: it reads all the
live memories of the key completely (`QdrantStore.iterate` with `quorum`), puts them in id order (UUIDv7 ids, time-ordered), and
marks each one but the last obsolete, superseded by the next one, with the ordinary `mark_obsolete` (a conditional write with
claim-token read-back; a memory another settler marked first is skipped). The saved memory is in the list, so a save that a
concurrent save with a greater id overtook retires itself and comes back obsolete. When all saves have settled one memory of the
key is live and none is lost; the failure windows (a writer that dies before it settles, a settle that ends in `ConflictError`,
`unobsolete_memory` of an old version) are listed in [tool_reference.md](docs/tool_reference.md#living-notes-key).
No pointer point and no collection are involved, so backup, export, import and re-embed carry a key as a field of the memory
(`payload_of`). `MemoryService.get_memory_detail` adds the versions of the key (`QdrantMemoryReadMixin.key_history`, the 50 newest)
to `get_memory`, and the service leaves a save that was already replaced out of the automatic linking.

**Edits are conditional writes.** Qdrant has no transactions, so an update, an obsolete mark or a restore carries the version the
writer read: `upsert` with `update_mode=update_only` and an `update_filter` on the version, or `set_payload` with a filter selector
(`HasId`, version, `is_obsolete`). Every write waits (`wait=True`) and uses strong ordering, in the one method `QdrantStore._write`
([store.py](app/repositories/qdrant/store.py)); the response of a conditional write does not say whether it applied, so the writer
reads the point back (from a majority of the replicas, awaited like any read that answers for one point, see below) and looks for the claim
token (`op_token`) it wrote, in the point's token and in its `op_history` of the 16 earlier tokens (`QdrantStore.landed`, `write_landed`), so a
write that landed and was then overtaken still counts as applied and is not replayed over the newer state; when more writes than that landed,
or when the replicas never agree about the point so that it cannot be read back, `OutcomeUnknownError` (a `ConflictError`, HTTP 409) says the
outcome cannot be told. A lost race starts again from the new state, at most `MAX_CAS_ATTEMPTS` times, then raises
`ConflictError` (HTTP 409) and changes nothing. An ambiguous failure (timeout, reset, 5xx) repeats the very same request on the next
node, never a new claim. The reads that decide a write or copy data away (the memory an edit works on, the existence checks of links
and superseding memories, `get_memory_by_id`, export, import and the re-embedding scans) also use quorum consistency. A quorum read
returns a point only while the replicas it asks hold the same version of it, so the reads that answer for one memory (`QdrantStore.get_agreed`)
look again, a few times, for a point that a plain read finds and the quorum read does not (asking only for the ids still missing), and fail with
`ConflictError` when the replicas never agree (`handle_request_errors` answers a `ConflictError` from any REST route as 409, and MCP shows its message).
The scans never ask a quorum for a page of content, because a point being rewritten drops out of such an answer (measured: about one memory in three rounds
beside eight writers on three nodes): `QdrantStore.page` lists the ids of a page with a plain id-only read, which never omits a point, and fetches the
listed points with `get_agreed`; `iterate`, the re-embedding scans and `outdated_in` use it, and the archive adapter, the copy and the import fetch with
`get_agreed` too, so a scan is complete or ends in `ConflictError` (the commands show it as one `Error:` line). An export also counts the memories before it
starts and refuses to write a file with fewer, and reports the counts at its end (`ArchiveSummary.memories_at_end`, `links_at_end`, taken before the file is put in place so that a failed count leaves no file; the command warns on
stderr when they differ from the file's). An update works on
one generation of the memory collection from its read to its read-back and is made again when the live alias moved meanwhile, so a vector
of the old generation is never written into the new one. Every write that carries an embedding (create, edit, targeted rebuild, import) takes its
generation from `QdrantSchema.writable_generation`, which checks once per generation that the embedder it records is the one this process embeds with and
raises `EmbedderChangedError` (a `ConflictError`, so 409 and shown to MCP clients) when `re-embed` moved the alias to another embedder under a running server;
a create, and each batch of an import, writes into that generation by name and again into the new one when the alias moved during the write. A write that the switch overtook (a create, an edit, or a batch of an import)
asks `writable_generation(written=Written.MEMORY)` or `Written.IMPORT` after the write, so that a refusal says its outcome is open (the memory is in the previous generation, which the catch-up copy of `re-embed`
may carry over) and not that nothing was written; an import is to be repeated after the restart, since a memory that exists is left as it is.

Automatic linking uses the configured neighbor limit and similarity threshold, excluding obsolete
memories and the source memory ([memory_search.py](app/repositories/qdrant/memory_search.py)). A search by a stored memory
first reads that memory's vector with the tenant filter and queries by the vector, because Qdrant looks up a point named by id
without applying the query filter. Explicit linking is a separate
service operation ([memory_service.py:474](app/services/memory_service.py#L474)); repository link
methods maintain the bidirectional memory relation and only link memories owned by the calling tenant. Obsolescence is a soft state with reason and
optional replacement; create responses can additionally warn about similar obsolete memories
([memory_service.py:386](app/services/memory_service.py#L386)).

**Query:** [memory_service.py:74](app/services/memory_service.py#L74) asks the repository for
scored primary results (a `ScoredSearch`: the results and a `QueryReading` of how many tokens of the query the embedder and, through `PairReading.query_read` (the start of the query each pair kept, as text, counted with the embedder's tokenizer so that it is in the same tokens whatever the reranker's family), the reranker read, which only the local TensorRT adapters can say; `query_cut_of` turns a reading that shows a cut into `query_cut` with a plain warning, and a query is never refused for its length), optionally expands one-hop links, deduplicates, and applies token/count
budgets. A `project` scope restricts primaries; linked memories use the same scope only
when `strict_project_filter` is enabled. Budget allocation prioritizes primary results before links
([memory_service.py:588](app/services/memory_service.py#L588)). Within each tier, the budget helper
sorts by importance ([memory_service.py:663](app/services/memory_service.py#L663)); the final response
is not an untouched vector-ranking list. Scores are returned for retained primaries.
Primaries and already-linked memories are excluded before each primary's link cap is applied, a request's
`token_context_threshold` can only lower `MEMORY_TOKEN_BUDGET`, and `truncated` reports drops by either the
token budget or `MEMORY_MAX_MEMORIES`. Token counting is shared and loads off the event loop; the server loads the encoding before it serves (`TIKTOKEN_LOAD_TIMEOUT_SECONDS`) and refuses to
start with the cause when it cannot (its data is fetched unless `TIKTOKEN_CACHE_DIR` holds it, which a host without network needs: [docs/gpu-models.md](docs/gpu-models.md) has the pre-load);
a counter created without that step (a library caller, a test) still falls back to a character-based estimate.

The repository embeds the query and searches active, tenant-owned memories with optional importance
and project-scope filters in Qdrant, in two legs fused by reciprocal rank fusion (hybrid search, `LEXICAL_SEARCH_ENABLED`): the dense leg by
cosine similarity, and a keyword leg per field of `LEXICAL_SEARCH_FIELDS` (a full-text index with BM25 scoring, the `word` tokenizer,
`QdrantStore.search_hybrid`: one `query_points` request whose prefetch legs and fusion all carry the one filter built by `scoped`, the keyword legs
weighing terms with the tenant's own statistics through `idf.corpus`, and the score of a hit reported as its cosine similarity to the query vector,
not the fusion score); every filtered payload field has a payload index
(`tenant_id` is the tenant index) and is written with its exact type, because a condition on a value of another type matches nothing
and raises no error ([schema.py](app/repositories/qdrant/schema.py)).
Each leg returns `max(k, DENSE_SEARCH_CANDIDATES)` candidates. When reranking is enabled, the fusion returns that many and the reranker
reranks when that set exceeds `k` (otherwise the fused order is the final one); automatic linking and the obsolete-memory warning stay dense-only; `query_context` enriches the rerank query, not the initial
embedding query ([memory_search.py](app/repositories/qdrant/memory_search.py)).

## Contracts, storage, and implementation variants

| Boundary | Implementations / inspection points |
|---|---|
| Domain persistence | [MemoryRepository](app/protocols/memory_protocol.py) and sibling files in [app/protocols](app/protocols) define service-facing contracts: tenant methods take `user_id` (the tenant's UUID), the operator methods for re-embedding do not. Pydantic domain/request/result models live in [app/models](app/models); ids are UUIDs. A `project` is a plain string on the memory models (`Memory.project`, trimmed and bounded by `clean_scope` in [memory_models.py](app/models/memory_models.py)), stored as a one-element keyword list; no project model, protocol or service exists. |
| Memory repository | [QdrantMemoryRepository](app/repositories/qdrant/memory_repository.py) composes search, write, link and re-embedding mixins ([memory_search.py](app/repositories/qdrant/memory_search.py), [memory_writes.py](app/repositories/qdrant/memory_writes.py), [memory_reads.py](app/repositories/qdrant/memory_reads.py), [memory_links.py](app/repositories/qdrant/memory_links.py), [memory_reembedding.py](app/repositories/qdrant/memory_reembedding.py)) over [QdrantMemoryBase](app/repositories/qdrant/memory_base.py). None holds a Qdrant client. [QdrantStack](app/repositories/qdrant/memory_repository.py) bundles the pool, the store and the schema and closes them together. |
| Store | [QdrantStore](app/repositories/qdrant/store.py) is the only holder of the connections. Every method takes a `Scope` first: a tenant scope adds `tenant_id == <tenant>` to every read filter, every guard and every new payload; the `SYSTEM` scope is for the operator methods (re-embedding, export, snapshots, the check). It never queries by point id (see "Memory write, retrieval, and linking"), builds each filter in `scoped`, and writes through `_write` (`wait=True`, strong ordering, an explicit `update_mode`). [client.py](app/repositories/qdrant/client.py) holds `NodePool`: clients per node, failover, bounded retry of ambiguous failures, the server version check (1.20.0 or newer). |
| Schema | [QdrantSchema](app/repositories/qdrant/schema.py) creates and verifies `<prefix>_links` and a *generation* `<prefix>_memories_<stamp>` behind the alias `<prefix>_memories`, with the payload indexes the filters need and, for the keyword leg, a full-text index (`word` tokenizer, BM25 scoring) on each field of `LEXICAL_SEARCH_FIELDS` (`memory_indexes()`: made on a collection that exists at the next start, built from the stored payload, and checked by `_verify`, which refuses an index without BM25 scoring or with another tokenizer, as a Qdrant older than 1.20.0 leaves it), shard count, replication factor and write consistency factor from `QDRANT_*`. A collection that exists is never altered: a difference is a `QdrantStartupError`, and so is a memory generation whose recorded embedder (collection metadata, written when the generation is created and kept by a snapshot restore: provider, model, width, precision, gateway backend) is not the configured one, and so is the existence of `<prefix>_links_relayout`, the staging collection of a `re-embed` that stopped while it moved the links (`ensure()` checks it before it can create an empty links collection; `require_links_whole` is the same check for `backup` and `export`). `ensure(replacing=True)`, used by `re-embed`, tolerates the layout, width and embedder it is about to replace. Re-embedding fills a new generation and moves the alias in one request (`activate`, repeatable after a lost answer). `writable_generation` is the runtime counterpart of the start-up embedder check (see "Memory write, retrieval, and linking"). |
| Cluster profile | Verified on three nodes by the `tests/cluster` suite: 3 shards, replication factor 3, write consistency factor 2, strong write ordering, `QDRANT__SERVICE__ENFORCE_INTERNAL_AUTH=true`, quorum reads for read-backs ([docs/configuration.md](docs/configuration.md#qdrant-configuration)). |
| Embeddings | [EmbeddingsAdapter:14](app/protocols/embedding_protocol.py#L14) defines `generate_embedding` (one stored text, the document side of the model), `embed_query` (a search query, the query side: the repositories embed a search with it) and `generate_embeddings` (several texts in order, used by the re-embedding service; a batch is chunked at `EMBEDDING_BATCH_LIMIT` = 256). Implementations: the default [TensorRTEmbeddingsAdapter](app/repositories/embeddings/tensorrt_embedder.py) (`EMBEDDING_PROVIDER=TensorRT`: a model of the supported list, `BAAI/bge-small-en-v1.5` by default, in strict fp32 on the NVIDIA GPU, with the pooling (CLS or mean), the prefixes, the normalisation and the window of its `ModelProfile`, texts truncated to that window (512 tokens for the default), `count_tokens` counting a text in full with a non-truncating copy of the tokenizer, a batch padded to its longest text and more texts than `EMBEDDING_MAX_BATCH` (default 8, the largest batch the engine is built for) embedded in chunks of that size, one execution context on one worker thread; the constructor is the warm-up and refuses to start when the vector width is not `EMBEDDING_DIMENSIONS`), Azure OpenAI, Google, OpenAI and Ollama (one request per text, through a shared base class that refuses a reply whose width is not `EMBEDDING_DIMENSIONS` (`EmbeddingUnavailableError` naming the provider and both widths) or whose numbers are not finite), and the optional [GatewayEmbeddingsAdapter](app/repositories/embeddings/gateway_adapter.py) (`EMBEDDING_PROVIDER=gateway`), which posts chunks of up to 256 texts to an HTTP gateway with `httpx.AsyncClient`, retries 429/502/503/504 and network errors up to four attempts (honouring `Retry-After`, one idempotency key per chunk), and refuses a reply whose vector count, width (`EMBEDDING_DIMENSIONS`) or numbers are wrong. No `GATEWAY_*` setting is used unless that provider is selected (`GATEWAY_METADATA` is plain text that the adapter alone parses). A remote adapter also loads the tokenizer of its model when it can ([remote_window.py](app/repositories/embeddings/remote_window.py): `hold_tokenizer` takes tiktoken for the OpenAI and Azure OpenAI model names, or the encoding or `tokenizer.json` that `EMBEDDING_TOKENIZER` names, with `EMBEDDING_WINDOW` for the tokens the model reads) and keeps it as `text_window` (`WithTextWindow`, read by `text_window_of`), which is what lets the repository count a memory and a query for it; the HTTP reranker does the same with `RERANKING_TOKENIZER`, `RERANKING_WINDOW` and `pair_window`. A refusal that concerns the whole call (status 401, 403 or 404, retries used up, a reply of the wrong count or width, a TensorRT engine that is closed or failed for good: `TensorRTUnavailableError`) raises `EmbeddingUnavailableError` (a `TensorRTUnavailableError` for the engine), both a `ModelUnavailableError`, which `rebuild_embeddings` does not retry memory by memory. Selection is explicit in [bootstrap.py:73](app/bootstrap.py#L73), imports only the chosen provider's module, shares one TensorRT embedder per process and matches `EMBEDDING_PROVIDER` case-insensitively; an empty value selects `TensorRT`, and a name that is not a provider (the removed `FastEmbed` among them) stops startup. Nothing downloads a model at start except the TensorRT model fetch. |
| Model profile and the matrix | [ModelProfile](app/repositories/embeddings/model_profile.py) lives in the adapter layer (no service sees a prefix or a pooling): what the server knows about one model (pooling, normalisation, query and document prefix, input names, window, width and Matryoshka widths, the logits layout of a reranker, external data). `resolve_embedder_profile` builds an embedder's profile one field at a time, from the setting (`EMBEDDING_POOLING`, `EMBEDDING_QUERY_PREFIX`, `EMBEDDING_DOCUMENT_PREFIX`, `MODEL_WINDOW_CAP` as a ceiling), else the model's own files (`1_Pooling/config.json`, `modules.json`, `config_sentence_transformers.json`, `config.json`, `tokenizer_config.json`, `sentence_bert_config.json`), else its line in `SUPPORTED_MODELS` ([supported_models.py](app/repositories/embeddings/supported_models.py): 16 embedders and 8 rerankers), and refuses a model whose files say nothing of its pooling, normalisation or window (`model-unsupported`); the engine then says the input names and the width. [tensorrt_model.py](app/repositories/embeddings/tensorrt_model.py) fetches the external data file and the metadata files, holds the pins (`PINNED_REVISIONS`, `PINNED_SHA256`) and the mirrors of the ONNX export (`ONNX_SOURCES`). The profile of the settings is recorded in each memory generation ([embedder_profile.py](app/repositories/qdrant/embedder_profile.py): pooling, query prefix, document prefix, revision when named) and a start or a write under another one is refused (`re-embed needed`). The `model-matrix` gate ([scripts/quality/model_matrix.py](scripts/quality/model_matrix.py), `tests/models`, `tests/fixtures/models`) holds each listed model to its CPU fp32 reference, and `scripts/gen_model_table.py` writes the tables of [docs/gpu-models.md](docs/gpu-models.md) from its fixtures. |
| Reranking | [RerankAdapter:12](app/repositories/embeddings/reranker_adapter.py#L12) has two implementations. The default `TensorRT` provider is [TensorRTRerankAdapter](app/repositories/embeddings/tensorrt_reranker.py): a direct TensorRT 11 runner in strict fp32 (the TF32 builder flag is cleared unless `RERANKING_TF32`), with no ONNX Runtime, no CPU path and no fallback. The reranker's tokenizer truncates a pair on the query side only (`only_first`), so a memory within the size limit is always read whole; a memory of more than 508 tokens (stored before the limit) falls back to the old longest-side-first cut instead of failing the search. The score is the one logit of the output, or the second of two (`logits_layout`, read at start from what the engine gives for one pair; any other shape refuses the start with `model-unavailable`, naming it), and is on the scale of its model, so only the order is a contract. The model may be of any tokenizer family (BERT WordPiece or XLM-RoBERTa SentencePiece): `load_tokenizer` takes the pad id from the tokenizer (its `padding` setting, else the first of `[PAD]` and `<pad>` that it knows, `model-unavailable` when it has none), the adapter takes the number of special tokens of a pair from it (`num_special_tokens_to_add`) and feeds the engine only the inputs the engine declares. [app/utils/token_window.py](app/utils/token_window.py) holds the window arithmetic both share. [tensorrt_model.py](app/repositories/embeddings/tensorrt_model.py) fetches `onnx/model.onnx` and `tokenizer.json` of either model once into `RERANKING_MODEL_DIR` or `EMBEDDING_MODEL_DIR` (pinned revisions and SHA-256 digests for every supported model, its external data file and its metadata files, SHA-256 manifest, a warning for any other repository). [tensorrt_common.py](app/repositories/embeddings/tensorrt_common.py) holds what both adapters share: the start-up report, batch padding, the finite-value check and `engine_profile`, which turns a largest batch into the optimization profile (batch 1 to that size, sequence 2 to the window of the model: 512 unless an embedder's window is shorter or `MODEL_WINDOW_CAP` is raised, and 512 for the reranker); the largest batch is the lever on the GPU memory an execution context reserves, `EMBEDDING_MAX_BATCH` (default 8) for the embedder and `RERANKING_MAX_BATCH` for the reranker, which follows `DENSE_SEARCH_CANDIDATES` (default 20) when unset, and a longer request is split into chunks of it. [tensorrt_cache.py](app/repositories/embeddings/tensorrt_cache.py) builds the engine once per fingerprint (model SHA-256 and that of its external data file, TensorRT version, GPU name and compute capability, driver major, TF32, optimization profile of batch 1..the largest batch and sequence 2..512, so a changed batch builds a new engine), stores it atomically under `RERANKING_ENGINE_CACHE_DIR` or `EMBEDDING_ENGINE_CACHE_DIR` behind a file lock, rebuilds an entry that lost its plan or fingerprint, replaces a plan that TensorRT refuses only after a plan built from the same model loads (a GPU too full to hold an engine refuses an intact plan alike, and the entry is then kept and the start refused), caches only plans this process has loaded, and prunes sibling fingerprints with a log line. [tensorrt_runtime.py](app/repositories/embeddings/tensorrt_runtime.py) is the only module that touches `tensorrt` and `cuda.bindings` (probe of GPU and driver, engine build, a pool of execution contexts with one CUDA stream each, one per `RERANKING_WORKERS`); a missing library or device, a CUDA failure at any step of the probe, an NVML failure, a manifest, tokenizer or cache file that cannot be read, parsed or written, and an ONNX graph whose floating-point tensors are not fp32 (the builder would otherwise run them in a lower precision) raise `TensorRTStartupError` with a cause (`no-gpu`, `driver`, `gpu-error`, `tensorrt-missing`, `model-unavailable`, `model-unsupported` for a model whose files do not say how to use it, `build-failed`, `engine-unusable`, and `dimensions` for the embedder), and a failed call at run time raises `TensorRTError` (an engine that is closed, or failed for good after a CUDA error, raises `TensorRTUnavailableError`, a `ModelUnavailableError` like `EmbeddingUnavailableError` but not an embeddings error, so a closed reranker is never reported as the embeddings provider). It also reports the CUDA context handle and the GPU memory held by the process, so the embedder and the reranker are shown to share one context. The constructor is the warm-up (build or load, then one scored pair) and logs duration, cache hit or rebuild reason, and releases the engine when anything after loading it fails; `_serve` and the lifespan therefore refuse to start a server that cannot rerank. Releasing never raises for a CUDA failure: `TensorRTEngine.close` releases every slot (its context, its stream, its buffers), then the engine and the runtime, whatever a step reports, and logs the steps that failed in one line, so the error that refused a start is the one that surfaces; an engine or a slot that cannot be made releases what it had made first, and `_release_tensorrt_adapters` closes every shared adapter at exit even when one raises ([test_tensorrt_teardown.py](tests/integration/test_tensorrt_teardown.py) injects the failures at the CUDA calls of the real engines). The second implementation, `HttpRerankAdapter` (`RERANKING_PROVIDER=HTTP`), posts to a `/v1/rerank`-compatible service. [bootstrap.py:156](app/bootstrap.py#L156) selects one or disables reranking and shares one TensorRT adapter per process; both TensorRT adapters are released at exit. See [docs/gpu-models.md](docs/gpu-models.md). |

Provider availability, model cache contents and the live Qdrant cluster policy configuration were not exercised by this review;
the cluster behaviour described here is the behaviour the `tests/cluster` suite checks on three real nodes.

## Other domain and operational components

These are explanatory groupings; they do not imply separate subsystems in the source tree.

| Group | Responsibilities and source anchors |
|---|---|
| Tenants | [Tenant](app/models/tenant_models.py) maps the tenant name from the credential to its UUIDv5 id; nothing is stored. |
| Re-embedding | [ReEmbeddingService](app/services/re_embedding_service.py) copies every memory, embedded again, into a new generation and switches the alias when the copy is complete and valid (count, vector width, a similarity search); the live generation keeps serving, and a failure or interruption discards the new generation and leaves the live one as it was, except once the switch has begun (`switch_started`), when the command says that the live generation may already be the new one and to run it again. Every write into the new generation is conditional on the version, so a copy never overwrites a newer edit; further scans pick up edits made meanwhile. `copy_into` reads back what it wrote and returns the number of memories the new generation holds at the version written or newer, which is the count the report shows. Writers across the switch can still lose an acknowledged edit (the catch-up copy goes by version number, and the lineages of the two generations can differ), so the procedure is to stop every server first, and a server left running refuses its writes after the switch when the embedder changed. Targeted rebuilds are tenant-scoped and also conditional on the version read. Each batch of memories is embedded with one `generate_embeddings` call; in a targeted rebuild, a failed batch call is retried memory by memory, unless the model says it is unavailable as a whole (`ModelUnavailableError`: `EmbeddingUnavailableError` for a remote reply of the wrong width or a refused call, `TensorRTUnavailableError` for a closed or failed engine), when the batch is recorded as failed at once. After the switch the links collection is rebuilt in the configured layout when it differs (`rebuild_links`: a staging copy `<prefix>_links_relayout`, resumable at every step, nothing removed until the copy holds every link), so a changed shard or replica setting is applied to both collections. A run that stopped inside that rebuild leaves the links in the staging collection, which `ensure()` (start-up, `import`), `backup` and `export` refuse to run past; the next `re_embed_all` finishes it before it embeds anything (`rebuild_links(unfinished_only=True)`). [main.py](main.py) is the operational CLI path (`_reembed`): a read-only dry run, and no backup needed because the live generation is untouched. The previous generation is kept after success. |
| Backup | [BackupService](app/services/backup_service.py) coordinates three adapters of [maintenance_protocol.py](app/protocols/maintenance_protocol.py): [QdrantBackupAdapter](app/repositories/qdrant/backup.py) (a snapshot of the live generation and the links on every node, downloaded with a manifest of checksums; restore validates the manifest for exactly the configured nodes, uploads every node's snapshots back to that node with `priority=snapshot`, waiting after each file until the replicas of that collection are Active (a file is uploaded once more when a replica is still not Active after 90 s), and makes the restored generation live, removing the staging collection of an unfinished `re-embed`; a snapshot is deleted from its node whatever happens to the download, and one that cannot be deleted is named in the log; `NodePool.create_snapshot` lists the snapshots of the collection before it asks for one and, when the request fails or times out, deletes the ones that appeared, waiting up to 5 minutes after a transport failure for a snapshot the node is still making), [QdrantArchiveAdapter](app/repositories/qdrant/archive.py) (JSON lines export without vectors of the live generation, which it refuses to read from a store that has no collections; import creates the collections when they are missing and embeds every memory again; repeating an import creates nothing twice) and [QdrantClusterInspector](app/repositories/qdrant/inspector.py) (reads each node on its own and reports points whose version, claim token or obsolete flag differ; it never repairs). With a replication factor above 1 a backup refuses to run while the nodes disagree. Backup files are owner-only, in `BACKUP_DIR`; an export is owner-only too and goes to the file named on its command line, never to `BACKUP_DIR`; a backup asks the node before it creates its directory, so a refusal leaves nothing behind. [create_backup_service:59](app/bootstrap.py#L59) connects them. Import skips (and counts) a line that is not UTF-8, not JSON, nested too deeply or whose fields are of the wrong type, and a memory with no text to embed or text that cannot be encoded. |
| Metrics | [metrics_protocol.py](app/protocols/metrics_protocol.py) is the contract the code that does the work reports to, in domain words (a tool call and its outcome, a search step, a batch, a refused memory, a cut query, a keyed save): the tool registry and the REST routes (`rest_route`, which count a route as the tool it stands for), `MemoryService`, the memory repository and the TensorRT adapters (`ReportsMetrics.report_to`, because the adapters are shared by the runtimes of a process and the server builds them before its runtime). Every collaborator holds `NO_METRICS` until `bootstrap.build_runtime` hands it the sink `create_metrics` builds. With `METRICS_ENABLED` that is [PrometheusMetrics](app/repositories/metrics/prometheus.py), counters, histograms and gauges of the standard `prometheus_client` in a registry of its own, whose `serve` is a small HTTP server on `METRICS_LISTEN`, started by `main.lifespan` only (`start_metrics_server`: a runtime built by the local CLI never binds the port; an address that is taken ends the start with `Error:`). Labels are the registered tool names and the members of `ToolOutcome`, `SearchStep` and `GpuMemoryKind`, never anything a request carries ([test_metrics_runtime.py](tests/integration/test_metrics_runtime.py) proves it). The dense, keyword and fusion legs of a hybrid query are one Qdrant request, so they are one step. The series are listed in [docs/configuration.md](docs/configuration.md#metrics). |

Startup constructs `ReEmbeddingService` and supplies it to MCP handlers; handlers call its
validation and rebuild methods without accessing `MemoryService.memory_repo`.
Embedding interfaces live in `app/protocols`; shared text preparation and owner-only file helpers live in `app/utils`.

## Enforced import boundaries

The nine contracts in `pyproject.toml` enforce these rules, including indirect imports:

| Source | Must not import |
|---|---|
| Models, protocols, utilities, settings, logging support, exceptions, version | Services, repositories, routes, bootstrap, authentication middleware/configuration (the token verifiers and the loopback guard included) |
| Services | Repositories, routes, bootstrap, authentication middleware/configuration |
| Repositories | Services, routes, bootstrap, authentication middleware/configuration |
| Shared code above and services | `qdrant_client`, `openai`, `google`, `httpx`, `ollama`, `tensorrt`, `cuda`, `tokenizers`, `huggingface_hub`, `subprocess`, `shutil` |
| Everything under `app.repositories.qdrant` except `client`, `schema` and `store`, plus the embedding adapters, routes, middleware, config and bootstrap | `qdrant_client` (the three allowed modules' own imports are ignored by the rule, so any other path to the library, direct or indirect, is a violation) |
| Everything but `app.repositories.metrics` (the models, protocols, utilities, services, routes, middleware, configuration, bootstrap, the Qdrant and embedding repositories) | `prometheus_client` (the adapter's own import is ignored by the rule, so any other path to the library is a violation) |
| The same set, with the metrics repository, apart from the adapter [infisical_secrets.py](app/repositories/infisical_secrets.py) | `infisical_sdk` (the adapter's own import is ignored by the rule) |
| API/MCP routes, the shared server-state type and authentication middleware | Repositories or bootstrap |
| CLI | Repositories or bootstrap, except the two startup imports below |

All Python files under `app` must be visible to the checker; a regression test verifies this.
Package markers are required, including for the Qdrant repositories, middleware, utilities, and the
`app/routes/mcp/adapters` package.
Bootstrap constructs implementations. The CLI has its own checked rule, and the client entry of `aximem` a stricter one (the
contract named in the entry point table above): only
`app.routes.cli.local_executor` and `app.routes.cli.operator_commands` may import bootstrap directly.
Other CLI modules may reach bootstrap through those startup imports, but may not import
repositories or bootstrap themselves. These exceptions belong only to the CLI rule;
API/MCP handlers still cannot reach bootstrap through CLI code.
Logging configuration may use `app.middleware.logging_middleware` as shared support.
Package initializers and generated version metadata are scanned; they are not extra application layers.
New source areas need an explicit decision about which rules apply.

`main.py` is a standalone startup/operational module, reviewed manually rather than scanned by
Import Linter; tests and the evaluation harness are outside the production rules. A semgrep rule (`.semgrep/aximem.yml`) also
forbids the client's write methods outside `store.py` and any write with `wait=False`.
Static imports in functions, re-exports, and `TYPE_CHECKING` blocks are checked.
Dynamic imports, runtime attribute access, and arbitrary file/network operations are not checked;
review those in code review and cover behaviour with integration/E2E tests.
The external-library list is explicit, not a complete ban on every possible integration.

Run `uv run lint-imports --no-cache` for the rules alone, or
`uv run pytest tests/architecture/` for the rules, source coverage, and deliberate-violation proofs.
The CI `lint` job runs the latter on a hosted runner without a GPU; [validation notes](docs/dev/architecture-tests.md) describe the proofs.

## Tests and validation entry points

| Suite | What to inspect / run |
|---|---|
| Preflight | The integration, end-to-end and cluster suites run the real TensorRT embedder and reranker and a real Qdrant, so each suite's `conftest.py` calls `require_gpu()` from [tests/gpu_preflight.py](tests/gpu_preflight.py) and `require_docker()` from [tests/qdrant_support.py](tests/qdrant_support.py) in `pytest_collection_modifyitems`: with no visible NVIDIA GPU, unimportable TensorRT or CUDA bindings, an xdist worker count that exceeds GPU memory, or no way to start `qdrant/qdrant:v1.20.3` (a missing image is pulled first), the run ends with exit code 2 and the cause instead of skipping. The session fixtures `tensorrt_embedder` and `tensorrt_reranker` ([tests/conftest.py](tests/conftest.py)) return the production adapters; `qdrant_server` starts one node per test process, and tests stay apart by a tenant namespace of their own (`qdrant_env`) or, where counts, layouts or generations matter, by collections of their own (`isolated_qdrant`, `isolated_stack`). [test_tensorrt_startup_refusal.py](tests/integration/test_tensorrt_startup_refusal.py) starts the program in subprocesses without a GPU, without the TensorRT libraries, with a missing model offline and with a wrong `EMBEDDING_DIMENSIONS` to prove it refuses to start (and `--re-embed` too); [test_startup_failures.py](tests/integration/test_startup_failures.py) does the same for settings that do not validate, an unreachable Qdrant, a refused API key, a differing layout, a bad scope ceiling, a provider without credentials or package and the operator commands, always expecting one `Error:` line, exit code 1 and no traceback. |
| Integration | [tests/integration](tests/integration) runs the production repository on a real Qdrant node (no in-memory stand-in exists, because it would repeat Qdrant's filter, ordering and conditional-write semantics and could pass where the real thing fails), the real embedder and reranker ([test_tensorrt_embedder.py](tests/integration/test_tensorrt_embedder.py) holds the goldens); only HTTP I/O is stubbed. Start at [test_memory_service.py](tests/integration/test_memory_service.py), [test_bootstrap.py](tests/integration/test_bootstrap.py), [test_tenant_chokepoint.py](tests/integration/test_tenant_chokepoint.py) (every repository method filters by the acting tenant; the detector is tested against a repository that forgets it), [test_qdrant_cas.py](tests/integration/test_qdrant_cas.py) (overlapping writers lose nothing, a toggle has one winner, a lost acknowledgement takes effect once), [test_qdrant_store.py](tests/integration/test_qdrant_store.py), [test_qdrant_schema.py](tests/integration/test_qdrant_schema.py), [test_qdrant_pool.py](tests/integration/test_qdrant_pool.py), the authentication tests ([test_auth.py](tests/integration/test_auth.py), [test_auth_factory.py](tests/integration/test_auth_factory.py), [test_static_token_verifier.py](tests/integration/test_static_token_verifier.py), [test_serve_fail_closed.py](tests/integration/test_serve_fail_closed.py)), and the scope and CLI tests. Run `uv run pytest tests/integration/`. |
| End-to-end | [tests/e2e](tests/e2e) exercises the whole stack on a real Qdrant node; [conftest.py](tests/e2e/conftest.py) builds the app, and `auth_stack` serves it over HTTP with a real auth provider. [test_auth_modes_e2e.py](tests/e2e/test_auth_modes_e2e.py) covers every credential mode (valid, invalid, expired, missing token) and [test_tenant_isolation_e2e.py](tests/e2e/test_tenant_isolation_e2e.py) proves one tenant cannot reach another's memories over REST and MCP (the CLI paths are in `test_cli_verbs.py` and `test_cli_remote.py`). [test_rest_scopes_e2e.py](tests/e2e/test_rest_scopes_e2e.py) proves that the REST routes obey `AXIMEM_SCOPES` and the scopes of a signed token and that every route is mapped to a tool, and [test_loopback_guard_e2e.py](tests/e2e/test_loopback_guard_e2e.py) that a rebound `Host` or a foreign `Origin` reaches neither REST nor `/mcp` on a credential-free server. Run `uv run pytest tests/e2e/`. |
| Standalone | [test_standalone_e2e.py](tests/e2e/test_standalone_e2e.py) starts the real server in a subprocess with a static token, no `GATEWAY_*` variable, `HF_HUB_OFFLINE=1` and a guard that refuses and records every non-loopback connection except the Qdrant node, then runs create, auto-link, a reranked query, link and mark-obsolete on the GPU models. |
| Cluster E2E | [tests/cluster](tests/cluster) (marker `cluster`, never run by default) starts a three-node cluster with an API key and internal authentication (replication factor 3, write consistency 2, strong ordering) and checks replication, failover, the concurrency race with writers spread over the nodes, per-node equality (`qdrant-check`), scans (export, re-embed copy) beside writers, the counts of `qdrant-check` beside writers, the backup and restore round trip for replication factors 3, 2 and 1, on a four-node cluster and into a second cluster of other nodes, and that the race detector reports a writer that checks on the client. Run by the `e2e-qdrant` gate with Docker available. |
| Snapshots | Syrupy snapshots (`-m snapshot`) pin public surfaces: [test_snapshots.py](tests/integration/test_snapshots.py) covers CLI help, settings defaults, the Qdrant collection layout and the payload types; [test_snapshots_e2e.py](tests/e2e/test_snapshots_e2e.py) covers the MCP meta-tool signatures, the discovered tool catalogue and the HTTP route table. A changed snapshot is a contract change; refresh it deliberately with `uv run pytest -m snapshot --snapshot-update`. |
| Memory budgets | [test_memory_budget_e2e.py](tests/e2e/test_memory_budget_e2e.py) (embedder and reranker engines loaded before the measured section) holds `limit_memory` budgets for bulk create and query; they are enforced only under `--memray` (Linux/macOS) and otherwise run as smoke tests. |
| Agent walkthroughs | [test_harness/walkthrough.py:231](test_harness/walkthrough.py#L231) orchestrates agent sessions; this is evaluation infrastructure, not a production request path. Generated run workspaces are excluded from the map. |

CI runs only on hosted runners and only what needs neither a GPU nor Docker (the static gates, trivy, the malicious-package and VEX gates, the architecture tests, the wheel smoke test
and the check of what the wheel and the sdist hold; [tests/architecture/test_workflows.py](tests/architecture/test_workflows.py) checks that no workflow brings
a self-hosted runner, a schedule or a GPU or Docker job back). The suites above run in the `pre-push` Git hook on the developer machine,
which refuses the push when a gate fails or when there is no NVIDIA GPU or Docker daemon. Storage-sensitive changes should exercise the end-to-end and cluster suites; contract/business-rule changes
should first use the focused integration tests. Source links identify tests, not evidence that those
suites have passed for any particular revision. Repository lint command: `uv run python -m scripts.quality gate ruff`;
the full set of gates (types, security, complexity, 100% combined coverage, mutation) is described in
[docs/quality-gates.md](docs/quality-gates.md).

## Using the detailed map

The [Mycelium map](docs/assets/mycelium_class_diagram.md) is supporting detail, not required
reading in full. Do not load the entire file into context by default.
It is a **historical snapshot of an older revision**: it was last exported on 2026-10-08 and has not been
regenerated since (Mycelium is not part of the toolchain and no gate reads the map). Use this overview
and current source first. The snapshot predates the October 17 boundary changes (embedding/backup types
and rebuild wiring moved), and it shows none of the later restructuring: both memory repositories split into mixin modules, `tool_adapters.py` split
into `app/routes/mcp/adapters/*`, the typed `AximemMCP` in `app/routes/server_state.py`, and the helper
modules added since. It also still lists the seven per-category `app/routes/mcp/*_tools.py` modules,
which were removed because they were never mounted, the FastEmbed cross-encoder reranker (`FastEmbedCrossEncoderAdapter`, with the `RERANKING_THREADS` and `RERANKING_ONNX_PROVIDERS` settings and the DirectML handling), the FastEmbed embedder (`FastEmbeddingAdapter`, `fastembed_offline.py`, the first-run model check, and the `FASTEMBED_*` and `EMBEDDING_ONNX_PROVIDERS` settings), the graph REST view (`app/routes/api/graph.py`,
`GraphService`, `get_subgraph_nodes`, `SubgraphResponse`), and planning (`PlanService`, `TaskService`, their
repositories, models, routes and MCP adapters, with the `PLANNING_ENABLED` flag), skills (`SkillService`, its
repositories, models, routes and MCP adapters, with the `SKILLS_ENABLED` flag), and files (`FileService`, its repositories,
models, routes and MCP adapters, with the `FILES_ENABLED` flag and the `memory_file_association` and `entity_file_association`
tables), documents and code artifacts (`DocumentService`, `CodeArtifactService`, their repositories, models, routes and
MCP adapters, with the `memory_document_association` and `memory_code_artifact_association` tables), and entities
(`EntityService`, its repositories, models, routes and MCP adapters, with the `entities`, `entity_relationships`,
`entity_project_association` and `memory_entity_association` tables), and activity (`EventBus`, `ActivityService`, the activity
repositories, the `/api/v1/activity` routes, the `activity_log` table, the `ACTIVITY_*` and `SSE_MAX_QUEUE_SIZE` settings and the memory
access counters `access_count` and `last_accessed_at`), and the project and user services with their routes, MCP adapters,
models and CLI verbs (`ProjectService`, `UserService`, `PatchModel`, the `/api/v1/projects` routes, `get_current_user`,
`update_user_notes`), the GitHub and Google OAuth providers and the CLI token cache, and the `FASTMCP_SERVER_AUTH`,
`DEFAULT_USER_*` and `OAUTH_STORAGE_PATH` settings (replaced by `AUTH_MODE`, `DEFAULT_TENANT`, `AUTH_STATIC_TOKEN_HASHES`), which
were removed later, and the SQLite and PostgreSQL repositories, adapters, tables and sessions, `vector_ddl`, the database backup
adapter, the user and tenant services and repositories, and Alembic (replaced by the Qdrant repository, store, schema, archive,
backup and inspector modules, and `Tenant`).
Line numbers cited by the map refer to its own revision.

- Find the relevant declaration in the source index, reading that index in chunks if needed.
- Search its diagram identifier for connections and read the relevant line ranges.
- Expand to callers, contracts, alternative implementations, and tests as the task requires.
- Check relevant warnings and filtering notices. Missing edges do not establish independence.
- Verify important relationships against source; static call edges can be uncertain.

Useful IDs in this snapshot, each describing its older single-module shape: `c0016` bootstrap,
`c0276` main, `c0240` ToolRegistry, `c0256` MemoryService, `c0120` MemoryRepository, `c0143` PostgreSQL
memory repository, and `c0171` SQLite memory repository.
The source index begins at [map line 4921](docs/assets/mycelium_class_diagram.md#L4921);
relationships at [5233](docs/assets/mycelium_class_diagram.md#L5233), warnings at
[8246](docs/assets/mycelium_class_diagram.md#L8246). IDs/positions can change on regeneration.

When it was generated, the map was freshly analyzed and exported using Mycelium 1.0.0 with
`--max-classes 1000 --test-path tests --test-path test_harness/runs`.
Repeating the export from the same map produced identical bytes. The output is nonempty and
contains one class diagram; it was checked as Markdown, without a rendered preview.
It contains 8,353 lines, 296 indexed boxes, 2,579 listed relationships,
and 106 extraction warnings. Test filtering removed 4,561 calls and 119 type relationships.
The box count is below the requested cap; full detail is not proof of complete extraction.

Warnings include unresolved or out-of-scope bases (`Protocol`, `BaseModel`, enums) and `EventBus`'s
`asyncio.Task` binding. These mostly name third-party/builtin types, but the diagnostics do not reliably
classify the origin of every unresolved reference. Runtime registration, decorators, and dynamic attributes
require source inspection even when edges exist.

This overview is selective and does not replace source inspection. This map excludes `tests` and
`test_harness/runs`, but includes harness implementation and some debug scripts. Inspect test sources
or request a test-inclusive export when needed. Neither the overview nor the map establishes gap-free coverage.

## Maintenance

After **major code or architecture changes**, review the diagram and explanations and update them
if needed. Mycelium is optional; a source-verified manual update is acceptable. Preserve reviewed
explanations that remain accurate. Keep this overview at most 500 lines, with no column-width limit.
If the generated backup is refreshed, use fresh analysis, keep its JSON outside the repository,
and record exporter version/scope and material warnings, then update the snapshot date and the list of
known-stale shapes in "Using the detailed map". Recheck links and Mermaid rendering.
