## Feature Roadmap (in order of priority)
- [x] Search Enhancements
    - [x] Implement Cross-Encoder reranking
- [x] Dynamic Tool Discovery 
- [ ] Authentication 
    - [x] Implement Opaque Bearer Token authorisation support [RFC 7662](https://datatracker.ietf.org/doc/html/rfc7662)
    - [x] JWT verification and static bearer tokens (hashes only), fail-closed `AUTH_MODE`
    - [ ] Authorisation Code flow and Dynamic Client Registration (the GitHub and Google OAuth providers were removed)
- [x] Store
    - [x] Qdrant, the only store (one node or a cluster)
- [ ] Embedding Adapters
    - [x] TensorRT (in-process on the NVIDIA GPU, the default; replaced the FastEmbed CPU embedder)
    - [x] Google
    - [x] AzureOpenAI
    - [x] Open AI
    - [x] Ollama
    - [x] HTTP embeddings gateway (optional, batched)
    - [ ] Open Router
- [x] First-party CLI (fourth front door over the ToolRegistry)
    - [x] Bootstrap factory shared by server and CLI (app/bootstrap.py)
    - [x] Subcommand dispatch with permanent legacy-flag fallback
    - [x] Generic passthrough (tools list/info, call --args JSON, --json output)
    - [x] Remote mode via fastmcp client (AXIMEM_TOKEN bearer)
    - [x] auth login / status (the browser OAuth flow and the token cache were removed)
    - [x] Curated verbs (memory search/save/get/recent, with a project scope string)
- [ ] PyPI package `aximem` (the first release is pending; the earlier name `axmem` holds `0.6.0rc1` and `0.6.0rc2`; `uv tool install --extra-index-url https://pypi.nvidia.com aximem`)
- [x] Logging and Telemetry
    - [x] STDIO / JSON log configuration
    - [ ] Open Telemetry forwarding (no OpenTelemetry code exists)
- [x] API Routes

## Not planned
- Resources (audio, images, video) and the ingestion and parsing of documents and media: this is the job of
  [Semantica](https://github.com/semantica-agi/semantica), and an agent saves its conclusions as memories
  ([roadmap](roadmap.md#not-planned))
