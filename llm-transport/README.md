# Model transport

[post_json and stream_json](src/cognition/llm_transport/transport.py) send
requests to compatible model endpoints. The package also handles authentication,
retry deadlines and response validation. Keyless Azure authentication uses
the optional `azure` extra.

The [consent check](src/cognition/llm_transport/consent.py) denies remote calls
by default. Only an explicit `on` enables them. A caller-specific setting takes
precedence over `AUGENTA_ALLOW_EXTERNAL_MODEL`. Use `local_only=True` only
when you have independently verified that the destination is local.

The [transport tests](tests/) use synthetic responses and local HTTP and TLS
servers. They require no provider credentials.
