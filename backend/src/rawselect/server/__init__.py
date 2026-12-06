"""rawselect-server: REST API, SSE job progress, cached image streams, soft-delete trash and the
Lightroom reject queue (docs/architecture.md §4, §5.2, §6). No GPU, no torch.

The FastAPI app lives in `rawselect.server.app` (create_server_app); it is not imported here, so
`rawselect.server.trash` stays importable without FastAPI."""
