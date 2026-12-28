//! Minimal stdio MCP example used to verify zero-stdout-pollution on the real wire.

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let backend = std::sync::Arc::new(evolve_mcp::EngineMcpBackend::in_memory());
    evolve_mcp::run_stdio(backend).await
}
