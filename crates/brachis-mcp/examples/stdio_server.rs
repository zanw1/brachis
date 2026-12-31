//! Minimal stdio MCP example used to verify zero-stdout-pollution on the real wire.

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let backend = std::sync::Arc::new(brachis_mcp::EngineMcpBackend::in_memory());
    brachis_mcp::run_stdio(backend).await
}
