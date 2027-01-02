//! Minimal stdio MCP example used to verify zero-stdout-pollution on the real wire.

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let service = brachis_mcp::BrachisService::new(std::sync::Arc::new(
        brachis_api::EngineBackend::in_memory(),
    ));
    brachis_mcp::run_stdio(service).await
}
