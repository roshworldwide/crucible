//! The **only** crate permitted to touch the network (CLAUDE.md §2.2): axum (HTTP)
//! and tonic (gRPC) over Tokio, with a `tracing` audit log.
//!
//! Part of the Crucible inference engine — a from-scratch, multi-tenant,
//! air-gapped LLM runtime. See `CLAUDE.md` for the constitution and
//! `ARCHITECTURE.md` for component responsibilities.
//!
//! Every socket here binds/listens only: there is **no** outbound code path — no
//! `connect()`, no DNS, no HTTP client. `cargo xtask lint-no-outbound` enforces
//! that no other crate references any networking symbol.
//!
//! **Status:** Milestone 0 scaffold — no sockets or services wired yet.

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-net";

#[cfg(test)]
mod tests {
    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
