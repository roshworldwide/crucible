//! Tenant identities, secret keys, and the tenant handle.

use crate::tag::{tag_bytes, PageTag};

/// A 256-bit tenant identity.
///
/// Opaque and `Copy` so it cheaply keys maps. `Ord` (over the raw 32 bytes) so it can key
/// ordered maps and serve as a deterministic tie-break — e.g. in `crucible-scheduler`.
/// Construct only via [`TenantRegistry::register`](crate::TenantRegistry::register).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TenantId([u8; 32]);

impl TenantId {
    pub(crate) fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// The raw 32 identity bytes (for tag derivation and audit logging).
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl core::fmt::Display for TenantId {
    /// Lowercase hex, for audit logs and diagnostics.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        for b in &self.0 {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

/// A secret per-tenant 256-bit key for AES-256 page tags.
///
/// Its `Debug` is redacted and it is deliberately not `Copy`, to discourage the secret
/// from being duplicated or logged by accident.
#[derive(Clone)]
pub struct TenantKey([u8; 32]);

impl TenantKey {
    pub(crate) fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub(crate) fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl core::fmt::Debug for TenantKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("TenantKey(<redacted>)")
    }
}

/// A registered tenant: its public identity plus its secret tag key.
///
/// Every [`PagedKvCache`](../crucible_cache/index.html) operation takes a `&Tenant`, so a
/// caller can only ever act as a tenant whose handle it holds — the structural basis of
/// the isolation guarantee (CLAUDE.md §2.4).
#[derive(Clone, Debug)]
pub struct Tenant {
    id: TenantId,
    key: TenantKey,
}

impl Tenant {
    pub(crate) fn new(id: TenantId, key: TenantKey) -> Self {
        Self { id, key }
    }

    /// This tenant's 256-bit identity.
    #[must_use]
    pub fn id(&self) -> TenantId {
        self.id
    }

    /// Computes the page tag binding this tenant to `(logical_page, contents)`.
    #[must_use]
    pub fn tag(&self, logical_page: u64, contents: &[f32]) -> PageTag {
        PageTag::from_bytes(tag_bytes(
            self.key.as_bytes(),
            self.id.as_bytes(),
            logical_page,
            contents,
        ))
    }

    /// Verifies, in constant time, that `tag` matches `(logical_page, contents)` for this
    /// tenant. Returns `false` on any mismatch (tampering, wrong page, or wrong tenant).
    #[must_use]
    pub fn verify_tag(&self, logical_page: u64, contents: &[f32], tag: &PageTag) -> bool {
        use subtle::ConstantTimeEq;
        let expected = tag_bytes(
            self.key.as_bytes(),
            self.id.as_bytes(),
            logical_page,
            contents,
        );
        expected.ct_eq(tag.as_bytes()).into()
    }

    /// Test-only access to the secret key bytes, so tests can assert per-tenant key
    /// distinctness (the forgery-resistance premise of the seal).
    #[cfg(test)]
    pub(crate) fn key_bytes(&self) -> &[u8; 32] {
        self.key.as_bytes()
    }
}
