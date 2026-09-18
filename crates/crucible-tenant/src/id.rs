use crate::tag::{tag_bytes, PageTag};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TenantId([u8; 32]);

impl TenantId {
    pub(crate) fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl core::fmt::Display for TenantId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        for b in &self.0 {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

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

#[derive(Clone, Debug)]
pub struct Tenant {
    id: TenantId,
    key: TenantKey,
}

impl Tenant {
    pub(crate) fn new(id: TenantId, key: TenantKey) -> Self {
        Self { id, key }
    }

    #[must_use]
    pub fn id(&self) -> TenantId {
        self.id
    }

    #[must_use]
    pub fn tag(&self, logical_page: u64, contents: &[f32]) -> PageTag {
        PageTag::from_bytes(tag_bytes(
            self.key.as_bytes(),
            self.id.as_bytes(),
            logical_page,
            contents,
        ))
    }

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

    #[cfg(test)]
    pub(crate) fn key_bytes(&self) -> &[u8; 32] {
        self.key.as_bytes()
    }
}
