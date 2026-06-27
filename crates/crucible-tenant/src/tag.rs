//! AES-256 page tags: the tamper-evidence **seal**, not the isolation wall.
//!
//! A tag binds a tenant to a page's `(logical_page, contents)` under that tenant's
//! secret 256-bit key, so another tenant cannot forge it and any change to the page's
//! contents changes the tag. The actual isolation wall is the disjoint-range page
//! allocator in `crucible-cache` (CLAUDE.md §2.4, `ISOLATION_MODEL.md`).

use aes::cipher::generic_array::GenericArray;
use aes::cipher::{BlockEncrypt, KeyInit};
use aes::Aes256;

/// A 16-byte AES-256 page tag binding a tenant to a page's logical id and contents.
///
/// Not secret (it is a MAC over the page); only the per-tenant key is secret.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageTag([u8; 16]);

impl PageTag {
    pub(crate) fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    /// The raw 16 tag bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }
}

/// Absorbs one 16-byte block into the running CBC-MAC `state` (XOR-then-encrypt).
fn absorb(cipher: &Aes256, block: &[u8; 16], state: &mut [u8; 16]) {
    for (s, b) in state.iter_mut().zip(block.iter()) {
        *s ^= *b;
    }
    // Exact-size slices: `clone_from_slice` over a 16-byte slice never panics here, and we
    // never take the fallible `try_*` path — so this stays within the no-panic rule (§2.6).
    let mut ga = GenericArray::clone_from_slice(&state[..]);
    cipher.encrypt_block(&mut ga);
    state.copy_from_slice(ga.as_slice());
}

/// Computes the AES-256 CBC-MAC tag over `(tenant_id, logical_page, contents)`.
///
/// One block at a time with a zero IV. The message is domain-separated and
/// length-prefixed (header block carries `contents.len()`), and the key is a
/// per-tenant secret, so no nonce/AAD is required for tamper-evidence.
pub(crate) fn tag_bytes(
    key: &[u8; 32],
    tenant_id: &[u8; 32],
    logical_page: u64,
    contents: &[f32],
) -> [u8; 16] {
    // `&[u8; 32]` coerces to `&[u8]` of length 32 == the AES-256 key size; infallible.
    let cipher = Aes256::new(GenericArray::from_slice(key));
    let mut state = [0u8; 16];

    // Header block: logical_page (8B) ‖ contents length (8B). The length prefix makes the
    // zero-padding of the final contents block unambiguous.
    let mut header = [0u8; 16];
    header[0..8].copy_from_slice(&logical_page.to_le_bytes());
    header[8..16].copy_from_slice(&(contents.len() as u64).to_le_bytes());
    absorb(&cipher, &header, &mut state);

    // Tenant id: exactly two 16-byte blocks.
    let mut block = [0u8; 16];
    block.copy_from_slice(&tenant_id[0..16]);
    absorb(&cipher, &block, &mut state);
    block.copy_from_slice(&tenant_id[16..32]);
    absorb(&cipher, &block, &mut state);

    // Contents: pack each f32 little-endian into 16-byte blocks, zero-padding the tail.
    let mut block = [0u8; 16];
    let mut filled = 0usize;
    for &x in contents {
        block[filled..filled + 4].copy_from_slice(&x.to_le_bytes());
        filled += 4;
        if filled == 16 {
            absorb(&cipher, &block, &mut state);
            block = [0u8; 16];
            filled = 0;
        }
    }
    if filled != 0 {
        absorb(&cipher, &block, &mut state);
    }

    state
}
