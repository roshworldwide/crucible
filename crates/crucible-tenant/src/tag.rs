use aes::cipher::generic_array::GenericArray;
use aes::cipher::{BlockEncrypt, KeyInit};
use aes::Aes256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageTag([u8; 16]);

impl PageTag {
    pub(crate) fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }
}

fn absorb(cipher: &Aes256, block: &[u8; 16], state: &mut [u8; 16]) {
    for (s, b) in state.iter_mut().zip(block.iter()) {
        *s ^= *b;
    }
    let mut ga = GenericArray::clone_from_slice(&state[..]);
    cipher.encrypt_block(&mut ga);
    state.copy_from_slice(ga.as_slice());
}

pub(crate) fn tag_bytes(
    key: &[u8; 32],
    tenant_id: &[u8; 32],
    logical_page: u64,
    contents: &[f32],
) -> [u8; 16] {
    let cipher = Aes256::new(GenericArray::from_slice(key));
    let mut state = [0u8; 16];

    let mut header = [0u8; 16];
    header[0..8].copy_from_slice(&logical_page.to_le_bytes());
    header[8..16].copy_from_slice(&(contents.len() as u64).to_le_bytes());
    absorb(&cipher, &header, &mut state);

    let mut block = [0u8; 16];
    block.copy_from_slice(&tenant_id[0..16]);
    absorb(&cipher, &block, &mut state);
    block.copy_from_slice(&tenant_id[16..32]);
    absorb(&cipher, &block, &mut state);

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
