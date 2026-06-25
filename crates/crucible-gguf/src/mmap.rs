//! Read-only memory mapping of the model file via `libc` (unix only).
//!
//! CLAUDE.md §2.3 permits `unsafe` here for `mmap`. The mapping is private and
//! read-only; the bytes are never written through this crate, so handing out a shared
//! `&[u8]` is sound. `munmap` runs exactly once, on `Drop`.

use crate::error::{GgufError, Result};
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::{ptr, slice};

/// An owned, read-only `mmap` of a file. Unmaps on drop.
pub(crate) struct Mmap {
    ptr: *mut libc::c_void,
    len: usize,
}

impl Mmap {
    /// Maps `path` read-only and private into memory.
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len()).map_err(|_| GgufError::ShapeOverflow)?;
        if len == 0 {
            return Err(GgufError::EmptyFile);
        }
        let fd = file.as_raw_fd();
        // SAFETY: `fd` is a valid, open, read-only descriptor for the duration of this
        // call. We request a PROT_READ / MAP_PRIVATE mapping of exactly `len` bytes (the
        // file's size) at a kernel-chosen address. `mmap` returns MAP_FAILED on failure,
        // which we check below before constructing `Self`.
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                fd,
                0,
            )
        };
        // The mapping outlives `file`, which is dropped (closed) here — that is fine on unix.
        if ptr == libc::MAP_FAILED {
            return Err(GgufError::Mmap(std::io::Error::last_os_error()));
        }
        Ok(Self { ptr, len })
    }

    /// Borrows the mapped bytes for as long as the mapping lives.
    pub(crate) fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` addresses a valid read-only mapping of `len` bytes that lives as
        // long as `self`. The bytes are never mutated through this crate, so a shared
        // slice cannot create an aliasing-mutability hazard. `len` is a file size, hence
        // within `isize::MAX`, and `u8` has alignment 1, so `from_raw_parts` is in-bounds.
        unsafe { slice::from_raw_parts(self.ptr.cast::<u8>(), self.len) }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        // SAFETY: `ptr`/`len` come from the successful `mmap` in `open` and are unmapped
        // exactly once, here. The return value is irrelevant during drop.
        unsafe {
            libc::munmap(self.ptr, self.len);
        }
    }
}
