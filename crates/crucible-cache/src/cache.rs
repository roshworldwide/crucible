//! The paged KV cache: the isolation **wall**.
//!
//! Each tenant owns a disjoint contiguous range of physical page IDs. No public method
//! accepts a raw physical id — callers name only *logical* pages, which resolve through the
//! caller's own per-tenant page table into the caller's own range. That is the structural
//! wall (CLAUDE.md §2.4); the `owner` map and the `range.contains` check are independent
//! cross-checks, and the AES-256 page tag is the tamper-evidence seal.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;

use crucible_tenant::{PageTag, Tenant, TenantId};

use crate::config::CacheConfig;
use crate::error::{CacheError, Result};

/// Per-tenant private bookkeeping. The free list and LRU are **strictly per-tenant** — a
/// global victim selection could hand one tenant another tenant's frame.
struct TenantPages {
    /// The tenant's disjoint physical page range (the wall).
    range: Range<usize>,
    /// Logical → physical page mapping. Every value lies within `range`.
    page_table: HashMap<u64, usize>,
    /// Free physical pages within `range`.
    free: Vec<usize>,
    /// Allocated logical pages in LRU order (front = least recently used). Recency is
    /// defined by allocation and writes; reads do not mutate the cache.
    lru: VecDeque<u64>,
    /// Physical page → current AES-256 tag (cleared on free/evict, set on alloc/write).
    tags: HashMap<usize, PageTag>,
}

/// A paged KV cache enforcing the multi-tenant isolation invariant (CLAUDE.md §2.4).
pub struct PagedKvCache {
    config: CacheConfig,
    /// Precomputed `page_positions * floats_per_position` (> 0).
    floats_per_page: usize,
    /// Flat backing store; physical page `p` occupies `p*floats_per_page .. (p+1)*…`.
    storage: Vec<f32>,
    /// Physical page → owning tenant (`None` = reserved-but-unallocated). The independent
    /// cross-check behind the §2.4 debug assertion.
    owner: Vec<Option<TenantId>>,
    tenants: HashMap<TenantId, TenantPages>,
    /// Next free physical page id for the next tenant's range (only grows — see
    /// `remove_tenant`).
    next_start: usize,
}

impl PagedKvCache {
    /// Creates an empty cache. Errors on invalid geometry ([`CacheError::InvalidConfig`]).
    ///
    /// # Errors
    /// [`CacheError::InvalidConfig`] if a page would hold zero positions or zero floats;
    /// [`CacheError::CapacityExhausted`] if `floats_per_page` overflows `usize`.
    pub fn new(config: CacheConfig) -> Result<Self> {
        let floats_per_page = config.validate()?;
        Ok(Self {
            config,
            floats_per_page,
            storage: Vec::new(),
            owner: Vec::new(),
            tenants: HashMap::new(),
            next_start: 0,
        })
    }

    /// The cache geometry.
    #[must_use]
    pub fn config(&self) -> CacheConfig {
        self.config
    }

    /// Reserves a fresh disjoint physical range for `tenant` and grows the backing store.
    ///
    /// # Errors
    /// [`CacheError::TenantAlreadyAdded`] if already present; [`CacheError::CapacityExhausted`]
    /// if the range or backing store would overflow `usize`.
    pub fn add_tenant(&mut self, tenant: &Tenant) -> Result<()> {
        let id = tenant.id();
        if self.tenants.contains_key(&id) {
            return Err(CacheError::TenantAlreadyAdded);
        }
        let start = self.next_start;
        let end = start
            .checked_add(self.config.pages_per_tenant)
            .ok_or(CacheError::CapacityExhausted)?;
        let total_floats = end
            .checked_mul(self.floats_per_page)
            .ok_or(CacheError::CapacityExhausted)?;
        self.storage.resize(total_floats, 0.0);
        self.owner.resize(end, None);
        // Free list within the new range; reversed so `pop` hands out ascending page ids.
        let free: Vec<usize> = (start..end).rev().collect();
        self.tenants.insert(
            id,
            TenantPages {
                range: start..end,
                page_table: HashMap::new(),
                free,
                lru: VecDeque::new(),
                tags: HashMap::new(),
            },
        );
        self.next_start = end;
        Ok(())
    }

    /// Removes a tenant, freeing its logical pages and tags and clearing ownership of its
    /// frames. The physical range stays **reserved** (not reclaimed) — `next_start` does not
    /// move back, so a removed tenant's frames can never be handed to another tenant.
    /// Returns whether the tenant was present.
    pub fn remove_tenant(&mut self, tenant: &Tenant) -> bool {
        match self.tenants.remove(&tenant.id()) {
            Some(tp) => {
                for physical in tp.page_table.values() {
                    if let Some(slot) = self.owner.get_mut(*physical) {
                        *slot = None;
                    }
                }
                true
            }
            None => false,
        }
    }

    /// Allocates a physical frame for logical page `logical`, evicting this tenant's LRU page
    /// if its quota is full. Idempotent: re-allocating an existing logical page returns its
    /// current physical frame (and marks it most-recently-used). The frame is zeroed, so no
    /// stale data survives a free-then-realloc.
    ///
    /// # Errors
    /// [`CacheError::UnknownTenant`], [`CacheError::QuotaExhausted`] (quota full and nothing
    /// to evict), or [`CacheError::CapacityExhausted`].
    pub fn alloc(&mut self, tenant: &Tenant, logical: u64) -> Result<usize> {
        let id = tenant.id();
        // Phase 1 — obtain a frame from this tenant's free list, or evict its LRU page.
        let physical = {
            let tp = self.tenants.get_mut(&id).ok_or(CacheError::UnknownTenant)?;
            if let Some(&p) = tp.page_table.get(&logical) {
                Self::touch_lru(tp, logical);
                return Ok(p);
            }
            match tp.free.pop() {
                Some(p) => p,
                None => Self::evict_one(tp)?,
            }
        };
        // Phase 2 — zero the frame, record ownership, and seal the (zeroed) page.
        let (start, end) = self.page_bounds(physical)?;
        self.storage
            .get_mut(start..end)
            .ok_or(CacheError::CapacityExhausted)?
            .fill(0.0);
        if let Some(slot) = self.owner.get_mut(physical) {
            *slot = Some(id);
        }
        let page = self
            .storage
            .get(start..end)
            .ok_or(CacheError::CapacityExhausted)?;
        let tag = tenant.tag(logical, page);
        // Phase 3 — map the logical page.
        let tp = self.tenants.get_mut(&id).ok_or(CacheError::UnknownTenant)?;
        tp.page_table.insert(logical, physical);
        tp.lru.push_back(logical);
        tp.tags.insert(physical, tag);
        Ok(physical)
    }

    /// Writes `data` (length `floats_per_position`) into position `pos` of logical page
    /// `logical`, then recomputes the page's tamper-evidence tag over the full page.
    ///
    /// # Errors
    /// [`CacheError::UnknownTenant`], [`CacheError::UnknownPage`],
    /// [`CacheError::PositionOutOfRange`], [`CacheError::LengthMismatch`],
    /// [`CacheError::AccessDenied`] (the wall), or [`CacheError::CapacityExhausted`].
    pub fn write_position(
        &mut self,
        tenant: &Tenant,
        logical: u64,
        pos: usize,
        data: &[f32],
    ) -> Result<()> {
        let id = tenant.id();
        self.check_pos(pos)?;
        if data.len() != self.config.floats_per_position {
            return Err(CacheError::LengthMismatch {
                expected: self.config.floats_per_position,
                actual: data.len(),
            });
        }
        let physical = self.resolve(id, logical)?;
        let (page_start, page_end) = self.page_bounds(physical)?;
        let (slot_start, slot_end) = self.slot_bounds(page_start, pos)?;
        self.storage
            .get_mut(slot_start..slot_end)
            .ok_or(CacheError::CapacityExhausted)?
            .copy_from_slice(data);
        // Re-seal the page over its full current contents.
        let page = self
            .storage
            .get(page_start..page_end)
            .ok_or(CacheError::CapacityExhausted)?;
        let tag = tenant.tag(logical, page);
        let tp = self.tenants.get_mut(&id).ok_or(CacheError::UnknownTenant)?;
        tp.tags.insert(physical, tag);
        Self::touch_lru(tp, logical);
        Ok(())
    }

    /// Reads position `pos` of logical page `logical` into `out` (length
    /// `floats_per_position`), after verifying the page's AES-256 tag.
    ///
    /// # Errors
    /// [`CacheError::UnknownTenant`], [`CacheError::UnknownPage`],
    /// [`CacheError::PositionOutOfRange`], [`CacheError::LengthMismatch`],
    /// [`CacheError::AccessDenied`] (the wall), [`CacheError::TagMismatch`] (the seal), or
    /// [`CacheError::CapacityExhausted`].
    pub fn read_position(
        &self,
        tenant: &Tenant,
        logical: u64,
        pos: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let id = tenant.id();
        self.check_pos(pos)?;
        if out.len() != self.config.floats_per_position {
            return Err(CacheError::LengthMismatch {
                expected: self.config.floats_per_position,
                actual: out.len(),
            });
        }
        let physical = self.resolve(id, logical)?;
        let (page_start, page_end) = self.page_bounds(physical)?;
        // Seal: verify the tag over the full page before returning any bytes.
        let tp = self.tenants.get(&id).ok_or(CacheError::UnknownTenant)?;
        let tag = tp.tags.get(&physical).ok_or(CacheError::TagMismatch)?;
        let page = self
            .storage
            .get(page_start..page_end)
            .ok_or(CacheError::CapacityExhausted)?;
        if !tenant.verify_tag(logical, page, tag) {
            return Err(CacheError::TagMismatch);
        }
        let (slot_start, slot_end) = self.slot_bounds(page_start, pos)?;
        out.copy_from_slice(
            self.storage
                .get(slot_start..slot_end)
                .ok_or(CacheError::CapacityExhausted)?,
        );
        Ok(())
    }

    /// Frees logical page `logical`: returns its frame to this tenant's free list, clears its
    /// tag and ownership, and drops it from the LRU.
    ///
    /// # Errors
    /// [`CacheError::UnknownTenant`], [`CacheError::UnknownPage`], or
    /// [`CacheError::AccessDenied`] (the wall).
    pub fn free(&mut self, tenant: &Tenant, logical: u64) -> Result<()> {
        let id = tenant.id();
        let physical = self.resolve(id, logical)?;
        let tp = self.tenants.get_mut(&id).ok_or(CacheError::UnknownTenant)?;
        tp.page_table.remove(&logical);
        tp.tags.remove(&physical);
        Self::remove_from_lru(tp, logical);
        tp.free.push(physical);
        if let Some(slot) = self.owner.get_mut(physical) {
            *slot = None;
        }
        Ok(())
    }

    // --- introspection (read-only; never exposes a raw-physical write path) ---

    /// The physical page range reserved for `id`, if present.
    #[must_use]
    pub fn tenant_range(&self, id: TenantId) -> Option<Range<usize>> {
        self.tenants.get(&id).map(|tp| tp.range.clone())
    }

    /// The number of logical pages currently allocated for `id`.
    #[must_use]
    pub fn allocated_pages(&self, id: TenantId) -> usize {
        self.tenants.get(&id).map_or(0, |tp| tp.page_table.len())
    }

    /// The owning tenant of physical page `physical`, if allocated.
    #[must_use]
    pub fn owner_of(&self, physical: usize) -> Option<TenantId> {
        self.owner.get(physical).copied().flatten()
    }

    /// The total number of physical pages reserved across all tenants.
    #[must_use]
    pub fn physical_pages(&self) -> usize {
        self.next_start
    }

    // --- internals ---

    /// Resolves a tenant's logical page to a physical page, enforcing the wall and the
    /// debug-assertion cross-check (CLAUDE.md §2.4).
    fn resolve(&self, id: TenantId, logical: u64) -> Result<usize> {
        let tp = self.tenants.get(&id).ok_or(CacheError::UnknownTenant)?;
        let physical = *tp
            .page_table
            .get(&logical)
            .ok_or(CacheError::UnknownPage { logical })?;
        // The WALL: a tenant can only ever reach physical pages within its own range.
        if !tp.range.contains(&physical) {
            return Err(CacheError::AccessDenied);
        }
        // The §2.4 debug assertion: the independent owner map must agree.
        debug_assert_eq!(
            self.owner.get(physical).copied().flatten(),
            Some(id),
            "owner map disagrees with page table"
        );
        Ok(physical)
    }

    fn check_pos(&self, pos: usize) -> Result<()> {
        if pos >= self.config.page_positions {
            return Err(CacheError::PositionOutOfRange {
                pos,
                page_positions: self.config.page_positions,
            });
        }
        Ok(())
    }

    /// Flat-storage `[start, end)` for a physical page.
    fn page_bounds(&self, physical: usize) -> Result<(usize, usize)> {
        let start = physical
            .checked_mul(self.floats_per_page)
            .ok_or(CacheError::CapacityExhausted)?;
        let end = start
            .checked_add(self.floats_per_page)
            .ok_or(CacheError::CapacityExhausted)?;
        Ok((start, end))
    }

    /// Flat-storage `[start, end)` for a position slot within a page.
    fn slot_bounds(&self, page_start: usize, pos: usize) -> Result<(usize, usize)> {
        let offset = pos
            .checked_mul(self.config.floats_per_position)
            .ok_or(CacheError::CapacityExhausted)?;
        let start = page_start
            .checked_add(offset)
            .ok_or(CacheError::CapacityExhausted)?;
        let end = start
            .checked_add(self.config.floats_per_position)
            .ok_or(CacheError::CapacityExhausted)?;
        Ok((start, end))
    }

    /// Moves `logical` to the most-recently-used end of the tenant's LRU.
    fn touch_lru(tp: &mut TenantPages, logical: u64) {
        if let Some(pos) = tp.lru.iter().position(|&l| l == logical) {
            tp.lru.remove(pos);
        }
        tp.lru.push_back(logical);
    }

    fn remove_from_lru(tp: &mut TenantPages, logical: u64) {
        if let Some(pos) = tp.lru.iter().position(|&l| l == logical) {
            tp.lru.remove(pos);
        }
    }

    /// Evicts this tenant's least-recently-used page, returning its now-free physical frame.
    /// Drops the victim's page-table entry and tag (so a stale mapping can never resolve) and
    /// asserts the victim lies within this tenant's range.
    fn evict_one(tp: &mut TenantPages) -> Result<usize> {
        let victim = tp.lru.pop_front().ok_or(CacheError::QuotaExhausted)?;
        let physical = tp
            .page_table
            .remove(&victim)
            .ok_or(CacheError::AccessDenied)?;
        tp.tags.remove(&physical);
        debug_assert!(
            tp.range.contains(&physical),
            "evicted page outside tenant range"
        );
        Ok(physical)
    }
}

/// White-box hooks that simulate corruption from *inside* the cache, so the unit tests can
/// drive the wall's `AccessDenied` and the seal's `TagMismatch` *reject* branches — which are
/// otherwise unreachable through the public API. Compiled only for this crate's own tests.
#[cfg(test)]
impl PagedKvCache {
    /// Overwrites the first float of physical page `physical` **without** updating its tag,
    /// simulating storage tampering so the next read trips the seal.
    pub(crate) fn test_scribble_page(&mut self, physical: usize, value: f32) {
        let base = physical.saturating_mul(self.floats_per_page);
        if let Some(slot) = self.storage.get_mut(base) {
            *slot = value;
        }
    }

    /// Drops the stored tag for a physical page, exercising the seal's absent-tag branch.
    pub(crate) fn test_drop_tag(&mut self, id: TenantId, physical: usize) {
        if let Some(tp) = self.tenants.get_mut(&id) {
            tp.tags.remove(&physical);
        }
    }

    /// Injects an out-of-range physical page into a tenant's page table, simulating a
    /// corrupted mapping, to exercise the wall's release-mode `AccessDenied` path.
    pub(crate) fn test_inject_mapping(&mut self, id: TenantId, logical: u64, physical: usize) {
        if let Some(tp) = self.tenants.get_mut(&id) {
            tp.page_table.insert(logical, physical);
        }
    }
}
