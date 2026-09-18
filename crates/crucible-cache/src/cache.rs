use std::collections::{HashMap, VecDeque};
use std::ops::Range;

use crucible_tenant::{PageTag, Tenant, TenantId};

use crate::config::CacheConfig;
use crate::error::{CacheError, Result};

struct TenantPages {
    range: Range<usize>,
    page_table: HashMap<u64, usize>,
    free: Vec<usize>,
    lru: VecDeque<u64>,
    tags: HashMap<usize, PageTag>,
}

pub struct PagedKvCache {
    config: CacheConfig,
    floats_per_page: usize,
    storage: Vec<f32>,
    owner: Vec<Option<TenantId>>,
    tenants: HashMap<TenantId, TenantPages>,
    next_start: usize,
}

impl PagedKvCache {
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

    #[must_use]
    pub fn config(&self) -> CacheConfig {
        self.config
    }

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

    pub fn alloc(&mut self, tenant: &Tenant, logical: u64) -> Result<usize> {
        let id = tenant.id();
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
        let tp = self.tenants.get_mut(&id).ok_or(CacheError::UnknownTenant)?;
        tp.page_table.insert(logical, physical);
        tp.lru.push_back(logical);
        tp.tags.insert(physical, tag);
        Ok(physical)
    }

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

    #[must_use]
    pub fn tenant_range(&self, id: TenantId) -> Option<Range<usize>> {
        self.tenants.get(&id).map(|tp| tp.range.clone())
    }

    #[must_use]
    pub fn allocated_pages(&self, id: TenantId) -> usize {
        self.tenants.get(&id).map_or(0, |tp| tp.page_table.len())
    }

    #[must_use]
    pub fn owner_of(&self, physical: usize) -> Option<TenantId> {
        self.owner.get(physical).copied().flatten()
    }

    #[must_use]
    pub fn physical_pages(&self) -> usize {
        self.next_start
    }

    fn resolve(&self, id: TenantId, logical: u64) -> Result<usize> {
        let tp = self.tenants.get(&id).ok_or(CacheError::UnknownTenant)?;
        let physical = *tp
            .page_table
            .get(&logical)
            .ok_or(CacheError::UnknownPage { logical })?;
        if !tp.range.contains(&physical) {
            return Err(CacheError::AccessDenied);
        }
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

    fn page_bounds(&self, physical: usize) -> Result<(usize, usize)> {
        let start = physical
            .checked_mul(self.floats_per_page)
            .ok_or(CacheError::CapacityExhausted)?;
        let end = start
            .checked_add(self.floats_per_page)
            .ok_or(CacheError::CapacityExhausted)?;
        Ok((start, end))
    }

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

#[cfg(test)]
impl PagedKvCache {
    pub(crate) fn test_scribble_page(&mut self, physical: usize, value: f32) {
        let base = physical.saturating_mul(self.floats_per_page);
        if let Some(slot) = self.storage.get_mut(base) {
            *slot = value;
        }
    }

    pub(crate) fn test_drop_tag(&mut self, id: TenantId, physical: usize) {
        if let Some(tp) = self.tenants.get_mut(&id) {
            tp.tags.remove(&physical);
        }
    }

    pub(crate) fn test_inject_mapping(&mut self, id: TenantId, logical: u64, physical: usize) {
        if let Some(tp) = self.tenants.get_mut(&id) {
            tp.page_table.insert(logical, physical);
        }
    }
}
