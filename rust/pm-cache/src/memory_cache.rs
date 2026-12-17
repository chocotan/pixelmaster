//! Reusable bounded in-memory cache primitives with explicit outside-lock eviction drops
//! and ABA-safe `Weak` owner caching.

use std::sync::{Arc, Mutex, Weak};

/// Fixed-capacity small LRU cache ordered oldest-at-front (`index 0`) to MRU-at-back.
///
/// Mutating operations return replaced/evicted entries so callers can drop heavy values
/// strictly outside any surrounding mutex. Use [`Self::get_or_insert_with`] or
/// [`Self::try_get_or_insert_with`] with an external [`Mutex`] to build missing values
/// without holding the lock and drop evicted/superseded values outside the lock.
#[derive(Clone, Debug)]
pub struct SmallLru<K, V> {
    max_entries: usize,
    entries: Vec<(K, V)>,
}

impl<K, V> SmallLru<K, V> {
    /// Create a small LRU cache with capacity clamped to at least 1.
    pub fn new(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            max_entries: cap,
            entries: Vec::with_capacity(cap.min(64)),
        }
    }

    #[inline]
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look up `key` without modifying LRU recency order.
    pub fn peek(&self, key: &K) -> Option<&V>
    where
        K: PartialEq,
    {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Look up `key` and promote it to MRU position on hit.
    pub fn get(&mut self, key: &K) -> Option<&V>
    where
        K: PartialEq,
    {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        self.touch_index(pos);
        self.entries.last().map(|(_, v)| v)
    }

    /// Look up `key` mutably and promote it to MRU position on hit.
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V>
    where
        K: PartialEq,
    {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        self.touch_index(pos);
        self.entries.last_mut().map(|(_, v)| v)
    }

    /// Insert `(key, value)` at MRU position, returning any replaced or LRU-evicted entry
    /// so the caller can drop it outside locks.
    pub fn insert(&mut self, key: K, value: V) -> Option<(K, V)>
    where
        K: PartialEq,
    {
        let evicted = if let Some(pos) = self.entries.iter().position(|(k, _)| k == &key) {
            Some(self.entries.remove(pos))
        } else if self.entries.len() >= self.max_entries {
            Some(self.entries.remove(0))
        } else {
            None
        };
        self.entries.push((key, value));
        evicted
    }

    /// Remove and return the entry for `key`, if present.
    pub fn remove(&mut self, key: &K) -> Option<V>
    where
        K: PartialEq,
    {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        Some(self.entries.remove(pos).1)
    }

    /// Drain all entries and return them so the caller can drop them outside locks.
    pub fn clear(&mut self) -> Vec<(K, V)> {
        std::mem::take(&mut self.entries)
    }

    /// Iterate over entries from oldest (LRU) to newest (MRU).
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.entries.iter().map(|(k, v)| (k, v))
    }

    /// Look up `key` under `cache`; on miss, invoke `build()` strictly outside `cache`'s mutex,
    /// then double-check under the lock and drop any evicted or superseded value strictly outside
    /// the mutex.
    pub fn get_or_insert_with<F>(cache: &Mutex<Self>, key: K, build: F) -> V
    where
        K: PartialEq,
        V: Clone,
        F: FnOnce() -> V,
    {
        let hit = {
            let mut guard = cache.lock().unwrap_or_else(|poison| poison.into_inner());
            guard.get(&key).cloned()
        };
        if let Some(hit) = hit {
            return hit;
        }
        let built = build();
        let (result, evicted, unused_built) = {
            let mut guard = cache.lock().unwrap_or_else(|poison| poison.into_inner());
            if let Some(existing) = guard.get(&key).cloned() {
                (existing, None, Some(built))
            } else {
                let evicted = guard.insert(key, built.clone());
                (built, evicted, None)
            }
        };
        drop(evicted);
        drop(unused_built);
        result
    }

    /// Fallible variant of [`Self::get_or_insert_with`], invoking `build()` strictly outside
    /// `cache`'s mutex and dropping any evicted or superseded value outside the mutex.
    pub fn try_get_or_insert_with<E, F>(cache: &Mutex<Self>, key: K, build: F) -> Result<V, E>
    where
        K: PartialEq,
        V: Clone,
        F: FnOnce() -> Result<V, E>,
    {
        let hit = {
            let mut guard = cache.lock().unwrap_or_else(|poison| poison.into_inner());
            guard.get(&key).cloned()
        };
        if let Some(hit) = hit {
            return Ok(hit);
        }
        let built = build()?;
        let (result, evicted, unused_built) = {
            let mut guard = cache.lock().unwrap_or_else(|poison| poison.into_inner());
            if let Some(existing) = guard.get(&key).cloned() {
                (existing, None, Some(built))
            } else {
                let evicted = guard.insert(key, built.clone());
                (built, evicted, None)
            }
        };
        drop(evicted);
        drop(unused_built);
        Ok(result)
    }

    fn touch_index(&mut self, pos: usize) {
        if pos + 1 < self.entries.len() {
            let item = self.entries.remove(pos);
            self.entries.push(item);
        }
    }
}

#[derive(Clone, Debug)]
struct ByteBudgetEntry<K, V> {
    key: K,
    value: V,
    bytes: usize,
}

/// Soft byte-budgeted LRU cache ordered oldest-at-front to MRU-at-back.
///
/// `max_bytes` is a **soft budget**: insertion evicts oldest entries until
/// `used_bytes + bytes <= max_bytes`, but a single newly inserted entry larger than `max_bytes`
/// is always retained (as the sole entry) rather than rejected or dropped, so [`Self::used_bytes`]
/// may temporarily exceed [`Self::max_bytes`] for an oversized single entry.
///
/// Mutating operations return evicted `(K, V)` pairs so callers can drop heavy buffers
/// outside locks. Use [`Self::get_or_insert_with`] or [`Self::try_get_or_insert_with`] with
/// an external [`Mutex`] to build missing values without holding the lock.
#[derive(Clone, Debug)]
pub struct ByteBudgetLru<K, V> {
    max_bytes: usize,
    used_bytes: usize,
    entries: Vec<ByteBudgetEntry<K, V>>,
}

impl<K, V> ByteBudgetLru<K, V> {
    /// Create a byte-budgeted LRU cache with soft byte budget `max_bytes`.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            entries: Vec::new(),
        }
    }

    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look up `key` without modifying LRU recency order.
    pub fn peek(&self, key: &K) -> Option<&V>
    where
        K: PartialEq,
    {
        self.entries
            .iter()
            .find(|entry| &entry.key == key)
            .map(|entry| &entry.value)
    }

    /// Look up `key` and promote it to MRU position on hit.
    pub fn get(&mut self, key: &K) -> Option<&V>
    where
        K: PartialEq,
    {
        let pos = self.entries.iter().position(|entry| &entry.key == key)?;
        self.touch_index(pos);
        self.entries.last().map(|entry| &entry.value)
    }

    /// Look up `key` mutably and promote it to MRU position on hit.
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V>
    where
        K: PartialEq,
    {
        let pos = self.entries.iter().position(|entry| &entry.key == key)?;
        self.touch_index(pos);
        self.entries.last_mut().map(|entry| &mut entry.value)
    }

    /// Insert `(key, value)` accounting for `bytes`, evicting oldest entries until the soft
    /// `max_bytes` budget fits (always retaining an oversized single entry when `bytes > max_bytes`
    /// rather than rejecting or dropping it), and returning all replaced/evicted `(K, V)` pairs
    /// so the caller can drop them outside locks.
    pub fn insert(&mut self, key: K, value: V, bytes: usize) -> Vec<(K, V)>
    where
        K: PartialEq,
    {
        let mut evicted = Vec::new();
        if let Some(pos) = self.entries.iter().position(|entry| entry.key == key) {
            let old = self.entries.remove(pos);
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
            evicted.push((old.key, old.value));
        }
        while self.used_bytes.saturating_add(bytes) > self.max_bytes && !self.entries.is_empty() {
            let old = self.entries.remove(0);
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
            evicted.push((old.key, old.value));
        }
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.entries.push(ByteBudgetEntry { key, value, bytes });
        evicted
    }

    /// Remove and return the value for `key`, updating `used_bytes`.
    pub fn remove(&mut self, key: &K) -> Option<V>
    where
        K: PartialEq,
    {
        let pos = self.entries.iter().position(|entry| &entry.key == key)?;
        let old = self.entries.remove(pos);
        self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
        Some(old.value)
    }

    /// Drain all entries and reset `used_bytes` to zero, returning drained items for outside-lock drop.
    pub fn clear(&mut self) -> Vec<(K, V)> {
        self.used_bytes = 0;
        std::mem::take(&mut self.entries)
            .into_iter()
            .map(|entry| (entry.key, entry.value))
            .collect()
    }

    /// Look up `key` under `cache`; on miss, invoke `build()` strictly outside `cache`'s mutex,
    /// then insert and drop any evicted or superseded values strictly outside the mutex.
    pub fn get_or_insert_with<F>(cache: &Mutex<Self>, key: K, build: F) -> V
    where
        K: PartialEq,
        V: Clone,
        F: FnOnce() -> (V, usize),
    {
        let hit = {
            let mut guard = cache.lock().unwrap_or_else(|poison| poison.into_inner());
            guard.get(&key).cloned()
        };
        if let Some(hit) = hit {
            return hit;
        }
        let (built, bytes) = build();
        let (result, evicted, unused_built) = {
            let mut guard = cache.lock().unwrap_or_else(|poison| poison.into_inner());
            if let Some(existing) = guard.get(&key).cloned() {
                (existing, Vec::new(), Some(built))
            } else {
                let evicted = guard.insert(key, built.clone(), bytes);
                (built, evicted, None)
            }
        };
        drop(evicted);
        drop(unused_built);
        result
    }

    /// Fallible variant of [`Self::get_or_insert_with`], invoking `build()` strictly outside `cache`'s mutex.
    pub fn try_get_or_insert_with<E, F>(cache: &Mutex<Self>, key: K, build: F) -> Result<V, E>
    where
        K: PartialEq,
        V: Clone,
        F: FnOnce() -> Result<(V, usize), E>,
    {
        let hit = {
            let mut guard = cache.lock().unwrap_or_else(|poison| poison.into_inner());
            guard.get(&key).cloned()
        };
        if let Some(hit) = hit {
            return Ok(hit);
        }
        let (built, bytes) = build()?;
        let (result, evicted, unused_built) = {
            let mut guard = cache.lock().unwrap_or_else(|poison| poison.into_inner());
            if let Some(existing) = guard.get(&key).cloned() {
                (existing, Vec::new(), Some(built))
            } else {
                let evicted = guard.insert(key, built.clone(), bytes);
                (built, evicted, None)
            }
        };
        drop(evicted);
        drop(unused_built);
        Ok(result)
    }

    fn touch_index(&mut self, pos: usize) {
        if pos + 1 < self.entries.len() {
            let item = self.entries.remove(pos);
            self.entries.push(item);
        }
    }
}

/// Bounded owner-keyed cache verified via `Weak::upgrade()` + `Arc::ptr_eq` (zero ABA risk).
///
/// Lookup methods ([`Self::get`], [`Self::get_mut`], [`Self::remove`]) never drop expired values
/// in place; call [`Self::prune_dead`], [`Self::get_and_prune`], [`Self::get_cloned_and_prune`],
/// or [`Self::insert`] to collect expired/evicted values as `Vec<V>` and drop them strictly
/// outside locks. Use [`Self::get_or_insert_with`] or [`Self::try_get_or_insert_with`] with an
/// external [`Mutex`] for lock-free builds and outside-lock pruning/eviction drops.
#[derive(Debug)]
pub struct WeakOwnerCache<T: ?Sized, V> {
    max_entries: usize,
    entries: Vec<(Weak<T>, V)>,
}

impl<T: ?Sized, V> WeakOwnerCache<T, V> {
    /// Create a bounded `WeakOwnerCache` with capacity clamped to at least 1.
    pub fn new(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            max_entries: cap,
            entries: Vec::with_capacity(cap.min(64)),
        }
    }

    #[inline]
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Prune entries whose `Weak<T>` owner has already been dropped, returning their values
    /// for outside-lock drop.
    pub fn prune_dead(&mut self) -> Vec<V> {
        let mut evicted = Vec::new();
        let mut idx = 0;
        while idx < self.entries.len() {
            if self.entries[idx].0.strong_count() == 0 {
                evicted.push(self.entries.remove(idx).1);
            } else {
                idx += 1;
            }
        }
        evicted
    }

    /// Look up `owner` using `Weak::upgrade()` + `Arc::ptr_eq` and promote hits to MRU position.
    ///
    /// Never drops expired entries in place; call [`Self::prune_dead`], [`Self::get_and_prune`],
    /// [`Self::get_cloned_and_prune`], or [`Self::insert`] to collect expired values and drop
    /// them strictly outside locks.
    pub fn get(&mut self, owner: &Arc<T>) -> Option<&V> {
        let pos = self
            .entries
            .iter()
            .position(|(weak, _)| Self::is_same_live_owner(weak, owner))?;
        self.touch_index(pos);
        self.entries.last().map(|(_, v)| v)
    }

    /// Mutable variant of [`Self::get`]. Never drops expired entries in place.
    pub fn get_mut(&mut self, owner: &Arc<T>) -> Option<&mut V> {
        let pos = self
            .entries
            .iter()
            .position(|(weak, _)| Self::is_same_live_owner(weak, owner))?;
        self.touch_index(pos);
        self.entries.last_mut().map(|(_, v)| v)
    }

    /// Look up `owner` using `Weak::upgrade()` + `Arc::ptr_eq`, promote hits to MRU position,
    /// and prune any expired weak owners without dropping their values.
    ///
    /// Returns `(hit, pruned)` so callers can drop `pruned` strictly outside locks.
    pub fn get_and_prune(&mut self, owner: &Arc<T>) -> (Option<&V>, Vec<V>) {
        let mut pruned = Vec::new();
        let mut found = None;
        let mut idx = 0;
        while idx < self.entries.len() {
            if self.entries[idx].0.strong_count() == 0 {
                pruned.push(self.entries.remove(idx).1);
            } else {
                if Self::is_same_live_owner(&self.entries[idx].0, owner) {
                    found = Some(idx);
                }
                idx += 1;
            }
        }
        let hit = if let Some(pos) = found {
            self.touch_index(pos);
            self.entries.last().map(|(_, v)| v)
        } else {
            None
        };
        (hit, pruned)
    }

    /// Cloned lookup variant of [`Self::get_and_prune`], convenient when reading under a [`Mutex`]
    /// and dropping `pruned` strictly after releasing the guard.
    pub fn get_cloned_and_prune(&mut self, owner: &Arc<T>) -> (Option<V>, Vec<V>)
    where
        V: Clone,
    {
        let (hit, pruned) = self.get_and_prune(owner);
        (hit.cloned(), pruned)
    }

    /// Insert `(Arc::downgrade(owner), value)`, pruning dead owners, replacing any existing entry
    /// for `owner`, enforcing `max_entries` via LRU eviction, and returning all pruned/evicted
    /// values so callers can drop them strictly outside locks.
    pub fn insert(&mut self, owner: &Arc<T>, value: V) -> Vec<V> {
        let mut evicted = Vec::new();
        let mut idx = 0;
        while idx < self.entries.len() {
            if self.entries[idx].0.strong_count() == 0
                || Self::is_same_live_owner(&self.entries[idx].0, owner)
            {
                evicted.push(self.entries.remove(idx).1);
            } else {
                idx += 1;
            }
        }
        while self.entries.len() >= self.max_entries {
            evicted.push(self.entries.remove(0).1);
        }
        self.entries.push((Arc::downgrade(owner), value));
        evicted
    }

    /// Remove and return the cached value associated with `owner`, if alive and present.
    ///
    /// Never drops unrelated expired entries in place; call [`Self::prune_dead`] to collect them
    /// for outside-lock drop.
    pub fn remove(&mut self, owner: &Arc<T>) -> Option<V> {
        let pos = self
            .entries
            .iter()
            .position(|(weak, _)| Self::is_same_live_owner(weak, owner))?;
        Some(self.entries.remove(pos).1)
    }

    /// Drain all entries and return their values for outside-lock drop.
    pub fn clear(&mut self) -> Vec<V> {
        std::mem::take(&mut self.entries)
            .into_iter()
            .map(|(_, v)| v)
            .collect()
    }

    /// Look up `owner` under `cache`; on miss, invoke `build()` strictly outside `cache`'s mutex,
    /// then insert and drop any pruned, evicted, or superseded values strictly outside the mutex.
    pub fn get_or_insert_with<F>(cache: &Mutex<Self>, owner: &Arc<T>, build: F) -> V
    where
        V: Clone,
        F: FnOnce() -> V,
    {
        let (hit, pruned) = {
            let mut guard = cache.lock().unwrap_or_else(|poison| poison.into_inner());
            guard.get_cloned_and_prune(owner)
        };
        drop(pruned);
        if let Some(hit) = hit {
            return hit;
        }
        let built = build();
        let (result, evicted, unused_built) = {
            let mut guard = cache.lock().unwrap_or_else(|poison| poison.into_inner());
            if let Some(existing) = guard.get(owner).cloned() {
                let pruned = guard.prune_dead();
                (existing, pruned, Some(built))
            } else {
                let evicted = guard.insert(owner, built.clone());
                (built, evicted, None)
            }
        };
        drop(evicted);
        drop(unused_built);
        result
    }

    /// Fallible variant of [`Self::get_or_insert_with`], invoking `build()` strictly outside
    /// `cache`'s mutex and dropping any pruned, evicted, or superseded values outside the mutex.
    pub fn try_get_or_insert_with<E, F>(
        cache: &Mutex<Self>,
        owner: &Arc<T>,
        build: F,
    ) -> Result<V, E>
    where
        V: Clone,
        F: FnOnce() -> Result<V, E>,
    {
        let (hit, pruned) = {
            let mut guard = cache.lock().unwrap_or_else(|poison| poison.into_inner());
            guard.get_cloned_and_prune(owner)
        };
        drop(pruned);
        if let Some(hit) = hit {
            return Ok(hit);
        }
        let built = build()?;
        let (result, evicted, unused_built) = {
            let mut guard = cache.lock().unwrap_or_else(|poison| poison.into_inner());
            if let Some(existing) = guard.get(owner).cloned() {
                let pruned = guard.prune_dead();
                (existing, pruned, Some(built))
            } else {
                let evicted = guard.insert(owner, built.clone());
                (built, evicted, None)
            }
        };
        drop(evicted);
        drop(unused_built);
        Ok(result)
    }

    #[inline]
    fn is_same_live_owner(weak: &Weak<T>, owner: &Arc<T>) -> bool {
        if !std::ptr::addr_eq(weak.as_ptr(), Arc::as_ptr(owner)) {
            return false;
        }
        weak.upgrade().is_some_and(|live| Arc::ptr_eq(&live, owner))
    }

    fn touch_index(&mut self, pos: usize) {
        if pos + 1 < self.entries.len() {
            let item = self.entries.remove(pos);
            self.entries.push(item);
        }
    }
}
