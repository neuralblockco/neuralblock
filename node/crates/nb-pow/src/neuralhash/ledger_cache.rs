//! Disk scratch backing for weights-only ledger states: O_TMPFILE on Linux, an
//! immediately unlinked file on macOS, a delete-on-close file on Windows. No chain
//! data is trusted from disk on restart; each mapping owns one process-private file.
use super::{NhState, Profile, RES_E_MIN, State, zeroed_box};
use std::{io, path::Path, sync::Arc};

// A panic in a worker can leave the RPC service running. Terminate the
// process even on background failures. Scratch mappings are unnamed.
pub(super) fn fatal(operation: &str, error: io::Error) -> ! {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "fatal ledger cache {operation} failure: {error}. Refusing RAM fallback.");
    std::process::exit(1)
}

impl State {
    /// Probe the actual backing mechanism before opening a ledger store.
    pub fn check_ledger_cache() -> io::Result<()> {
        let path = std::env::var_os("NB_LEDGER_CACHE_DIR").ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "set NB_LEDGER_CACHE_DIR to a disk directory")
        })?;
        let mut map = create(Path::new(&path), 4096)?;
        map[0] = 1;
        map.flush()
    }
}

#[cfg(target_os = "linux")]
fn create(dir: &Path, size: usize) -> io::Result<memmap2::MmapMut> {
    use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .mode(0o600)
        .custom_flags(libc::O_TMPFILE | libc::O_EXCL)
        .open(dir)?;
    let mut stat = std::mem::MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: valid file descriptor and writable output. Only read after success.
    if unsafe { libc::fstatfs(file.as_raw_fd(), stat.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fstatfs completed successfully.
    let kind = unsafe { stat.assume_init() }.f_type;
    if kind == libc::TMPFS_MAGIC || kind as u32 == 0x858458f6
    /* RAMFS_MAGIC */
    {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "ledger cache requires disk, not tmpfs/ramfs"));
    }
    let len = i64::try_from(size).map_err(|_| io::ErrorKind::InvalidInput)?;
    // SAFETY: live private regular file, nonnegative checked range. Reserve
    // space before writing through the mapping, including on a nearly full disk.
    if unsafe { libc::fallocate64(file.as_raw_fd(), 0, 0, len) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: no pathname, no other writers. The only descriptor closes here.
    unsafe { memmap2::MmapMut::map_mut(&file) }
}

// A unique path in the cache directory for an otherwise private scratch file on
// platforms without O_TMPFILE. Opened CREATE_NEW, then made private at once:
// unlinked on macOS, delete-on-close on Windows.
#[cfg(not(target_os = "linux"))]
fn unique_path(dir: &Path) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    dir.join(format!(".nb-ledger-{}-{}", std::process::id(), COUNTER.fetch_add(1, Ordering::Relaxed)))
}

#[cfg(target_os = "macos")]
fn create(dir: &Path, size: usize) -> io::Result<memmap2::MmapMut> {
    use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
    let path = unique_path(dir);
    let file = std::fs::OpenOptions::new().read(true).write(true).create_new(true).mode(0o600).open(&path)?;
    // Unlink at once: the inode lives only as long as this descriptor, so nothing is trusted from disk on restart.
    std::fs::remove_file(&path)?;
    let len = libc::off_t::try_from(size).map_err(|_| io::ErrorKind::InvalidInput)?;
    // Reserve the space (contiguous if possible) so a write through the mapping cannot fault on a nearly full disk.
    let store = libc::fstore_t {
        fst_flags: libc::F_ALLOCATEALL,
        fst_posmode: libc::F_PEOFPOSMODE,
        fst_offset: 0,
        fst_length: len,
        fst_bytesalloc: 0,
    };
    // SAFETY: a valid descriptor and an initialized fstore_t. A failure is not fatal; set_len still extends the file.
    unsafe { libc::fcntl(file.as_raw_fd(), libc::F_PREALLOCATE, &store) };
    file.set_len(size as u64)?;
    // SAFETY: a private regular file, the sole descriptor, length set. Moving State never moves the mapped bytes.
    unsafe { memmap2::MmapMut::map_mut(&file) }
}

#[cfg(windows)]
fn create(dir: &Path, size: usize) -> io::Result<memmap2::MmapMut> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_ATTRIBUTE_TEMPORARY: u32 = 0x0000_0100;
    const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
    let path = unique_path(dir);
    // DELETE_ON_CLOSE keeps the file private to this process and removes it on exit, so nothing is trusted on restart.
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .custom_flags(FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE)
        .open(&path)?;
    file.set_len(size as u64)?;
    // SAFETY: the sole handle to a live file of the set length. Moving State never moves the mapped bytes.
    unsafe { memmap2::MmapMut::map_mut(&file) }
}

pub(super) fn allocate(profile: Arc<Profile>, dir: &Path) -> io::Result<State> {
    let elements =
        profile.tensors.iter().try_fold(0usize, |n, t| n.checked_add(t.len())).ok_or(io::ErrorKind::InvalidInput)?;
    let size =
        elements.checked_mul(3).filter(|&n| n > 0 && n <= isize::MAX as usize).ok_or(io::ErrorKind::InvalidInput)?;
    let mut map = create(dir, size)?;
    let mut raw: Box<NhState> = zeroed_box();
    raw.p = &*profile.raw;
    raw.res_e = RES_E_MIN;
    let base = map.as_mut_ptr();
    let mut at = 0;
    for (i, t) in profile.tensors.iter().enumerate() {
        // SAFETY: page-aligned base, all i16 arrays first then all i8 arrays.
        // The profile bounds the disjoint arrays. M32 remains null as in
        // nh_state_alloc_weights. Moving State never moves the mapped bytes.
        unsafe {
            raw.w[i] = base.cast::<i16>().add(at);
            raw.u[i] = base.add(2 * elements + at).cast::<i8>();
        }
        at += t.len();
    }
    Ok(State { profile, raw, backing: Some(map) })
}

impl State {
    pub fn disk_backed(&self) -> bool {
        self.backing.is_some()
    }

    /// Release resident pages only after the completed state has been read
    /// and checked. This hint does not alter data or affect other processes.
    pub fn cool_weights(&self) {
        if let Some(map) = &self.backing {
            map.flush().unwrap_or_else(|e| fatal("flush", e));
            // SAFETY: MAP_SHARED on a private regular file. The pages are flushed with no private writes,
            // so dropping them is free and a later refault reads the identical bytes. (madvise is unix-only.)
            #[cfg(unix)]
            let _ = unsafe { map.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
        }
    }
}

impl State {
    /// Decode one W16 and u_last pair directly into a private weights-only state.
    pub fn read_weight_tensor(&mut self, i: usize, exponent: i32, mut reader: impl std::io::Read) -> io::Result<()> {
        if !self.is_weights_only() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let n = self.profile.tensors.get(i).ok_or(io::ErrorKind::InvalidInput)?.len();
        // SAFETY: allocated non-overlapping arrays, exclusive state borrow.
        // Every bit pattern is valid for i16 and i8.
        let w = unsafe { std::slice::from_raw_parts_mut(self.raw.w[i].cast::<u8>(), 2 * n) };
        reader.read_exact(w)?;
        #[cfg(target_endian = "big")]
        for x in w.as_chunks_mut::<2>().0 {
            x.swap(0, 1);
        }
        // SAFETY: u_last has exactly n bytes for this tensor.
        reader.read_exact(unsafe { std::slice::from_raw_parts_mut(self.raw.u[i].cast::<u8>(), n) })?;
        self.raw.gexp[i] = exponent;
        Ok(())
    }
}

impl State {
    /// Import weight bytes from both checkpoint formats, retaining no momentum.
    pub fn read_snapshot_tensor(
        &mut self,
        i: usize,
        exponent: i32,
        shuffled: bool,
        full: bool,
        mut fill: impl FnMut(&mut [u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        if !self.is_weights_only() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let n = self.profile.tensors.get(i).ok_or(io::ErrorKind::InvalidInput)?.len();
        // SAFETY: unique state, tensor length checked, no alias with scratch.
        let weights = unsafe { std::slice::from_raw_parts_mut(self.raw.w[i], n) };
        let mut buf = [0u8; 8192];
        for plane in 0..if shuffled { 2 } else { 1 } {
            for dst in weights.chunks_mut(buf.len() / 2) {
                if shuffled {
                    fill(&mut buf[..dst.len()])?;
                    for (x, &b) in dst.iter_mut().zip(&buf) {
                        if plane == 0 {
                            *x = b as i16;
                        } else {
                            *x = i16::from_le_bytes([*x as u8, b]);
                        }
                    }
                } else {
                    fill(&mut buf[..2 * dst.len()])?;
                    for (x, b) in dst.iter_mut().zip(buf.as_chunks::<2>().0) {
                        *x = i16::from_le_bytes([b[0], b[1]]);
                    }
                }
            }
        }
        if full {
            let mut left = n * 4;
            while left > 0 {
                let count = left.min(buf.len());
                fill(&mut buf[..count])?;
                left -= count;
            }
        }
        // SAFETY: allocated u_last has n one-byte elements, all byte patterns valid.
        fill(unsafe { std::slice::from_raw_parts_mut(self.raw.u[i].cast::<u8>(), n) })?;
        self.raw.gexp[i] = exponent;
        Ok(())
    }
}
