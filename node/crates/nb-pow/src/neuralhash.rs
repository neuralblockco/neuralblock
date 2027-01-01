//! NeuralHash: the C reference in `pow/ref/neuralhash.c`, compiled by
//! `build.rs` and wrapped here. The arithmetic has no second implementation in Rust: the node runs the same C code
//! that generates `vectors/neuralhash/`, and the `tests` module replays those vectors through this wrapper.
//!
//! Unsafe boundary: the C structs are mirrored with `#[repr(C)]`. A [`State`] owns the arrays its `NhState` points to
//! and keeps its [`Profile`] alive (an `Arc`) for as long as the C state points into it. The C functions take no
//! global state and do not keep pointers past a call, so different threads may run attempts on one state at once.

use std::ffi::{CString, c_char, c_int, c_void};
use std::path::Path;
use std::sync::Arc;

const NH_MAX_TENSORS: usize = 16384;

/// `RES_E_MIN`: the finest residual exponent and the genesis value (the integer NeuralHash rules).
pub const RES_E_MIN: i32 = -16;

#[repr(C)]
#[derive(Clone, Copy)]
struct NhTensorInfo {
    name: [c_char; 48],
    kind: c_int,
    k: c_int,
    n: c_int,
    e: c_int,
    init_mul: i64,
    step: i64,
    layer: c_int,
    lane: c_int,
}

#[repr(C)]
struct NhProfile {
    name: [c_char; 64],
    l: c_int,
    d: c_int,
    v: c_int,
    t: c_int,
    lanes: c_int,
    drop_threshold: c_int,
    keep_scale: c_int,
    keep_shift: c_int,
    gclip: i64,
    warmup: c_int,
    ntensors: c_int,
    t_info: [NhTensorInfo; NH_MAX_TENSORS],
    rope_c: *mut i32,
    rope_s: *mut i32,
}

#[repr(C)]
pub(crate) struct NhState {
    p: *const NhProfile,
    w: [*mut i16; NH_MAX_TENSORS],
    m: [*mut i32; NH_MAX_TENSORS],
    gexp: [c_int; NH_MAX_TENSORS],
    res_e: c_int,
    u: [*mut i8; NH_MAX_TENSORS],
}

#[repr(C)]
pub(crate) struct NhDataset {
    n: c_int,
    t: c_int,
    tok: *const u16,
    mask: *const u8,
}

#[repr(C)]
pub(crate) struct NhResult {
    pub(crate) j: u32,
    pub(crate) lane: c_int,
    pub(crate) res_e: c_int,
    pub(crate) mask_hash: [u8; 32],
    pub(crate) digest: [u8; 32],
    pub(crate) ticket: [u8; 32],
    pub(crate) hmax: i64,
    pub(crate) rsat: i64,
    pub(crate) tsat: i64,
    pub(crate) dsrow_ok: c_int,
    pub(crate) rmax: i64,
    pub(crate) olddelta_fails: i64,
    pub(crate) r0: [u8; 32],
    pub(crate) a_pos: [i64; 8],
    pub(crate) c_pos: [i64; 4],
    pub(crate) w_bind: [u8; 32],
    pub(crate) g: [*mut i32; NH_MAX_TENSORS],
    pub(crate) bind_failed: c_int,
}

/// The C entry point of an attempt: the reference's `nh_attempt_ex`, or the fast CPU engine's copy (`cpu` module).
pub(crate) type AttemptFn = unsafe extern "C" fn(
    s: *const NhState,
    ds: *const NhDataset,
    key: *const u8,
    lane: c_int,
    o: *const NhOpts,
    r: *mut NhResult,
) -> c_int;

/// The reference's entry point, for comparisons with the engine.
pub(crate) fn reference_attempt_fn() -> AttemptFn {
    nh_attempt_ex
}

type NhTraceFn = Option<unsafe extern "C" fn(ctx: *mut c_void, name: *const c_char, layer: c_int, hash: *const u8)>;

#[repr(C)]
pub(crate) struct NhOpts {
    gclip: i64,
    force_j: c_int,
    gexp_out: *mut c_int,
    check: c_int,
    trace: NhTraceFn,
    trace_ctx: *mut c_void,
    bind_level: c_int,
    bsum: *const c_void,
    bind_fetch: Option<unsafe extern "C" fn(ctx: *mut c_void, c: i64, out: *mut u8) -> c_int>,
    bind_ctx: *mut c_void,
    bind_n: i64,
}

unsafe extern "C" {
    fn nh_profile_parse(p: *mut NhProfile, text: *const c_char) -> c_int;
    fn nh_profile_free(p: *mut NhProfile);
    fn nh_state_alloc(s: *mut NhState, p: *const NhProfile);
    fn nh_state_alloc_weights(s: *mut NhState, p: *const NhProfile);
    fn nh_state_free(s: *mut NhState);
    fn nh_state_init(s: *mut NhState, genesis_id: *const u8);
    fn nh_state_hash(s: *const NhState, out: *mut u8);
    fn nh_state_grow(dst: *mut NhState, src: *const NhState) -> c_int;
    fn nh_calibrate(s: *mut NhState, ds: *const NhDataset);
    fn nh_opts_default(o: *mut NhOpts, p: *const NhProfile);
    fn nh_attempt_ex(
        s: *const NhState,
        ds: *const NhDataset,
        key: *const u8,
        lane: c_int,
        o: *const NhOpts,
        r: *mut NhResult,
    ) -> c_int;
    fn nh_result_free(r: *mut NhResult);
    fn nh_res_e_next(res_e_old: c_int, hmax: i64, res_e_min: c_int) -> c_int;
    fn nh_step_sum(
        s: *mut NhState,
        g: *const *const i64,
        n_attempts: c_int,
        hprime: c_int,
        step_mul: i64,
        res_e_old: c_int,
        hmax: i64,
        res_e_min: c_int,
    );
    fn chacha8_stream(key: *const u8, out: *mut u8, n: usize);
}

/// The first `n` bytes of the ChaCha8 keystream of `key`.
pub fn keystream(key: &[u8; 32], n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n];
    // SAFETY: `key` has 32 bytes and `out` has room for `n`.
    unsafe { chacha8_stream(key.as_ptr(), out.as_mut_ptr(), n) };
    out
}

/// Allocates a zeroed C struct on the heap (all mirrored structs are valid when zeroed: integers and null pointers).
pub(crate) fn zeroed_box<T>() -> Box<T> {
    // SAFETY: only used for the `#[repr(C)]` structs above, whose fields are integers, byte arrays and raw pointers,
    // for which all-zero bytes are a valid value.
    unsafe { Box::new_zeroed().assume_init() }
}

/// Kind of a tensor in a profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Matrix,
    LayerNormWeight,
    Bias,
}

/// One tensor of a profile.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub kind: Kind,
    pub rows: usize,
    pub cols: usize,
    /// Layer index, `None` for `emb`, `lnf.*` and `head`.
    pub layer: Option<usize>,
    /// Expert lane, `None` for trunk tensors.
    pub lane: Option<usize>,
    /// The tensor's exponent `e_t`: an entry's real value is `W16 · 2^(e_t − 8)` (for inference and export only).
    pub exp: i32,
}

impl TensorInfo {
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A model profile: dimensions, constants and tensor list, parsed from the text that `scripts/profile.py` writes.
pub struct Profile {
    raw: Box<NhProfile>,
    tensors: Vec<TensorInfo>,
    text: String,
    text_hash: [u8; 32],
}

// SAFETY: the profile is immutable after parsing; its rope tables are owned by it and only read.
unsafe impl Send for Profile {}
// SAFETY: as above, shared access is read-only.
unsafe impl Sync for Profile {}

impl Drop for Profile {
    fn drop(&mut self) {
        // SAFETY: `raw` was filled by `nh_profile_parse`, which allocated the rope tables freed here once.
        unsafe { nh_profile_free(&mut *self.raw) };
    }
}

impl Profile {
    /// Parses a profile file's text.
    pub fn parse(text: &str) -> Result<Arc<Profile>, String> {
        let c = CString::new(text).map_err(|_| "profile text contains a NUL byte".to_string())?;
        let mut raw: Box<NhProfile> = zeroed_box();
        // SAFETY: `raw` is a valid, writable profile struct and `c` a NUL-terminated string that outlives the call.
        let rc = unsafe { nh_profile_parse(&mut *raw, c.as_ptr()) };
        if rc != 0 {
            // SAFETY: a failed parse may still have allocated the rope tables; freeing null pointers is a no-op.
            unsafe { nh_profile_free(&mut *raw) };
            return Err("malformed profile".into());
        }
        let tensors = raw.t_info[..raw.ntensors as usize]
            .iter()
            .map(|t| {
                let bytes: Vec<u8> = t.name.iter().take_while(|&&b| b != 0).map(|&b| b as u8).collect();
                TensorInfo {
                    name: String::from_utf8_lossy(&bytes).into_owned(),
                    kind: match t.kind {
                        0 => Kind::Matrix,
                        1 => Kind::LayerNormWeight,
                        _ => Kind::Bias,
                    },
                    rows: t.k as usize,
                    cols: t.n as usize,
                    layer: (t.layer >= 0).then_some(t.layer as usize),
                    lane: (t.lane >= 0).then_some(t.lane as usize),
                    exp: t.e,
                }
            })
            .collect();
        Ok(Arc::new(Profile {
            raw,
            tensors,
            text: text.to_string(),
            text_hash: *blake3::hash(text.as_bytes()).as_bytes(),
        }))
    }

    pub fn layers(&self) -> usize {
        self.raw.l as usize
    }
    pub fn width(&self) -> usize {
        self.raw.d as usize
    }
    pub fn vocab(&self) -> usize {
        self.raw.v as usize
    }
    pub fn context(&self) -> usize {
        self.raw.t as usize
    }
    pub fn lanes(&self) -> usize {
        self.raw.lanes as usize
    }
    pub fn gclip(&self) -> i64 {
        self.raw.gclip
    }
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    /// The profile file's text.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// BLAKE3 of the profile file's text (what genesis pins).
    pub fn hash(&self) -> [u8; 32] {
        self.text_hash
    }
    /// Size in bytes of one record of a lane file: `T + 1` u16 tokens, then `ceil((T + 1) / 8)` mask bytes.
    pub fn record_bytes(&self) -> usize {
        let t = self.context();
        2 * (t + 1) + (t + 1).div_ceil(8)
    }
    /// Number of parameters of one attempt's model (trunk plus one lane's expert).
    pub fn active_params(&self) -> usize {
        self.tensors.iter().filter(|t| t.lane.is_none_or(|l| l == 0)).map(TensorInfo::len).sum()
    }

    /// The C profile, for the device library (the `cuda` module); valid while `self` lives.
    #[cfg(any(feature = "cuda", feature = "cuda-emu"))]
    pub(crate) fn raw_ptr(&self) -> *const c_void {
        (&*self.raw as *const NhProfile).cast()
    }
}

/// The `vocab` of [`Dataset::from_file`] that admits every u16 token (the caller then checks
/// [`Dataset::max_token`] against the profile's V before an attempt).
pub const ANY_VOCAB: usize = 1 << 16;

// A memory-mapped dataset is read as native u16: the lane format is little-endian, and so must the host be.
#[cfg(not(target_endian = "little"))]
compile_error!("nb-pow reads memory-mapped lane data as little-endian u16 and needs a little-endian host");

/// Tokens or mask bytes of a dataset: owned (small datasets, tests), or a read-only map of a split-cache file so that a
/// lane file of any size costs page cache instead of process memory.
enum Store<T: Copy> {
    Owned(Vec<T>),
    Mapped(memmap2::Mmap, std::marker::PhantomData<T>),
}

impl<T: Copy> Store<T> {
    /// The owned values, for code that edits a dataset it built (test vectors); a mapped store is never edited.
    fn owned_mut(&mut self) -> &mut Vec<T> {
        match self {
            Store::Owned(v) => v,
            Store::Mapped(..) => panic!("a memory-mapped dataset is read-only"),
        }
    }

    fn as_slice(&self) -> &[T] {
        match self {
            Store::Owned(v) => v,
            // SAFETY: a map starts on a page boundary, so it is aligned for T (u16 or u8); its length is a whole number
            // of T (checked when the map was made); T is a plain integer type, valid for every bit pattern, read as
            // little-endian on a little-endian host (checked at compile time); the file is a cache file written by
            // `Dataset::open_lane` and never modified while mapped.
            Store::Mapped(m, _) => unsafe {
                std::slice::from_raw_parts(m.as_ptr().cast::<T>(), m.len() / size_of::<T>())
            },
        }
    }
}

/// A read-only map of a whole file.
fn map_file(path: &Path) -> Result<memmap2::Mmap, String> {
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    // SAFETY: a read-only map; lane files and their split caches are never modified in place (a new lane file is a
    // new file with a new hash, and a cache file is only ever replaced by a rename).
    unsafe { memmap2::Mmap::map(&f) }.map_err(|e| format!("cannot map {}: {e}", path.display()))
}

/// `BLAKE3` of a file, read through a map: a lane file is hashed without loading it into memory.
pub fn file_id(path: &Path) -> Result<[u8; 32], String> {
    if std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len() == 0 {
        return Ok(*blake3::hash(b"").as_bytes());
    }
    let m = map_file(path)?;
    let mut h = blake3::Hasher::new();
    for c in m.chunks(16 << 20) {
        h.update(c);
    }
    Ok(*h.finalize().as_bytes())
}

/// A lane's dataset: `N` records of `T + 1` tokens and a loss mask.
pub struct Dataset {
    t: usize,
    tok: Store<u16>,
    mask: Store<u8>,
    /// The largest token (0 for none), computed once when the dataset is made.
    max_tok: usize,
    /// `BLAKE3` of the lane-file bytes, computed on first use (a job names it, and re-serialising a 444 MB lane file
    /// for every job cost half a second and as much memory again).
    id: std::sync::OnceLock<[u8; 32]>,
}

impl Dataset {
    /// Parses a lane file (records of [`Profile::record_bytes`] bytes, back to back) whose tokens are all below
    /// `vocab` (the profile's V: the integer NeuralHash rules, every token indexes an embedding row and a head
    /// column); a file with a larger token is refused. A loader that does not know the profile yet passes
    /// [`ANY_VOCAB`] and checks [`Dataset::max_token`] against the profile before the first attempt.
    pub fn from_file(bytes: &[u8], context: usize, vocab: usize) -> Result<Dataset, String> {
        let ds = Dataset::parse_file(bytes, context)?;
        if ds.max_token() >= vocab {
            return Err(format!("lane file holds token {} beyond the vocabulary of {vocab}", ds.max_token()));
        }
        Ok(ds)
    }

    /// The largest token of the dataset (0 for none).
    pub fn max_token(&self) -> usize {
        self.max_tok
    }

    fn new(t: usize, tok: Vec<u16>, mask: Vec<u8>) -> Dataset {
        let max_tok = tok.iter().copied().max().unwrap_or(0) as usize;
        Dataset { t, tok: Store::Owned(tok), mask: Store::Owned(mask), max_tok, id: std::sync::OnceLock::new() }
    }

    /// Opens a lane file without reading it into memory. The file is mapped; on first use its tokens and mask bytes are
    /// written once, as two flat files, to `.nbcache/<BLAKE3>.{tok,mask}` beside it (the layout the C reference and the
    /// device library read), and those are mapped too: the process then holds page cache, not a copy, however large
    /// the file. `id`, when known, is the file's `BLAKE3` (else it is computed). Where no cache can be written (a
    /// read-only directory) the dataset is read into memory as before. Tokens at or beyond `vocab` are refused.
    pub fn open_lane(path: &Path, context: usize, vocab: usize, id: Option<[u8; 32]>) -> Result<Dataset, String> {
        let mb = (context + 1).div_ceil(8);
        let rec = 2 * (context + 1) + mb;
        let len = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len() as usize;
        if len == 0 || !len.is_multiple_of(rec) {
            return Err(format!("lane file size {len} is not a multiple of the record size {rec}"));
        }
        let n = len / rec;
        if n > i32::MAX as usize {
            return Err("too many records".into());
        }
        let id = match id {
            Some(id) => id,
            None => file_id(path)?,
        };
        let ds = match Dataset::open_split(path, context, n, &id) {
            Ok(ds) => ds,
            Err(_) => Dataset::parse_file(&map_file(path)?, context)?, // no cache possible: in memory, as before
        };
        if ds.max_token() >= vocab {
            return Err(format!("lane file holds token {} beyond the vocabulary of {vocab}", ds.max_token()));
        }
        let _ = ds.id.set(id);
        Ok(ds)
    }

    /// The split cache of a lane file (written on first use), mapped.
    fn open_split(path: &Path, context: usize, n: usize, id: &[u8; 32]) -> Result<Dataset, String> {
        use std::io::Write;
        let mb = (context + 1).div_ceil(8);
        let tw = 2 * (context + 1);
        let dir = path.parent().unwrap_or(Path::new(".")).join(".nbcache");
        let hex: String = id.iter().map(|b| format!("{b:02x}")).collect();
        let (tp, mp, ip) =
            (dir.join(format!("{hex}.tok")), dir.join(format!("{hex}.mask")), dir.join(format!("{hex}.meta")));
        let want = format!("nb-split 2 n={n} t={context}");
        let hash_of = |p: &Path| -> Result<String, String> {
            let m = map_file(p)?;
            let mut h = blake3::Hasher::new();
            for c in m.chunks(16 << 20) {
                h.update(c);
            }
            Ok(h.finalize().to_hex().to_string())
        };
        let meta = std::fs::read_to_string(&ip).unwrap_or_default();
        let sized = |p: &Path, s: usize| std::fs::metadata(p).is_ok_and(|m| m.len() as usize == s);
        let field = |k: &str| meta.lines().find_map(|l| l.strip_prefix(k)).map(str::to_owned);
        // A cache is used only if its files still hash to what was recorded when it was written from the pinned lane
        // file (checked on every open): a damaged or altered cache would make this node compute wrong attempts and
        // refuse valid blocks, so it is rebuilt instead.
        let intact = meta.lines().next() == Some(want.as_str())
            && sized(&tp, n * tw)
            && sized(&mp, n * mb)
            && field("tok=").is_some_and(|h| hash_of(&tp).is_ok_and(|x| x == h))
            && field("mask=").is_some_and(|h| hash_of(&mp).is_ok_and(|x| x == h));
        let max_tok = match intact {
            true => field("max=").and_then(|v| v.parse().ok()).ok_or("bad cache meta")?,
            false => {
                std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                let lane = map_file(path)?;
                let (tt, mt) = (tp.with_extension("tok.tmp"), mp.with_extension("mask.tmp"));
                let mut tf =
                    std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&tt).map_err(|e| e.to_string())?);
                let mut mf =
                    std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&mt).map_err(|e| e.to_string())?);
                let mut max_tok = 0usize;
                for r in lane.chunks_exact(tw + mb) {
                    let toks = &r[..tw];
                    max_tok =
                        max_tok
                            .max(toks.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).max().unwrap_or(0)
                                as usize);
                    tf.write_all(toks).map_err(|e| e.to_string())?;
                    mf.write_all(&r[tw..]).map_err(|e| e.to_string())?;
                }
                tf.into_inner().map_err(|e| e.to_string())?.sync_all().map_err(|e| e.to_string())?;
                mf.into_inner().map_err(|e| e.to_string())?.sync_all().map_err(|e| e.to_string())?;
                std::fs::rename(&tt, &tp).map_err(|e| e.to_string())?;
                std::fs::rename(&mt, &mp).map_err(|e| e.to_string())?;
                let it = ip.with_extension("meta.tmp");
                let (th, mh) = (hash_of(&tp)?, hash_of(&mp)?);
                std::fs::write(&it, format!("{want}\nmax={max_tok}\ntok={th}\nmask={mh}\n"))
                    .map_err(|e| e.to_string())?;
                std::fs::rename(&it, &ip).map_err(|e| e.to_string())?;
                max_tok
            }
        };
        let (tm, mm) = (map_file(&tp)?, map_file(&mp)?);
        if tm.len() != n * tw || mm.len() != n * mb {
            return Err("cache size mismatch".into());
        }
        // Each attempt reads one record at a random place: no read-ahead beyond the pages it touches.
        #[cfg(unix)]
        {
            let _ = tm.advise(memmap2::Advice::Random);
            let _ = mm.advise(memmap2::Advice::Random);
        }
        Ok(Dataset {
            t: context,
            tok: Store::Mapped(tm, std::marker::PhantomData),
            mask: Store::Mapped(mm, std::marker::PhantomData),
            max_tok,
            id: std::sync::OnceLock::new(),
        })
    }

    fn parse_file(bytes: &[u8], context: usize) -> Result<Dataset, String> {
        let mb = (context + 1).div_ceil(8);
        let rec = 2 * (context + 1) + mb;
        if bytes.is_empty() || !bytes.len().is_multiple_of(rec) {
            return Err(format!("lane file size {} is not a multiple of the record size {rec}", bytes.len()));
        }
        let n = bytes.len() / rec;
        if n > i32::MAX as usize {
            return Err("too many records".into());
        }
        let mut tok = Vec::with_capacity(n * (context + 1));
        let mut mask = Vec::with_capacity(n * mb);
        for r in bytes.chunks_exact(rec) {
            tok.extend(r[..2 * (context + 1)].as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)));
            mask.extend_from_slice(&r[2 * (context + 1)..]);
        }
        Ok(Dataset::new(context, tok, mask))
    }

    /// The test dataset of the vectors (the integer NeuralHash rules; also used by regtest).
    pub fn test(profile: &Profile, records: usize) -> Dataset {
        let (t, v) = (profile.context(), profile.vocab());
        let mb = (t + 1).div_ceil(8);
        let key = *blake3::hash(b"nb-test-dataset").as_bytes();
        let ks = keystream(&key, 2 * records * (t + 1));
        let mut tok = Vec::with_capacity(records * (t + 1));
        let mut mask = vec![0u8; records * mb];
        for r in 0..records {
            for i in 0..=t {
                let o = 2 * (r * (t + 1) + i);
                tok.push((u16::from_le_bytes([ks[o], ks[o + 1]]) as usize % v) as u16);
                // Every mask bit is 1, except record 3 (odd bits only) and record 5 (none).
                if r != 5 && (r != 3 || i % 2 == 1) {
                    mask[r * mb + i / 8] |= 1 << (i % 8);
                }
            }
        }
        Dataset::new(t, tok, mask)
    }

    pub fn records(&self) -> usize {
        self.tok.as_slice().len() / (self.t + 1)
    }

    /// The lane-file bytes of this dataset (the inverse of [`Dataset::from_file`]).
    pub fn to_file(&self) -> Vec<u8> {
        let mb = (self.t + 1).div_ceil(8);
        let mut out = Vec::with_capacity(self.records() * (2 * (self.t + 1) + mb));
        for r in 0..self.records() {
            for &x in &self.tok.as_slice()[r * (self.t + 1)..(r + 1) * (self.t + 1)] {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out.extend_from_slice(&self.mask.as_slice()[r * mb..(r + 1) * mb]);
        }
        out
    }

    /// `BLAKE3` of the lane-file bytes: the hash genesis pins and the work service names.
    pub fn id(&self) -> [u8; 32] {
        *self.id.get_or_init(|| {
            // Hashed record by record, in file order, without building the whole file in memory.
            let mut h = blake3::Hasher::new();
            let mb = (self.t + 1).div_ceil(8);
            let mut rec = Vec::with_capacity(2 * (self.t + 1) + mb);
            for r in 0..self.records() {
                rec.clear();
                for &x in &self.tok.as_slice()[r * (self.t + 1)..(r + 1) * (self.t + 1)] {
                    rec.extend_from_slice(&x.to_le_bytes());
                }
                rec.extend_from_slice(&self.mask.as_slice()[r * mb..(r + 1) * mb]);
                h.update(&rec);
            }
            *h.finalize().as_bytes()
        })
    }

    fn raw(&self) -> NhDataset {
        NhDataset {
            n: self.records() as c_int,
            t: self.t as c_int,
            tok: self.tok.as_slice().as_ptr(),
            mask: self.mask.as_slice().as_ptr(),
        }
    }

    /// Calls `f` with the C view of the dataset (valid only during the call), for the device library.
    #[cfg(any(feature = "cuda", feature = "cuda-emu"))]
    pub(crate) fn with_raw<R>(&self, f: impl FnOnce(*const c_void) -> R) -> R {
        let ds = self.raw();
        f((&ds as *const NhDataset).cast())
    }

    /// Context length of the records.
    pub fn context(&self) -> usize {
        self.t
    }
}

/// The residual exponent after a model step whose attempts ran with `res_e_old` and had largest `hmax`
/// (the integer NeuralHash rules).
pub fn res_e_next(res_e_old: i32, hmax: i64, res_e_min: i32) -> i32 {
    // SAFETY: a pure integer function of its arguments.
    unsafe { nh_res_e_next(res_e_old, hmax, res_e_min) }
}

/// A model state `M(B)`: W16, M32 and GEXP for every tensor of its profile, and the residual exponent `res_e`.
pub struct State {
    profile: Arc<Profile>,
    raw: Box<NhState>,
    backing: Option<memmap2::MmapMut>,
}

// SAFETY: the state owns its arrays; `&State` is only read (attempts), `&mut State` is needed to write (step).
unsafe impl Send for State {}
// SAFETY: as above.
unsafe impl Sync for State {}

impl Drop for State {
    fn drop(&mut self) {
        if self.backing.is_some() {
            return;
        } // the mapping owns the arrays
        // SAFETY: `raw` was allocated by `nh_state_alloc` and is freed once.
        unsafe { nh_state_free(&mut *self.raw) };
    }
}

impl Clone for State {
    fn clone(&self) -> State {
        let mut s = if self.is_weights_only() {
            State::alloc_weights(self.profile.clone())
        } else {
            State::alloc(self.profile.clone())
        };
        // SAFETY: both states are allocated for the same profile; growth to the same profile is a copy.
        let rc = unsafe { nh_state_grow(&mut *s.raw, &*self.raw) };
        assert_eq!(rc, 0, "copying a state failed");
        s
    }
}

impl State {
    fn alloc(profile: Arc<Profile>) -> State {
        let mut raw: Box<NhState> = zeroed_box();
        // SAFETY: `profile.raw` is a parsed profile kept alive by the `Arc` stored next to `raw`.
        unsafe { nh_state_alloc(&mut *raw, &*profile.raw) };
        State { profile, raw, backing: None }
    }

    fn alloc_weights(profile: Arc<Profile>) -> State {
        if let Some(dir) = std::env::var_os("NB_LEDGER_CACHE_DIR") {
            return ledger_cache::allocate(profile, Path::new(&dir))
                .unwrap_or_else(|e| ledger_cache::fatal("allocate", e));
        }
        let mut raw: Box<NhState> = zeroed_box();
        // SAFETY: as in `alloc`; the C function leaves every M32 pointer null.
        unsafe { nh_state_alloc_weights(&mut *raw, &*profile.raw) };
        State { profile, raw, backing: None }
    }

    /// Whether this is a weights-only state (a ledger node, the node rules): no M32, so no model step and no
    /// `model_root`; attempts, [`State::apply_update`], growth and `weights_root` work.
    pub fn is_weights_only(&self) -> bool {
        self.profile.tensors.first().is_some_and(|_| self.raw.m[0].is_null())
    }

    /// Whether the state lacks a resident weight buffer. Disk-backed weights
    /// have a valid mapping and can be checked like ordinary RAM weights.
    pub fn is_digest(&self) -> bool {
        self.profile.tensors.first().is_some_and(|_| self.raw.w[0].is_null())
    }

    /// A weights-only copy of this state (W16, GEXP, `res_e`, `u_last`; M32 dropped).
    pub fn weights_only(&self) -> State {
        let mut s = State::alloc_weights(self.profile.clone());
        // SAFETY: both states are allocated for the same profile; a weights-only destination copies no momentum.
        let rc = unsafe { nh_state_grow(&mut *s.raw, &*self.raw) };
        assert_eq!(rc, 0, "copying a state failed");
        s
    }

    /// An all-zero weights-only state of `profile`, to be filled with [`State::set_tensor`] (a ledger snapshot).
    pub fn empty_weights(profile: Arc<Profile>) -> State {
        State::alloc_weights(profile)
    }

    /// The initial state derived from the genesis id, with `res_e = RES_E_MIN`. GEXP is zero until
    /// [`State::calibrate`] runs.
    pub fn genesis(profile: Arc<Profile>, genesis_id: &[u8; 32]) -> State {
        let mut s = State::alloc(profile);
        // SAFETY: `s.raw` is allocated for its profile and `genesis_id` points to 32 bytes.
        unsafe { nh_state_init(&mut *s.raw, genesis_id.as_ptr()) };
        s
    }

    /// GEXP calibration on record 0 of `dataset`, lane 0.
    pub fn calibrate(&mut self, dataset: &Dataset) {
        assert_eq!(dataset.t, self.profile.context(), "dataset context differs from the profile");
        let ds = dataset.raw();
        // SAFETY: valid state and dataset (borrowed for the call); the C function writes only `gexp`.
        unsafe { nh_calibrate(&mut *self.raw, &ds) };
    }

    pub fn profile(&self) -> &Arc<Profile> {
        &self.profile
    }

    /// The C state, for the device library (the `cuda` module); valid while `self` lives and is not changed.
    #[cfg(any(feature = "cuda", feature = "cuda-emu"))]
    pub(crate) fn raw_ptr(&self) -> *const c_void {
        (&*self.raw as *const NhState).cast()
    }

    /// W16 of tensor `i` (empty on a model-free ledger node's digest placeholder, which holds no weights).
    pub fn weights(&self, i: usize) -> &[i16] {
        if self.raw.w[i].is_null() {
            return &[];
        }
        let n = self.profile.tensors[i].len();
        // SAFETY: `w[i]` holds `n` elements allocated by `nh_state_alloc` and owned by `self`.
        unsafe { std::slice::from_raw_parts(self.raw.w[i], n) }
    }

    /// M32 of tensor `i` (empty for a weights-only state).
    pub fn momentum(&self, i: usize) -> &[i32] {
        if self.raw.m[i].is_null() {
            return &[];
        }
        let n = self.profile.tensors[i].len();
        // SAFETY: `m[i]` holds `n` elements allocated by `nh_state_alloc` and owned by `self`.
        unsafe { std::slice::from_raw_parts(self.raw.m[i], n) }
    }

    pub fn gexp(&self, i: usize) -> i32 {
        self.raw.gexp[i]
    }

    /// The residual exponent `res_e` (the integer NeuralHash rules).
    pub fn res_e(&self) -> i32 {
        self.raw.res_e
    }

    /// `u_last` of tensor `i` (1.01): the update in {-1, 0, +1} the last model step applied to each weight.
    pub fn u_last(&self, i: usize) -> &[i8] {
        if self.raw.u[i].is_null() {
            return &[];
        }
        let n = self.profile.tensors[i].len();
        // SAFETY: `u[i]` holds `n` elements allocated by `nh_state_alloc` and owned by `self`.
        unsafe { std::slice::from_raw_parts(self.raw.u[i], n) }
    }

    /// Sets `u_last` of tensor `i` (reading a checkpoint). Fails when the length or a value is wrong.
    pub fn set_u_last(&mut self, i: usize, u: &[i8]) -> Result<(), String> {
        let len = self.profile.tensors.get(i).ok_or("tensor out of range")?.len();
        if u.len() != len || u.iter().any(|&x| !(-1..=1).contains(&x)) {
            return Err(format!("tensor {i}: bad u_last"));
        }
        // SAFETY: `u[i]` holds `len` elements owned by `self`, which is borrowed mutably.
        unsafe { std::slice::from_raw_parts_mut(self.raw.u[i], len) }.copy_from_slice(u);
        Ok(())
    }

    /// Sets the residual exponent (reading a checkpoint or a model frame; test vectors).
    pub fn set_res_e(&mut self, res_e: i32) {
        self.raw.res_e = res_e;
    }

    /// The test-vector state hash.
    pub fn vector_hash(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        // SAFETY: valid state; `out` has 32 bytes.
        unsafe { nh_state_hash(&*self.raw, out.as_mut_ptr()) };
        out
    }

    /// `weights_id`: `BLAKE3("nb-weights" || for each tensor: LE32(GEXP) || W16 as LE i16 || LE32(res_e))`. What an
    /// attempt reads of a state (M32 is not used), so the work service names the model a miner needs by it. Local, not
    /// consensus.
    pub fn weights_id(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"nb-weights");
        for i in 0..self.profile.tensors.len() {
            h.update(&self.gexp(i).to_le_bytes());
            let mut buf = [0u8; 8192];
            for part in self.weights(i).chunks(buf.len() / 2) {
                for (out, x) in buf.as_chunks_mut::<2>().0.iter_mut().zip(part) {
                    out.copy_from_slice(&x.to_le_bytes());
                }
                h.update(&buf[..part.len() * 2]);
            }
        }
        h.update(&self.res_e().to_le_bytes());
        *h.finalize().as_bytes()
    }

    /// A state with the given W16, GEXP and `res_e` and zero momentum (what a miner receives from the work service). Fails when
    /// the shapes do not match the profile.
    pub fn from_weights(
        profile: Arc<Profile>,
        weights: &[Vec<i16>],
        gexp: &[i32],
        res_e: i32,
    ) -> Result<State, String> {
        let n = profile.tensors.len();
        if weights.len() != n || gexp.len() != n {
            return Err("tensor count does not match the profile".into());
        }
        let mut s = State::alloc(profile);
        for i in 0..n {
            s.set_tensor(i, &weights[i], None, gexp[i])?;
        }
        s.set_res_e(res_e);
        Ok(s)
    }

    /// An all-zero state of `profile`, to be filled with [`State::set_tensor`] (reading a checkpoint).
    pub fn empty(profile: Arc<Profile>) -> State {
        State::alloc(profile)
    }

    /// Sets W16, optionally M32, and GEXP of tensor `i`. Fails when a length differs from the profile's.
    pub fn set_tensor(&mut self, i: usize, w: &[i16], m: Option<&[i32]>, gexp: i32) -> Result<(), String> {
        let len = self.profile.tensors.get(i).ok_or("tensor out of range")?.len();
        if w.len() != len || m.is_some_and(|m| m.len() != len) {
            return Err(format!("tensor {i}: wrong length (profile {len})"));
        }
        // SAFETY: `w[i]` and `m[i]` hold `len` elements allocated by `nh_state_alloc` and owned by `self`, which is
        // borrowed mutably.
        unsafe { std::slice::from_raw_parts_mut(self.raw.w[i], len) }.copy_from_slice(w);
        if let Some(m) = m
            && !self.raw.m[i].is_null()
        {
            // SAFETY: as above.
            unsafe { std::slice::from_raw_parts_mut(self.raw.m[i], len) }.copy_from_slice(m);
        }
        self.raw.gexp[i] = gexp;
        Ok(())
    }

    /// The state grown to `profile` (stack or lane split; a stack adds `clog2(L'/L)` to `res_e`).
    pub fn grow(&self, profile: Arc<Profile>) -> Result<State, String> {
        let mut s = if self.is_weights_only() { State::alloc_weights(profile) } else { State::alloc(profile) };
        // SAFETY: `s` is allocated for its profile and `self` is a valid state.
        let rc = unsafe { nh_state_grow(&mut *s.raw, &*self.raw) };
        if rc != 0 {
            return Err("the profiles do not match the stack or split mapping".into());
        }
        Ok(s)
    }

    /// One attempt with the profile's GCLIP.
    pub fn attempt(&self, dataset: &Dataset, key: &[u8; 32], lane: usize) -> Attempt {
        self.attempt_with(dataset, key, lane, self.profile.gclip())
    }

    /// One attempt with an explicit GCLIP (the `_s1` test vectors use 64).
    pub fn attempt_with(&self, dataset: &Dataset, key: &[u8; 32], lane: usize, gclip: i64) -> Attempt {
        self.attempt_opts(dataset, key, lane, gclip, false)
    }

    /// One attempt that also runs the test-vector checks of the integer NeuralHash rules (`dS` row sums, the
    /// superseded `δ` rule); slower, for the vectors only.
    pub fn attempt_checked(&self, dataset: &Dataset, key: &[u8; 32], lane: usize, gclip: i64) -> Attempt {
        self.attempt_opts(dataset, key, lane, gclip, true)
    }

    fn attempt_opts(&self, dataset: &Dataset, key: &[u8; 32], lane: usize, gclip: i64, check: bool) -> Attempt {
        assert!(lane < self.profile.lanes(), "lane {lane} out of range");
        assert_eq!(dataset.t, self.profile.context(), "dataset context differs from the profile");
        let ds = dataset.raw();
        let mut opts: Box<NhOpts> = zeroed_box();
        // SAFETY: `opts` is a valid, writable struct and the profile is alive.
        unsafe { nh_opts_default(&mut *opts, &*self.profile.raw) };
        opts.gclip = gclip;
        opts.check = check as c_int;
        let mut raw: Box<NhResult> = zeroed_box();
        // SAFETY: valid state, dataset (borrowed for the call), 32-byte key, options and a zeroed result struct.
        let rc = unsafe { nh_attempt_ex(&*self.raw, &ds, key.as_ptr(), lane as c_int, &*opts, &mut *raw) };
        assert_eq!(rc, 0, "nh_attempt failed");
        Attempt { raw, lens: self.profile.tensors.iter().map(TensorInfo::len).collect() }
    }

    /// One attempt through the C entry point `f` (the reference's `nh_attempt_ex`, or the fast CPU engine's copy of
    /// it) with GCLIP `gclip` and, when given, the binding `(level, nh_bsum pointer)`.
    ///
    /// # Safety
    /// `f` must have the reference's contract; a bound sum pointer must be a valid `nh_bsum` for the call.
    pub(crate) unsafe fn attempt_via(
        &self,
        f: AttemptFn,
        dataset: &Dataset,
        key: &[u8; 32],
        lane: usize,
        gclip: i64,
        bind: Option<(i32, *const c_void)>,
    ) -> Result<Attempt, String> {
        if lane >= self.profile.lanes() {
            return Err(format!("lane {lane} out of range"));
        }
        if dataset.t != self.profile.context() {
            return Err("dataset context differs from the profile".into());
        }
        let ds = dataset.raw();
        let mut opts: Box<NhOpts> = zeroed_box();
        // SAFETY: `opts` is a valid, writable struct and the profile is alive.
        unsafe { nh_opts_default(&mut *opts, &*self.profile.raw) };
        opts.gclip = gclip;
        if let Some((level, bsum)) = bind {
            opts.bind_level = level as c_int;
            opts.bsum = bsum;
        }
        let mut raw: Box<NhResult> = zeroed_box();
        // SAFETY: valid state, dataset (borrowed for the call), 32-byte key, options and a zeroed result struct; `f`
        // has the reference's contract (the caller's promise) and allocates the gradient arrays with malloc.
        let rc = unsafe { f(&*self.raw, &ds, key.as_ptr(), lane as c_int, &*opts, &mut *raw) };
        let a = Attempt { raw, lens: self.profile.tensors.iter().map(TensorInfo::len).collect() };
        if rc != 0 {
            return Err("the attempt failed".into());
        }
        Ok(a)
    }

    /// The model step with the summed gradients of a block's listed attempts, including the residual-exponent update
    /// from their `hmax` (the integer NeuralHash rules). A sum of no attempts leaves the state unchanged.
    pub fn step(&mut self, sum: &GradSum, hprime: u32, step_mul: i64) {
        self.step_with(sum, hprime, step_mul, RES_E_MIN);
    }

    /// [`State::step`] with an explicit `RES_E_MIN` (the `R_s2` test vectors use another value).
    pub fn step_with(&mut self, sum: &GradSum, hprime: u32, step_mul: i64, res_e_min: i32) {
        assert_eq!(sum.sums.len(), self.profile.tensors.len(), "gradient sum of another profile");
        assert!(!self.is_weights_only(), "a weights-only state cannot take a model step");
        let Some(res_e_old) = sum.res_e else { return };
        let ptrs: Vec<*const i64> =
            sum.sums.iter().map(|g| g.as_ref().map_or(std::ptr::null(), |v| v.as_ptr())).collect();
        let n = sum.count.clamp(1, i32::MAX as usize) as c_int;
        // SAFETY: one pointer per tensor, null or to a sum of that tensor's length, alive for the call.
        unsafe {
            nh_step_sum(
                &mut *self.raw,
                ptrs.as_ptr(),
                n,
                hprime.min(i32::MAX as u32) as c_int,
                step_mul,
                res_e_old,
                sum.hmax,
                res_e_min,
            )
        };
    }
}

/// The outcome of one attempt: the record, mask hash, digest, ticket and the clipped gradients.
pub struct Attempt {
    raw: Box<NhResult>,
    lens: Vec<usize>,
}

// SAFETY: the result owns its gradient arrays.
unsafe impl Send for Attempt {}

impl Drop for Attempt {
    fn drop(&mut self) {
        // SAFETY: the gradient arrays were allocated by `nh_attempt` and are freed once.
        unsafe { nh_result_free(&mut *self.raw) };
    }
}

impl Attempt {
    /// An attempt from a result that the device library filled (its gradient arrays, if any, allocated with
    /// `malloc` like the reference's, so `nh_result_free` releases them).
    #[cfg(any(feature = "cuda", feature = "cuda-emu"))]
    pub(crate) fn from_raw(raw: Box<NhResult>, profile: &Profile) -> Attempt {
        Attempt { raw, lens: profile.tensors.iter().map(TensorInfo::len).collect() }
    }
    pub fn record(&self) -> u32 {
        self.raw.j
    }
    pub fn mask_hash(&self) -> [u8; 32] {
        self.raw.mask_hash
    }
    pub fn digest(&self) -> [u8; 32] {
        self.raw.digest
    }
    /// `BLAKE3(digest ‖ key)`, compared with targets as a 256-bit little-endian integer.
    pub fn ticket(&self) -> [u8; 32] {
        self.raw.ticket
    }
    /// `res_e` of the state the attempt ran on.
    pub fn res_e(&self) -> i32 {
        self.raw.res_e
    }
    /// Largest pre-clip residual magnitude (in units of `2^res_e`), which sets the next state's `res_e`.
    pub fn hmax(&self) -> i64 {
        self.raw.hmax
    }
    /// Residual writes clipped at `RMAX` (diagnostic).
    pub fn rsat(&self) -> i64 {
        self.raw.rsat
    }
    /// Residual terms at `RTERM` (diagnostic).
    pub fn tsat(&self) -> i64 {
        self.raw.tsat
    }
    /// With [`State::attempt_checked`]: whether every `dS` row met the bound of the integer NeuralHash rules
    pub fn dsrow_ok(&self) -> bool {
        self.raw.dsrow_ok != 0
    }
    /// With [`State::attempt_checked`]: `max_i |r_i|`.
    pub fn rmax(&self) -> i64 {
        self.raw.rmax
    }
    /// With [`State::attempt_checked`]: rows that violate the bound under the superseded `δ' = dO16 · O16`.
    pub fn olddelta_fails(&self) -> i64 {
        self.raw.olddelta_fails
    }
    /// Clipped gradient of tensor `i`, or `None` for another lane's expert.
    pub fn grad(&self, i: usize) -> Option<&[i32]> {
        let p = self.raw.g[i];
        // SAFETY: a non-null `g[i]` holds the tensor's element count, allocated by `nh_attempt` and owned by `self`.
        (!p.is_null()).then(|| unsafe { std::slice::from_raw_parts(p, self.lens[i]) })
    }
}

/// Summed clipped gradients of a block's listed attempts, per tensor (`None` until an attempt touches it), with the
/// largest residual statistic `hmax` and the `res_e` of the state the attempts ran on (all on one state).
#[derive(Clone, Default)]
pub struct GradSum {
    sums: Vec<Option<Vec<i64>>>,
    count: usize,
    hmax: i64,
    res_e: Option<i32>,
}

impl GradSum {
    pub fn new(profile: &Profile) -> GradSum {
        GradSum { sums: vec![None; profile.tensors.len()], count: 0, hmax: 0, res_e: None }
    }

    fn note_state(&mut self, res_e: Option<i32>) {
        if let Some(r) = res_e {
            assert!(self.res_e.is_none_or(|x| x == r), "attempts of one step ran on states with different res_e");
            self.res_e = Some(r);
        }
    }

    pub fn add(&mut self, a: &Attempt) {
        self.note_state(Some(a.res_e()));
        self.hmax = self.hmax.max(a.hmax());
        for (i, s) in self.sums.iter_mut().enumerate() {
            if let Some(g) = a.grad(i) {
                let s = s.get_or_insert_with(|| vec![0; g.len()]);
                for (x, &y) in s.iter_mut().zip(g) {
                    *x += y as i64;
                }
            }
        }
        self.count += 1;
    }

    pub fn merge(&mut self, other: &GradSum) {
        self.note_state(other.res_e);
        self.hmax = self.hmax.max(other.hmax);
        for (s, o) in self.sums.iter_mut().zip(&other.sums) {
            if let Some(o) = o {
                let s = s.get_or_insert_with(|| vec![0; o.len()]);
                for (x, &y) in s.iter_mut().zip(o) {
                    *x += y;
                }
            }
        }
        self.count += other.count;
    }

    /// Number of attempts summed.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Largest `hmax` of the summed attempts.
    pub fn hmax(&self) -> i64 {
        self.hmax
    }

    /// A sum from its parts (the device library's running sum, read back by the `cuda` module; a sum received from a
    /// remote verifier).
    pub fn from_parts(sums: Vec<Option<Vec<i64>>>, count: usize, hmax: i64, res_e: Option<i32>) -> GradSum {
        GradSum { sums, count, hmax, res_e }
    }

    /// The per-tensor sums (`None`: no summed attempt touched that tensor), for sending a sum elsewhere.
    pub fn tensor_sums(&self) -> &[Option<Vec<i64>>] {
        &self.sums
    }

    /// The `res_e` of the state the summed attempts ran on (`None` before any attempt).
    pub fn res_e(&self) -> Option<i32> {
        self.res_e
    }

    /// Subtracts an attempt added before (reconciling a round's running sum with a block's exact list). `hmax` is not
    /// lowered: the caller sets it from the listed attempts' own values with [`GradSum::set_hmax`].
    pub fn sub(&mut self, a: &Attempt) {
        for (i, s) in self.sums.iter_mut().enumerate() {
            if let (Some(s), Some(g)) = (s.as_mut(), a.grad(i)) {
                for (x, &y) in s.iter_mut().zip(g) {
                    *x -= y as i64;
                }
            }
        }
        self.count = self.count.saturating_sub(1);
    }

    /// Subtracts a sum added before (its entries and its count; `hmax` as for [`GradSum::sub`]).
    pub fn merge_neg(&mut self, other: &GradSum) {
        for (s, o) in self.sums.iter_mut().zip(&other.sums) {
            if let Some(o) = o {
                let s = s.get_or_insert_with(|| vec![0; o.len()]);
                for (x, &y) in s.iter_mut().zip(o) {
                    *x -= y;
                }
            }
        }
        self.count = self.count.saturating_sub(other.count);
    }

    /// Sets `hmax` (the largest of the summed attempts', which the caller keeps per attempt).
    pub fn set_hmax(&mut self, hmax: i64) {
        self.hmax = hmax;
    }

    /// A BLAKE3 of everything the step reads: which tensors are touched, their sums, the count and `hmax`. Two sums
    /// with the same fingerprint step a model the same way (an audit of a device's running sum compares it).
    pub fn fingerprint(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"nb-gradsum");
        h.update(&(self.count as u64).to_le_bytes());
        h.update(&self.hmax.to_le_bytes());
        for s in &self.sums {
            match s {
                None => {
                    h.update(&[0]);
                }
                Some(v) => {
                    h.update(&[1]);
                    h.update(&(v.len() as u64).to_le_bytes());
                    for x in v {
                        h.update(&x.to_le_bytes());
                    }
                }
            }
        }
        *h.finalize().as_bytes()
    }

    /// Drops the sums of the tensors `keep` says no listed attempt touches (a lane expert whose lane lists no share
    /// after a round's running sum is reconciled with a block's list): the step must see them untouched, not zero.
    pub fn retain_tensors(&mut self, keep: impl Fn(usize) -> bool) {
        for (i, s) in self.sums.iter_mut().enumerate() {
            if !keep(i) {
                *s = None;
            }
        }
    }
}

pub mod bind;
pub mod eval;
mod ledger_cache;
pub mod roots;
pub mod vectors;

#[cfg(test)]
mod tests;
