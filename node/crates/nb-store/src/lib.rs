// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Block store: an append-only log of blocks, an append-only index of
//! chain events and an append-only log of block work. Consensus does not depend on the
//! storage format; the store only has to return what it was given.
//!
//! The files hold records
//! `magic u32 | length u32 | payload | checksum u32`, all little-endian, where
//! the checksum is the first four bytes of BLAKE3(payload). It detects torn
//! and damaged writes; it is not an authentication code. Every append is
//! synced before the call returns, so a crash leaves at most one torn record
//! at the end of a file, possibly followed or replaced by zero bytes (a file system may extend the file before the
//! data reaches the disk). Opening the store drops that tail and keeps every
//! complete record before it. A bad record that is not the last one is
//! reported as corruption for blocks; for the index it triggers a rebuild.
//!
//! The log holds every accepted block, side branches included. Only each block's parent, bits and record offset stay
//! in memory; bodies are read from the log on demand, so memory does not grow with the blocks' size. The index
//! records the connect and disconnect events that produced the best chain.
//! A connect event also carries the cumulative work of the new tip. The value is recomputed on every read
//! and must match, so a damaged value cannot change the chain. If the index is
//! missing or inconsistent, it is rebuilt from the log by following parent
//! links.
//!
//! Work is consensus chainwork (the consensus rules): `work(target) + min(share work, 1.25 work(target))`. The share
//! part needs the chain state (each listed share's target), so the caller records each block's work with
//! [`BlockStore::record_work`] (`work.dat`) once it has checked the block; a block without a record counts its header
//! work alone, a lower bound. A recorded value outside `[work(target), 2.25 work(target)]` is ignored.
//! `open` chooses the tip with the most cumulative work, never the one
//! with the most blocks. The store knows no chain rule, so a caller that
//! checks blocks uses `open_unresolved`, reads the tips with `candidate_tips`
//! and names the chain it accepts with `set_chain`.
//!
//! `BlockStore` has no internal locking beyond its read handle; callers serialise access.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use nb_chain::{Block, Work};

/// Record magic for a block: the bytes "BLK1" read as a little-endian u32.
const BLOCK_MAGIC: u32 = u32::from_le_bytes(*b"BLK1");
/// Record magic for an index event: the bytes "IDX1".
const INDEX_MAGIC: u32 = u32::from_le_bytes(*b"IDX1");
/// Record magic for a block's work: the bytes "WRK1".
const WORK_MAGIC: u32 = u32::from_le_bytes(*b"WRK1");
/// Upper bound of a block record payload in bytes: 4 MiB (4,194,304). A block is at most `MAX_BLOCK_BYTES` =
/// 4,000,000 bytes (the consensus rules); a larger limit needs a larger bound here (the format stays).
const MAX_BLOCK_PAYLOAD: u32 = 4 * 1024 * 1024;
/// A connect event in bytes: event byte, block id (32), cumulative work (32,
/// little-endian 256-bit).
const CONNECT_PAYLOAD: u32 = 65;
/// A disconnect event: the event byte and the block id.
const DISCONNECT_PAYLOAD: u32 = 33;
/// A work record: block id (32) and the block's work (32, little-endian 256-bit).
const WORK_PAYLOAD: u32 = 64;
/// Magic and length fields before the payload, in bytes.
const RECORD_HEADER: u64 = 8;

/// First payload byte of a connect event in the index.
pub const EVENT_CONNECT: u8 = 1;
/// First payload byte of a disconnect event in the index.
pub const EVENT_DISCONNECT: u8 = 2;

#[derive(Debug)]
pub enum StoreError {
    Io(io::Error),
    /// A record or event violates the format or the chain rules of the store.
    Corrupt(String),
    /// The index or a parent link names a block that is not in the log.
    MissingBlock([u8; 32]),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::Io(e) => write!(f, "store io: {e}"),
            StoreError::Corrupt(e) => write!(f, "store corrupt: {e}"),
            StoreError::MissingBlock(id) => {
                write!(f, "store: block {} is indexed but absent", hex(id))
            }
        }
    }
}

impl std::error::Error for StoreError {}

impl From<io::Error> for StoreError {
    fn from(e: io::Error) -> Self {
        StoreError::Io(e)
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn checksum(payload: &[u8]) -> u32 {
    let h = blake3::hash(payload);
    u32::from_le_bytes(h.as_bytes()[..4].try_into().unwrap())
}

/// Appends one record at the end and syncs it. The record is built in one
/// buffer and written with one call so that a crash tears at most this record.
fn write_record(file: &mut File, magic: u32, payload: &[u8]) -> io::Result<()> {
    file.seek(SeekFrom::End(0))?;
    let mut out = Vec::with_capacity(12 + payload.len());
    out.extend_from_slice(&magic.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    out.extend_from_slice(&checksum(payload).to_le_bytes());
    file.write_all(&out)?;
    file.sync_data()
}

/// Reads one record header. `None` means a clean end of file.
fn read_header(file: &mut File) -> io::Result<Option<(u32, u32)>> {
    let mut buf = [0u8; 8];
    match file.read_exact(&mut buf) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    Ok(Some((u32::from_le_bytes(buf[..4].try_into().unwrap()), u32::from_le_bytes(buf[4..].try_into().unwrap()))))
}

/// True when every byte of the file from `offset` to its end is zero (a torn tail of a file system that extended the
/// file before writing the data).
fn rest_is_zero(file: &mut File, offset: u64) -> io::Result<bool> {
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            return Ok(true);
        }
        if buf[..n].iter().any(|&b| b != 0) {
            return Ok(false);
        }
    }
}

/// What a scan of a record file found.
struct Scan {
    /// Offset just past the last complete record.
    good_end: u64,
    /// True when the file ended in a partial record that was ignored.
    truncated: bool,
}

/// Cuts the file at `offset` (the start of a torn record) and syncs.
fn truncate_to(file: &mut File, offset: u64) -> io::Result<()> {
    file.set_len(offset)?;
    file.seek(SeekFrom::Start(offset))?;
    file.sync_all()
}

/// What the store keeps in memory of a block: its parent, its bits and where its record starts.
#[derive(Clone, Copy, Debug)]
struct Entry {
    parent: [u8; 32],
    bits: u32,
    offset: u64,
}

/// One run of validated disconnect records at startup. A following
/// connect proves a replacement started, not when the original switch ended.
#[derive(Debug)]
pub struct StartupFork {
    pub sequence: u64,
    pub old: [u8; 32],
    pub base: u32,
    pub first: Option<[u8; 32]>,
}
type Forks = std::collections::VecDeque<StartupFork>;

/// The block log and the chain index of one data directory (`blocks.dat`,
/// `index.dat`, `work.dat`). Blocks are read from the log on demand.
pub struct BlockStore {
    startup_forks: Forks,
    lost_history: bool,
    dir: PathBuf,
    blocks_file: File,
    /// A second handle on `blocks.dat` for reads (`&self` methods).
    reader: Mutex<File>,
    /// `None` until `set_chain` when the index has to be rebuilt.
    index_file: Option<File>,
    work_file: File,
    entries: BTreeMap<[u8; 32], Entry>,
    /// The recorded work of each block (consensus chainwork contribution), when the caller recorded it.
    recorded: BTreeMap<[u8; 32], Work>,
    /// Ids of the best chain, genesis first.
    chain: Vec<[u8; 32]>,
    /// Cumulative work per best-chain block, parallel to `chain`.
    chain_work: Vec<Work>,
}

impl BlockStore {
    /// Opens or creates the store in `dir`: repairs torn tails and rebuilds
    /// the index when it is missing or inconsistent, on the tip with the most
    /// cumulative work. Errors on a damaged block record that is not the last
    /// one, and on blocks whose parent is absent from the log.
    pub fn open(dir: impl AsRef<Path>) -> Result<BlockStore, StoreError> {
        let mut store = BlockStore::open_unresolved(dir)?;
        if store.needs_chain() {
            let (tip, _) = store.candidate_tips()?.into_iter().next().ok_or(StoreError::Corrupt("no tip".into()))?;
            store.set_chain(&tip)?;
        }
        Ok(store)
    }

    /// As `open`, except that a missing or inconsistent index is left as it
    /// is: the store has no best chain, `needs_chain` is true, and the caller
    /// names the chain with `set_chain`, which writes the index.
    pub fn open_unresolved(dir: impl AsRef<Path>) -> Result<BlockStore, StoreError> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        let block_path = dir.join("blocks.dat");
        let index_path = dir.join("index.dat");
        let work_path = dir.join("work.dat");

        let mut blocks_file =
            OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&block_path)?;
        let mut index_file =
            OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&index_path)?;
        let mut work_file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&work_path)?;

        let mut entries = BTreeMap::new();
        let block_scan = scan_blocks(&mut blocks_file, &mut entries)?;
        if block_scan.truncated {
            blocks_file.set_len(block_scan.good_end)?;
            blocks_file.seek(SeekFrom::End(0))?;
            blocks_file.sync_all()?;
        }
        let reader = Mutex::new(OpenOptions::new().read(true).open(&block_path)?);
        let recorded = scan_works(&mut work_file, &entries)?;

        let mut chain = Vec::new();
        let mut chain_work = Vec::new();
        // Any index error, including I/O, selects the rebuild: the log is the
        // source of truth.
        let mut startup_forks = Forks::new();
        let index_ok =
            scan_index(&mut startup_forks, &mut index_file, &entries, &recorded, &mut chain, &mut chain_work)
                .unwrap_or(false);
        // An empty index next to a non-empty log (index deleted) also rebuilds.
        let needs_rebuild = !index_ok || chain.is_empty() && !entries.is_empty();
        let index_file = if needs_rebuild {
            startup_forks.clear();
            chain.clear();
            chain_work.clear();
            None
        } else {
            Some(index_file)
        };

        Ok(BlockStore {
            startup_forks,
            lost_history: needs_rebuild,
            dir,
            blocks_file,
            reader,
            index_file,
            work_file,
            entries,
            recorded,
            chain,
            chain_work,
        })
    }

    /// True when the index was missing or inconsistent and no chain was named yet.
    pub fn needs_chain(&self) -> bool {
        self.index_file.is_none()
    }

    /// The tips of the log, the one with the most cumulative work first.
    /// Ties break on the smaller block id, so
    /// the order does not depend on the file order. A tip is a block that no
    /// stored block names as parent; blocks whose ancestry does not reach a
    /// genesis block are ignored. Work is the recorded consensus work of each block (header work without a record).
    pub fn candidate_tips(&self) -> Result<Vec<([u8; 32], Work)>, StoreError> {
        let work = cumulative_work(&self.entries, &self.recorded)?;
        let parents: BTreeSet<[u8; 32]> = self.entries.values().map(|e| e.parent).collect();
        let mut tips: Vec<([u8; 32], Work)> = work.into_iter().filter(|(id, _)| !parents.contains(id)).collect();
        // The ids come in increasing order and the sort is stable: equal work keeps the smaller id first.
        tips.sort_by_key(|(_, work)| std::cmp::Reverse(*work));
        Ok(tips)
    }

    /// The ids of the chain that ends at `tip`, genesis first.
    pub fn chain_to(&self, tip: &[u8; 32]) -> Result<Vec<[u8; 32]>, StoreError> {
        let mut chain = Vec::new();
        let mut cur = *tip;
        loop {
            chain.push(cur);
            let entry = self.entries.get(&cur).ok_or(StoreError::MissingBlock(cur))?;
            if entry.parent == [0u8; 32] {
                break;
            }
            cur = entry.parent;
            // A hash cycle cannot occur; the bound only stops a corrupt log.
            if chain.len() > 10_000_000 {
                return Err(StoreError::Corrupt("parent cycle".into()));
            }
        }
        chain.reverse();
        Ok(chain)
    }

    /// Makes the chain that ends at `tip` the best chain and replaces the
    /// index by one connect event per block of it.
    pub fn set_chain(&mut self, tip: &[u8; 32]) -> Result<(), StoreError> {
        let chain = self.chain_to(tip)?;
        let mut chain_work = Vec::with_capacity(chain.len());
        let mut work = Work::ZERO;
        for id in &chain {
            work = work + work_of(id, &self.entries[id], &self.recorded)?;
            chain_work.push(work);
        }
        let index_path = self.dir.join("index.dat");
        // The old file is closed before the new one takes its name.
        mark_loss(&self.dir, chain.len().saturating_sub(1) as u32)?;
        self.startup_forks.clear();
        self.lost_history = true;
        self.index_file = None;
        write_index(&index_path, &chain, &chain_work)?;
        self.index_file = Some(OpenOptions::new().read(true).write(true).open(&index_path)?);
        self.chain = chain;
        self.chain_work = chain_work;
        Ok(())
    }

    /// Validated historical disconnect runs, newest 256, from opening this store only.
    pub fn startup_forks(&self) -> (&Forks, bool) {
        (&self.startup_forks, self.lost_history)
    }
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Height of the best tip; 0 for both an empty store and a genesis-only chain.
    pub fn height(&self) -> u32 {
        self.chain.len().saturating_sub(1) as u32
    }

    pub fn chain_ids(&self) -> &[[u8; 32]] {
        &self.chain
    }

    /// The best chain in order, genesis first, read from the log.
    pub fn chain_blocks(&self) -> Result<Vec<Block>, StoreError> {
        let mut out = Vec::with_capacity(self.chain.len());
        for id in &self.chain {
            out.push(self.read_block(id)?);
        }
        Ok(out)
    }

    /// The block `id`, read from the log (`None` when it is not stored or cannot be read back).
    pub fn block(&self, id: &[u8; 32]) -> Option<Block> {
        self.read_block(id).ok()
    }

    /// The block `id`, read from the log.
    pub fn read_block(&self, id: &[u8; 32]) -> Result<Block, StoreError> {
        let entry = self.entries.get(id).ok_or(StoreError::MissingBlock(*id))?;
        let mut guard = self.reader.lock().unwrap_or_else(|e| e.into_inner());
        let file: &mut File = &mut guard;
        file.seek(SeekFrom::Start(entry.offset))?;
        let (magic, len) = read_header(file)?.ok_or(StoreError::Corrupt("block record past the end".into()))?;
        if magic != BLOCK_MAGIC || len > MAX_BLOCK_PAYLOAD {
            return Err(StoreError::Corrupt(format!("block record at offset {}", entry.offset)));
        }
        let mut payload = vec![0u8; len as usize];
        file.read_exact(&mut payload)?;
        let mut sum = [0u8; 4];
        file.read_exact(&mut sum)?;
        if u32::from_le_bytes(sum) != checksum(&payload) {
            return Err(StoreError::Corrupt(format!("block checksum at offset {}", entry.offset)));
        }
        let block = Block::decode(&payload).map_err(|e| StoreError::Corrupt(format!("block: {e}")))?;
        if block.id() != *id {
            return Err(StoreError::Corrupt(format!("block at offset {} has another id", entry.offset)));
        }
        Ok(block)
    }

    pub fn contains(&self, id: &[u8; 32]) -> bool {
        self.entries.contains_key(id)
    }

    pub fn block_count(&self) -> usize {
        self.entries.len()
    }

    /// Every block in the log, connected or not, in id order, read one at a time (a block that cannot be read back
    /// is skipped; open checked every record).
    pub fn all_blocks(&self) -> impl Iterator<Item = Block> + '_ {
        self.entries.keys().filter_map(|id| self.read_block(id).ok())
    }

    /// Byte offset of the block's record in `blocks.dat`.
    pub fn offset(&self, id: &[u8; 32]) -> Option<u64> {
        self.entries.get(id).map(|e| e.offset)
    }

    /// The recorded work of a block (its contribution to chainwork), if the caller recorded one.
    pub fn recorded_work(&self, id: &[u8; 32]) -> Option<Work> {
        self.recorded.get(id).copied()
    }

    /// Records the consensus work of a block that the caller checked (the consensus rules: its target's work plus
    /// the capped work of its listed shares), before `connect` or `put_block` of it. A value outside
    /// `[work(target), 2.25 work(target)]` of the block's bits is refused.
    pub fn record_work(&mut self, block: &Block, work: Work) -> Result<(), StoreError> {
        let id = block.id();
        if self.recorded.get(&id) == Some(&work) {
            return Ok(());
        }
        let header = Work::of_bits(block.header.bits).map_err(|e| StoreError::Corrupt(format!("block bits: {e}")))?;
        if !work_in_range(header, work) {
            return Err(StoreError::Corrupt("block work outside its target's range".into()));
        }
        let mut payload = [0u8; WORK_PAYLOAD as usize];
        payload[..32].copy_from_slice(&id);
        payload[32..].copy_from_slice(&work.to_le_bytes());
        write_record(&mut self.work_file, WORK_MAGIC, &payload)?;
        self.recorded.insert(id, work);
        Ok(())
    }

    /// Appends a block to the log without touching the index (a side branch
    /// block). Returns true when it was written, false when already stored.
    pub fn put_block(&mut self, block: &Block) -> Result<bool, StoreError> {
        let id = block.id();
        if self.entries.contains_key(&id) {
            return Ok(false);
        }
        let bytes = block.encode();
        let offset = self.blocks_file.metadata()?.len();
        write_record(&mut self.blocks_file, BLOCK_MAGIC, &bytes)?;
        self.entries.insert(id, Entry { parent: block.header.parent, bits: block.header.bits, offset });
        Ok(true)
    }

    /// Writes the block, then the connect event that extends the best chain
    /// with the new tip's cumulative work. The order matters: a crash between
    /// the two leaves a side block, never an event for a missing block. The
    /// block must extend the current tip (the genesis block the empty chain);
    /// consensus validity is checked by the caller.
    pub fn connect(&mut self, block: &Block) -> Result<(), StoreError> {
        let id = block.id();
        let parent_ok = match self.chain.last() {
            Some(tip) => block.header.parent == *tip,
            None => block.header.parent == [0u8; 32],
        };
        if !parent_ok {
            return Err(StoreError::Corrupt("connect event does not extend the chain".into()));
        }
        let entry = Entry { parent: block.header.parent, bits: block.header.bits, offset: 0 };
        let work = self.chain_work.last().copied().unwrap_or(Work::ZERO) + work_of(&id, &entry, &self.recorded)?;
        self.put_block(block)?;
        self.append_connect(&id, work)?;
        self.chain.push(id);
        self.chain_work.push(work);
        Ok(())
    }

    /// Records that the tip `id` left the best chain. The block stays in the
    /// log; anything other than the tip is an error.
    pub fn disconnect(&mut self, id: &[u8; 32]) -> Result<(), StoreError> {
        if self.chain.last() != Some(id) {
            return Err(StoreError::Corrupt("disconnect event is not the tip".into()));
        }
        self.append_disconnect(id)?;
        self.chain.pop();
        self.chain_work.pop();
        Ok(())
    }

    fn append_connect(&mut self, id: &[u8; 32], work: Work) -> Result<(), StoreError> {
        write_record(self.index()?, INDEX_MAGIC, &connect_payload(id, work))?;
        Ok(())
    }

    fn index(&mut self) -> Result<&mut File, StoreError> {
        self.index_file.as_mut().ok_or(StoreError::Corrupt("the store has no best chain yet".into()))
    }

    fn append_disconnect(&mut self, id: &[u8; 32]) -> Result<(), StoreError> {
        let mut payload = [0u8; DISCONNECT_PAYLOAD as usize];
        payload[0] = EVENT_DISCONNECT;
        payload[1..].copy_from_slice(id);
        write_record(self.index()?, INDEX_MAGIC, &payload)?;
        Ok(())
    }
}

/// True when `work` lies in `[header, header + 1.25 header]`: the target's work plus at most the share cap.
fn work_in_range(header: Work, work: Work) -> bool {
    work >= header && work <= Work::block_work(header, Work([u64::MAX; 4]))
}

/// Work of one block: its recorded consensus work, or `floor(2^256 / (target + 1))` at its `bits` without a record.
fn work_of(id: &[u8; 32], entry: &Entry, recorded: &BTreeMap<[u8; 32], Work>) -> Result<Work, StoreError> {
    if let Some(w) = recorded.get(id) {
        return Ok(*w);
    }
    Work::of_bits(entry.bits).map_err(|e| StoreError::Corrupt(format!("block bits: {e}")))
}

/// Connect event payload: event byte, block id, cumulative work.
fn connect_payload(id: &[u8; 32], work: Work) -> [u8; CONNECT_PAYLOAD as usize] {
    let mut payload = [0u8; CONNECT_PAYLOAD as usize];
    payload[0] = EVENT_CONNECT;
    payload[1..33].copy_from_slice(id);
    payload[33..].copy_from_slice(&work.to_le_bytes());
    payload
}

/// Reads every complete block record and keeps its parent, bits and offset. An incomplete record at the
/// end of the file, one whose checksum fails and that ends the file, or a tail of zero bytes is a torn write
/// (`truncated`). A bad magic followed by other data, an oversize length that fits in the
/// file, a bad checksum in the middle, or an undecodable payload is an error.
/// A block that appears twice keeps its first copy.
fn scan_blocks(file: &mut File, entries: &mut BTreeMap<[u8; 32], Entry>) -> Result<Scan, StoreError> {
    file.seek(SeekFrom::Start(0))?;
    let len = file.metadata()?.len();
    let mut offset = 0u64;
    loop {
        if offset == len {
            return Ok(Scan { good_end: offset, truncated: false });
        }
        if len - offset < 8 {
            return Ok(Scan { good_end: offset, truncated: true });
        }
        file.seek(SeekFrom::Start(offset))?;
        let Some((magic, payload_len)) = read_header(file)? else {
            return Ok(Scan { good_end: offset, truncated: true });
        };
        if magic != BLOCK_MAGIC {
            if rest_is_zero(file, offset)? {
                return Ok(Scan { good_end: offset, truncated: true });
            }
            return Err(StoreError::Corrupt(format!("bad block magic at offset {offset}")));
        }
        // Check the length before allocating: it is read from the file.
        if payload_len > MAX_BLOCK_PAYLOAD {
            if offset + RECORD_HEADER + payload_len as u64 + 4 > len {
                return Ok(Scan { good_end: offset, truncated: true });
            }
            return Err(StoreError::Corrupt(format!("block length {payload_len} out of range")));
        }
        let record_end = offset + RECORD_HEADER + payload_len as u64 + 4;
        if record_end > len {
            return Ok(Scan { good_end: offset, truncated: true });
        }
        let mut payload = vec![0u8; payload_len as usize];
        file.read_exact(&mut payload).map_err(|e| StoreError::Corrupt(format!("short block payload: {e}")))?;
        let mut sum = [0u8; 4];
        file.read_exact(&mut sum).map_err(|e| StoreError::Corrupt(format!("short block checksum: {e}")))?;
        if u32::from_le_bytes(sum) != checksum(&payload) {
            if record_end == len || rest_is_zero(file, record_end)? {
                return Ok(Scan { good_end: offset, truncated: true });
            }
            return Err(StoreError::Corrupt(format!("block checksum at offset {offset}")));
        }
        let block =
            Block::decode(&payload).map_err(|e| StoreError::Corrupt(format!("block at offset {offset}: {e}")))?;
        let id = block.id();
        entries.entry(id).or_insert(Entry { parent: block.header.parent, bits: block.header.bits, offset });
        offset = record_end;
    }
}

/// Reads the work records of blocks in the log. A torn or damaged record ends the scan (the file is cut there): the
/// blocks after it count their header work until recorded again. A value outside its block's range is ignored.
fn scan_works(file: &mut File, entries: &BTreeMap<[u8; 32], Entry>) -> Result<BTreeMap<[u8; 32], Work>, StoreError> {
    let mut out = BTreeMap::new();
    file.seek(SeekFrom::Start(0))?;
    let len = file.metadata()?.len();
    let mut offset = 0u64;
    let record = RECORD_HEADER + WORK_PAYLOAD as u64 + 4;
    while offset < len {
        let mut buf = [0u8; (8 + WORK_PAYLOAD + 4) as usize];
        let whole = len - offset >= record && {
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(&mut buf)?;
            u32::from_le_bytes(buf[..4].try_into().unwrap()) == WORK_MAGIC
                && u32::from_le_bytes(buf[4..8].try_into().unwrap()) == WORK_PAYLOAD
                && u32::from_le_bytes(buf[72..76].try_into().unwrap()) == checksum(&buf[8..72])
        };
        if !whole {
            truncate_to(file, offset)?;
            break;
        }
        let id: [u8; 32] = buf[8..40].try_into().unwrap();
        let work = Work::from_le_bytes(buf[40..72].try_into().unwrap());
        if let Some(e) = entries.get(&id)
            && let Ok(header) = Work::of_bits(e.bits)
            && work_in_range(header, work)
        {
            out.insert(id, work);
        }
        offset += record;
    }
    Ok(out)
}

/// Replays the index events, recomputing the cumulative work of every connect
/// from the blocks' work. Returns false when the file is not a valid event
/// log for these blocks (bad magic or length, damaged record that is not the
/// last, unknown block, wrong parent or work, disconnect of a non-tip), so
/// the caller rebuilds it. A torn last record is cut off and is not an error.
fn scan_index(
    forks: &mut Forks,
    file: &mut File,
    entries: &BTreeMap<[u8; 32], Entry>,
    recorded: &BTreeMap<[u8; 32], Work>,
    chain: &mut Vec<[u8; 32]>,
    chain_work: &mut Vec<Work>,
) -> Result<bool, StoreError> {
    file.seek(SeekFrom::Start(0))?;
    let len = file.metadata()?.len();
    let mut offset = 0u64;
    loop {
        if offset == len {
            return Ok(true);
        }
        if len - offset < 8 {
            truncate_to(file, offset)?;
            return Ok(true);
        }
        file.seek(SeekFrom::Start(offset))?;
        let Some((magic, payload_len)) = read_header(file)? else {
            truncate_to(file, offset)?;
            return Ok(true);
        };
        if magic != INDEX_MAGIC {
            if rest_is_zero(file, offset)? {
                truncate_to(file, offset)?;
                return Ok(true);
            }
            return Ok(false);
        }
        if payload_len != CONNECT_PAYLOAD && payload_len != DISCONNECT_PAYLOAD {
            return Ok(false);
        }
        let record_end = offset + RECORD_HEADER + payload_len as u64 + 4;
        if record_end > len {
            truncate_to(file, offset)?;
            return Ok(true);
        }
        let mut payload = vec![0u8; payload_len as usize];
        file.read_exact(&mut payload)?;
        let mut sum = [0u8; 4];
        file.read_exact(&mut sum)?;
        if u32::from_le_bytes(sum) != checksum(&payload) {
            if record_end == len {
                truncate_to(file, offset)?;
                return Ok(true);
            }
            return Ok(false);
        }
        let id: [u8; 32] = payload[1..33].try_into().unwrap();
        match payload[0] {
            EVENT_CONNECT if payload_len == CONNECT_PAYLOAD => {
                let Some(entry) = entries.get(&id) else {
                    return Ok(false);
                };
                let parent_ok = match chain.last() {
                    Some(tip) => entry.parent == *tip,
                    None => entry.parent == [0u8; 32],
                };
                if !parent_ok {
                    return Ok(false);
                }
                let expected = chain_work.last().copied().unwrap_or(Work::ZERO) + work_of(&id, entry, recorded)?;
                let recorded_cum = Work::from_le_bytes(payload[33..65].try_into().unwrap());
                if recorded_cum != expected {
                    return Ok(false);
                }
                if let Some(e) = forks.back_mut()
                    && e.first.is_none()
                {
                    e.first = Some(id);
                }
                chain.push(id);
                chain_work.push(expected);
            }
            EVENT_DISCONNECT if payload_len == DISCONNECT_PAYLOAD => {
                if chain.pop() != Some(id) || chain_work.pop().is_none() {
                    return Ok(false);
                }
                let base = chain.len().saturating_sub(1) as u32;
                if let Some(e) = forks.back_mut()
                    && e.first.is_none()
                {
                    e.base = base;
                } else {
                    let sequence = forks.back().map_or(1, |e| e.sequence + 1);
                    if forks.len() == 256 {
                        forks.pop_front();
                    }
                    forks.push_back(StartupFork { sequence, old: id, base, first: None });
                }
            }
            _ => return Ok(false),
        }
        offset = record_end;
    }
}

/// The cumulative work of every block whose ancestry reaches a genesis block.
/// Memoised: each block's work is computed once from the nearest known
/// ancestor, so the pass is linear in the number of blocks.
fn cumulative_work(
    entries: &BTreeMap<[u8; 32], Entry>,
    recorded: &BTreeMap<[u8; 32], Work>,
) -> Result<BTreeMap<[u8; 32], Work>, StoreError> {
    let mut work: BTreeMap<[u8; 32], Work> = BTreeMap::new();
    'blocks: for id in entries.keys() {
        if work.contains_key(id) {
            continue;
        }
        let mut path = Vec::new();
        let mut cur = *id;
        let base;
        loop {
            if let Some(w) = work.get(&cur) {
                base = *w;
                break;
            }
            // A branch whose ancestry does not reach a genesis block has no
            // cumulative work and is never a candidate tip.
            let Some(entry) = entries.get(&cur) else { continue 'blocks };
            path.push(cur);
            if entry.parent == [0u8; 32] {
                base = Work::ZERO;
                break;
            }
            cur = entry.parent;
            // A hash cycle cannot occur; the bound only stops a corrupt log.
            if path.len() > 10_000_000 {
                return Err(StoreError::Corrupt("parent cycle".into()));
            }
        }
        let mut w = base;
        for p in path.iter().rev() {
            let entry = entries.get(p).ok_or(StoreError::MissingBlock(*p))?;
            w = w + work_of(p, entry, recorded)?;
            work.insert(*p, w);
        }
    }
    Ok(work)
}

/// Replaces the index by one connect event per chain block. Written to a
/// temporary file and renamed, so a crash leaves the old or the new index; the directory is synced after the rename
/// where the platform allows it, so the rename itself survives a crash.
fn write_index(path: &Path, chain: &[[u8; 32]], chain_work: &[Work]) -> Result<(), StoreError> {
    let tmp = path.with_extension("tmp");
    let mut file = OpenOptions::new().create(true).write(true).truncate(true).open(&tmp)?;
    for (id, work) in chain.iter().zip(chain_work) {
        write_record(&mut file, INDEX_MAGIC, &connect_payload(id, *work))?;
    }
    file.sync_all()?;
    drop(file);
    fs::rename(&tmp, path)?;
    sync_dir(path);
    Ok(())
}

/// Syncs the directory of `path` (a rename is durable only then); a no-op where directories cannot be opened.
#[cfg(unix)]
fn sync_dir(path: &Path) {
    if let Some(dir) = path.parent()
        && let Ok(d) = File::open(dir)
    {
        let _ = d.sync_all();
    }
}
#[cfg(not(unix))]
fn sync_dir(_path: &Path) {}

#[cfg(test)]
mod tests;

const LOSS: &str = "provenance-lost-v1";

// Write before replacing the index. A torn marker still signals uncertainty.
// Never replace the earliest evidence, even on another rebuild.
fn mark_loss(dir: &Path, height: u32) -> io::Result<()> {
    let path = dir.join(LOSS);
    match OpenOptions::new().write(true).create_new(true).open(&path) {
        Ok(mut file) => {
            let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs();
            let mut data = height.to_le_bytes().to_vec();
            data.extend_from_slice(&at.to_le_bytes());
            let digest = blake3::hash(&data);
            data.extend_from_slice(digest.as_bytes());
            file.write_all(&data)?;
            file.sync_all()?;
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            if !fs::symlink_metadata(&path)?.is_file() {
                return Err(io::Error::other("invalid provenance marker"));
            }
            OpenOptions::new().read(true).write(true).open(path)?.sync_all()?;
        }
        Err(e) => return Err(e),
    }
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    Ok(())
}

/// Missing is clean. Invalid or inaccessible is degraded with unknown details.
pub fn provenance_loss(dir: &Path) -> io::Result<Option<(u32, u64)>> {
    let path = dir.join(LOSS);
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid provenance marker");
    match fs::symlink_metadata(&path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Ok(meta) if meta.is_file() && meta.len() == 44 => {}
        Ok(_) => return Err(invalid()),
        Err(e) => return Err(e),
    }
    let mut data = [0; 44];
    File::open(path)?.read_exact(&mut data)?;
    if blake3::hash(&data[..12]).as_bytes() != &data[12..] {
        return Err(invalid());
    }
    Ok(Some((u32::from_le_bytes(data[..4].try_into().unwrap()), u64::from_le_bytes(data[4..12].try_into().unwrap()))))
}
