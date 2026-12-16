//! Pure-Rust LZ4-compressed Ahead-of-Time (`.amda-aot`) HSACO kernel bundle container,
//! embedded core runtime bundle loader, external `.amda-aot` pack discovery, and ELF fatbin scanner.

use crate::cache::sha256;
use crate::error::CompileError;
use crate::fatbin::{
    inspect_module_bytes, lz4_compress_block, lz4_decompress_block, unpack_fatbin, ExtractedInput,
    FATBIN_MAGIC,
};
use crate::llvm_toolchain::discover_amda_install_prefixes;
use crate::tier::CompileTier;
use amda_elf::IsaTarget;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// 9-byte file magic for `.amda-aot` v1 bundles.
pub const AOT_MAGIC: &[u8; 9] = b"AMDA_AOT\0";
/// Binary format version of `.amda-aot` containers.
pub const AOT_VERSION: u8 = 1;
const AOT_HEADER_BYTES: usize = 16;
const AOT_ENTRY_BYTES: usize = 52;

/// Embedded core AOT HSACO bundle compiled into `amda-compiler` (`<1 MB` LZ4-compressed).
pub static CORE_BUILTIN_AOT_BYTES: &[u8] = include_bytes!("../assets/core_builtin.amda-aot");

/// Computes the LLVM-independent 32-byte AOT lookup key for `(epoch, target, tier, source)`.
///
/// Matches [`crate::cache::ArtifactCache::compute_key`] when external LLVM is active (`llvm = 1`),
/// remaining invariant even when `AMDA_DISABLE_EXTERNAL_LLVM=1` or `llc` is absent at runtime.
pub fn compute_aot_key(epoch: &str, target: IsaTarget, tier: CompileTier, source: &[u8]) -> [u8; 32] {
    let mut buf = Vec::with_capacity(epoch.len() + 26 + source.len());
    buf.extend_from_slice(epoch.as_bytes());
    buf.push(0);
    buf.extend_from_slice(target.as_str().as_bytes());
    buf.push(0);
    buf.push(tier.as_tag());
    buf.push(0);
    if tier == CompileTier::Tier1Optimizing {
        buf.push(1u8);
        buf.push(0);
    }
    buf.extend_from_slice(source);
    sha256(&buf)
}

/// Parses a 64-character lowercase/uppercase hex digest into `[u8; 32]`.
pub fn parse_hex_key(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    let bytes = hex.as_bytes();
    for i in 0..32 {
        let hi = decode_nibble(bytes[2 * i])?;
        let lo = decode_nibble(bytes[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

const fn decode_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
struct AotIndexRecord {
    key: [u8; 32],
    elf_flags: u32,
    tier_tag: u8,
    payload_offset: u32,
    compressed_len: u32,
    uncompressed_len: u32,
}

enum AotBacking {
    Static(&'static [u8]),
    Owned(Vec<u8>),
}

impl AotBacking {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Static(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Parsed `.amda-aot` index supporting `O(log N)` random-access LZ4 HSACO decompression.
#[derive(Clone)]
pub struct AotIndex {
    records: Arc<Vec<AotIndexRecord>>,
    payload_start: usize,
    backing: Arc<AotBacking>,
}

impl AotIndex {
    /// Parses a static byte slice (zero heap copy of the compressed payload).
    pub fn from_static(bytes: &'static [u8]) -> Result<Self, CompileError> {
        Self::parse_inner(bytes, AotBacking::Static(bytes))
    }

    /// Parses an owned byte buffer read from an external `.amda-aot` file.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, CompileError> {
        let copy_ref: &[u8] = &bytes;
        let (records, payload_start) = Self::parse_records(copy_ref)?;
        Ok(Self {
            records: Arc::new(records),
            payload_start,
            backing: Arc::new(AotBacking::Owned(bytes)),
        })
    }

    fn parse_inner(bytes: &[u8], backing: AotBacking) -> Result<Self, CompileError> {
        let (records, payload_start) = Self::parse_records(bytes)?;
        Ok(Self {
            records: Arc::new(records),
            payload_start,
            backing: Arc::new(backing),
        })
    }

    fn parse_records(bytes: &[u8]) -> Result<(Vec<AotIndexRecord>, usize), CompileError> {
        if bytes.len() < AOT_HEADER_BYTES || &bytes[0..9] != AOT_MAGIC {
            return Err(CompileError::InvalidFatbin(
                "invalid .amda-aot bundle header magic".to_owned(),
            ));
        }
        if bytes[9] != AOT_VERSION {
            return Err(CompileError::InvalidFatbin(format!(
                "unsupported .amda-aot version {} (expected {AOT_VERSION})",
                bytes[9]
            )));
        }
        let count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let index_bytes = count
            .checked_mul(AOT_ENTRY_BYTES)
            .ok_or_else(|| CompileError::InvalidFatbin("AOT index size overflow".to_owned()))?;
        let payload_start = AOT_HEADER_BYTES
            .checked_add(index_bytes)
            .ok_or_else(|| CompileError::InvalidFatbin("AOT payload offset overflow".to_owned()))?;
        if bytes.len() < payload_start {
            return Err(CompileError::InvalidFatbin(
                "truncated .amda-aot index table".to_owned(),
            ));
        }
        let payload_total = bytes.len() - payload_start;
        let mut records = Vec::with_capacity(count);
        for i in 0..count {
            let base = AOT_HEADER_BYTES + i * AOT_ENTRY_BYTES;
            let rec = &bytes[base..base + AOT_ENTRY_BYTES];
            let mut key = [0u8; 32];
            key.copy_from_slice(&rec[0..32]);
            let elf_flags = u32::from_le_bytes([rec[32], rec[33], rec[34], rec[35]]);
            let tier_tag = rec[36];
            let payload_offset = u32::from_le_bytes([rec[40], rec[41], rec[42], rec[43]]);
            let compressed_len = u32::from_le_bytes([rec[44], rec[45], rec[46], rec[47]]);
            let uncompressed_len = u32::from_le_bytes([rec[48], rec[49], rec[50], rec[51]]);
            let end = (payload_offset as usize)
                .checked_add(compressed_len as usize)
                .ok_or_else(|| CompileError::InvalidFatbin("AOT entry slice overflow".to_owned()))?;
            if end > payload_total {
                return Err(CompileError::InvalidFatbin(
                    "AOT entry exceeds bundle payload bounds".to_owned(),
                ));
            }
            records.push(AotIndexRecord {
                key,
                elf_flags,
                tier_tag,
                payload_offset,
                compressed_len,
                uncompressed_len,
            });
        }
        Ok((records, payload_start))
    }

    /// Number of pre-compiled HSACO artifacts indexed in this bundle.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Returns `true` if this bundle contains zero entries.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Total serialized byte size of this bundle.
    pub fn byte_len(&self) -> usize {
        self.backing.as_slice().len()
    }

    /// Distinct [`IsaTarget`]s represented in this bundle.
    pub fn targets(&self) -> Vec<IsaTarget> {
        let mut out = Vec::new();
        for rec in self.records.iter() {
            if let Ok(t) = IsaTarget::from_elf_flags(rec.elf_flags) {
                if !out.contains(&t) {
                    out.push(t);
                }
            }
        }
        out
    }

    /// Returns `true` if `key` is present in this bundle without decompressing it.
    pub fn contains_key(&self, key: &[u8; 32]) -> bool {
        self.records.binary_search_by(|r| r.key.cmp(key)).is_ok()
    }

    /// Looks up `key` and LZ4-decompresses its HSACO payload on hit.
    pub fn get(&self, key: &[u8; 32]) -> Option<Vec<u8>> {
        let idx = self.records.binary_search_by(|r| r.key.cmp(key)).ok()?;
        let rec = &self.records[idx];
        let _ = (rec.elf_flags, rec.tier_tag);
        let raw = self.backing.as_slice();
        let start = self.payload_start + rec.payload_offset as usize;
        let end = start + rec.compressed_len as usize;
        let decompressed =
            lz4_decompress_block(raw.get(start..end)?, rec.uncompressed_len as usize).ok()?;
        if decompressed.len() != rec.uncompressed_len as usize {
            return None;
        }
        Some(decompressed)
    }
}

/// Builder for deterministic LZ4-compressed `.amda-aot` v1 bundles.
#[derive(Default)]
pub struct AotBundleBuilder {
    entries: BTreeMap<[u8; 32], (IsaTarget, CompileTier, Vec<u8>)>,
}

impl AotBundleBuilder {
    /// Creates an empty bundle builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a compiled HSACO under deterministic 32-byte `key`.
    pub fn insert(&mut self, key: [u8; 32], target: IsaTarget, tier: CompileTier, hsaco: Vec<u8>) {
        self.entries.insert(key, (target, tier, hsaco));
    }

    /// Imports every entry from an existing parsed [`AotIndex`] into this builder.
    ///
    /// Used to preserve pre-built HSACOs (such as M8 LLVM 18.1.3 `gfx942` tile kernels)
    /// when adding new AOT module entries.
    pub fn import_existing(&mut self, index: &AotIndex) -> Result<(), CompileError> {
        for rec in index.records.iter() {
            let target = IsaTarget::from_elf_flags(rec.elf_flags).map_err(|_| {
                CompileError::InvalidFatbin(format!("unknown ISA flags 0x{:x}", rec.elf_flags))
            })?;
            let tier = match rec.tier_tag {
                0 => CompileTier::Tier0Fast,
                _ => CompileTier::Tier1Optimizing,
            };
            let hsaco = index.get(&rec.key).ok_or_else(|| {
                CompileError::InvalidFatbin("failed to decompress existing AOT entry".to_owned())
            })?;
            self.entries.insert(rec.key, (target, tier, hsaco));
        }
        Ok(())
    }

    /// Number of unique entries queued for serialization.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no entries have been added.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Compresses all HSACOs with LZ4 and serializes the `.amda-aot` v1 binary.
    pub fn finish(&self) -> Result<(Vec<u8>, usize), CompileError> {
        let count = u32::try_from(self.entries.len())
            .map_err(|_| CompileError::InvalidFatbin("too many AOT entries".to_owned()))?;
        let mut index_buf = Vec::with_capacity(self.entries.len() * AOT_ENTRY_BYTES);
        let mut payload_buf = Vec::new();
        let mut total_uncompressed = 0usize;

        for (key, (target, tier, hsaco)) in &self.entries {
            let uncompressed_len = u32::try_from(hsaco.len()).map_err(|_| {
                CompileError::InvalidFatbin("HSACO exceeds 4 GiB AOT entry limit".to_owned())
            })?;
            let compressed = lz4_compress_block(hsaco);
            let compressed_len = u32::try_from(compressed.len()).map_err(|_| {
                CompileError::InvalidFatbin("compressed HSACO exceeds 4 GiB".to_owned())
            })?;
            let offset = u32::try_from(payload_buf.len()).map_err(|_| {
                CompileError::InvalidFatbin("AOT bundle payload exceeds 4 GiB".to_owned())
            })?;
            payload_buf.extend_from_slice(&compressed);
            total_uncompressed = total_uncompressed.saturating_add(hsaco.len());

            index_buf.extend_from_slice(key);
            index_buf.extend_from_slice(&target.to_elf_flags().to_le_bytes());
            index_buf.push(tier.as_tag());
            index_buf.extend_from_slice(&[0u8; 3]);
            index_buf.extend_from_slice(&offset.to_le_bytes());
            index_buf.extend_from_slice(&compressed_len.to_le_bytes());
            index_buf.extend_from_slice(&uncompressed_len.to_le_bytes());
        }

        let mut out =
            Vec::with_capacity(AOT_HEADER_BYTES + index_buf.len() + payload_buf.len());
        out.extend_from_slice(AOT_MAGIC);
        out.push(AOT_VERSION);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&index_buf);
        out.extend_from_slice(&payload_buf);
        Ok((out, total_uncompressed))
    }
}

/// Diagnostic summary of active embedded and external `.amda-aot` bundles.
#[derive(Debug, Clone)]
pub struct AotSummary {
    pub aot_enabled: bool,
    pub embedded_entries: usize,
    pub embedded_bytes: usize,
    pub embedded_targets: Vec<IsaTarget>,
    pub external_bundles: Vec<(PathBuf, usize, usize)>,
}

type ExternalBundleMap = HashMap<(PathBuf, u64), Arc<AotIndex>>;

static EMBEDDED_AOT: OnceLock<Option<AotIndex>> = OnceLock::new();
static EXTERNAL_AOT_CACHE: OnceLock<Mutex<ExternalBundleMap>> = OnceLock::new();

fn embedded_aot() -> Option<&'static AotIndex> {
    EMBEDDED_AOT
        .get_or_init(|| AotIndex::from_static(CORE_BUILTIN_AOT_BYTES).ok())
        .as_ref()
}

/// Returns `true` unless `AMDA_DISABLE_AOT=1` is set.
pub fn aot_enabled() -> bool {
    env::var("AMDA_DISABLE_AOT").as_deref() != Ok("1")
}

fn load_cached_external_bundle(path: &Path) -> Option<Arc<AotIndex>> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let cache_key = (path.to_path_buf(), meta.len());
    let cache = EXTERNAL_AOT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(existing) = guard.get(&cache_key) {
            return Some(Arc::clone(existing));
        }
    }
    let bytes = fs::read(path).ok()?;
    let parsed = Arc::new(AotIndex::from_bytes(bytes).ok()?);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(cache_key, Arc::clone(&parsed));
    }
    Some(parsed)
}

fn collect_bundle_files_in_dir(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|ext| ext == "amda-aot")
        })
        .collect();
    files.sort();
    for f in files {
        if !out.contains(&f) {
            out.push(f);
        }
    }
}

fn discover_external_bundle_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(env_val) = env::var_os("AMDA_AOT_BUNDLE").filter(|v| !v.is_empty()) {
        for p in env::split_paths(&env_val) {
            if p.is_dir() {
                collect_bundle_files_in_dir(&p, &mut paths);
            } else if p.is_file() && !paths.contains(&p) {
                paths.push(p);
            }
        }
    }
    for prefix in discover_amda_install_prefixes() {
        collect_bundle_files_in_dir(&prefix.join("share").join("amda").join("aot"), &mut paths);
        collect_bundle_files_in_dir(&prefix.join("aot"), &mut paths);
    }
    paths
}

// A stale external entry must not mask another bundle's executable kernel.
fn lookup_external_hsaco(key: &[u8; 32]) -> Option<Vec<u8>> {
    discover_external_bundle_paths().into_iter().find_map(|path| {
        let bytes = load_cached_external_bundle(&path)?.get(key)?;
        let image = amda_elf::parse_hsaco(&bytes).ok()?;
        crate::validate_native_hsaco(&image).ok()?;
        Some(bytes)
    })
}

/// Checks whether `key` has native code in any active bundle.
pub fn probe_aot_exists(key: &[u8; 32]) -> bool {
    // The built-in bundle is checked in tests, so keep its index-only fast path.
    aot_enabled()
        && (embedded_aot().is_some_and(|idx| idx.contains_key(key))
            || lookup_external_hsaco(key).is_some())
}

/// Looks up and LZ4-decompresses `key` from external (`AMDA_AOT_BUNDLE` / `<prefix>/share/amda/aot`)
/// or embedded (`core_builtin.amda-aot`) bundles.
pub fn lookup_aot_hsaco(key: &[u8; 32]) -> Option<Vec<u8>> {
    if !aot_enabled() {
        return None;
    }
    lookup_external_hsaco(key).or_else(|| embedded_aot()?.get(key))
}

/// Summarizes embedded and external `.amda-aot` bundles for `amda info`.
pub fn aot_bundle_summary() -> AotSummary {
    let enabled = aot_enabled();
    let (embedded_entries, embedded_bytes, embedded_targets) = match embedded_aot() {
        Some(idx) => (idx.len(), idx.byte_len(), idx.targets()),
        None => (0, 0, Vec::new()),
    };
    let mut external_bundles = Vec::new();
    for path in discover_external_bundle_paths() {
        if let Some(idx) = load_cached_external_bundle(&path) {
            external_bundles.push((path, idx.len(), idx.byte_len()));
        }
    }
    AotSummary {
        aot_enabled: enabled,
        embedded_entries,
        embedded_bytes,
        embedded_targets,
        external_bundles,
    }
}

/// Scans an ELF binary, shared library (`.so`), standalone `.fatbin`, or `.ptx` file and returns
/// all unique embedded PTX source strings unpacked from `0xBA55ED50` fatbin containers.
pub fn scan_embedded_fatbin_ptx(binary: &[u8]) -> Result<Vec<String>, CompileError> {
    if !binary.starts_with(b"\x7FELF") {
        match inspect_module_bytes(binary) {
            Ok(ExtractedInput::RawPtx(s)) => return Ok(vec![s.to_owned()]),
            Ok(ExtractedInput::FatbinPtx(s)) => return Ok(vec![s]),
            _ => {}
        }
    }

    let magic_le = FATBIN_MAGIC.to_le_bytes();
    let mut seen_digests = HashSet::new();
    let mut extracted = Vec::new();
    let mut pos = 0usize;

    while pos + 16 <= binary.len() {
        let Some(rel) = binary[pos..]
            .windows(4)
            .position(|w| w == magic_le)
        else {
            break;
        };
        let hdr = pos + rel;
        if hdr + 16 > binary.len() {
            break;
        }
        let ver = u16::from_le_bytes([binary[hdr + 4], binary[hdr + 5]]);
        let hdr_sz = u16::from_le_bytes([binary[hdr + 6], binary[hdr + 7]]) as usize;
        let payload_sz = u64::from_le_bytes([
            binary[hdr + 8],
            binary[hdr + 9],
            binary[hdr + 10],
            binary[hdr + 11],
            binary[hdr + 12],
            binary[hdr + 13],
            binary[hdr + 14],
            binary[hdr + 15],
        ]);
        if ver == 1 && hdr_sz >= 16 {
            if let Ok(psz) = usize::try_from(payload_sz) {
                if let Some(end) = hdr.checked_add(hdr_sz).and_then(|s| s.checked_add(psz)) {
                    if end <= binary.len() && psz > 0 {
                        if let Ok(ptx) = unpack_fatbin(&binary[hdr..end]) {
                            let digest = sha256(ptx.as_bytes());
                            if seen_digests.insert(digest) {
                                extracted.push(ptx);
                            }
                            pos = end;
                            continue;
                        }
                    }
                }
            }
        }
        pos = hdr + 4;
    }

    Ok(extracted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fatbin::build_lz4_ptx_fatbin;

    #[test]
    fn aot_bundle_roundtrip_and_elf_fatbin_scan() {
        let k1 = compute_aot_key("epoch-test", IsaTarget::Gfx942, CompileTier::Tier1Optimizing, b"k1");
        let k2 = compute_aot_key("epoch-test", IsaTarget::Gfx1151, CompileTier::Tier1Optimizing, b"k2");
        let mut builder = AotBundleBuilder::new();
        builder.insert(k2, IsaTarget::Gfx1151, CompileTier::Tier1Optimizing, vec![0xAA; 1024]);
        builder.insert(k1, IsaTarget::Gfx942, CompileTier::Tier1Optimizing, vec![0x55; 2048]);
        let (blob, uncomp) = builder.finish().expect("serialize aot");
        assert_eq!(uncomp, 3072);
        assert!(blob.len() < 256, "LZ4 compression must shrink repeated bytes: {}", blob.len());

        let idx = AotIndex::from_bytes(blob).expect("parse aot");
        assert_eq!(idx.len(), 2);
        assert!(idx.contains_key(&k1));
        assert!(idx.contains_key(&k2));
        assert_eq!(idx.get(&k1).unwrap(), vec![0x55; 2048]);
        assert_eq!(idx.get(&k2).unwrap(), vec![0xAA; 1024]);
        assert!(idx.get(&[0xFF; 32]).is_none());

        // Simulate an ELF64 host binary containing an embedded LZ4 fatbin inside `.nv_fatbin`
        let sample_ptx = ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry k() { ret; }\n";
        let fb = build_lz4_ptx_fatbin(sample_ptx);
        let mut fake_elf = vec![0x7F, b'E', b'L', b'F', 2, 1, 1, 0];
        fake_elf.extend_from_slice(&[0u8; 128]);
        fake_elf.extend_from_slice(&fb);
        fake_elf.extend_from_slice(&[0u8; 64]);
        let scanned = scan_embedded_fatbin_ptx(&fake_elf).expect("scan fake ELF");
        assert_eq!(scanned.len(), 1);
        assert_eq!(scanned[0], sample_ptx);
    }

    #[test]
    fn embedded_aot_entries_are_native() {
        let idx = embedded_aot().unwrap();
        for record in idx.records.iter() {
            let bytes = idx.get(&record.key).unwrap();
            let image = amda_elf::parse_hsaco(&bytes).unwrap();
            crate::validate_native_hsaco(&image).unwrap();
        }
    }

    #[test]
    fn embedded_core_aot_bundle_loads_multi_sku_without_external_llvm() {
        let idx = embedded_aot().expect("embedded core_builtin.amda-aot must parse");
        assert!(idx.len() >= 24, "expected >= 24 embedded AOT entries, got {}", idx.len());

        let prev_disable = env::var_os("AMDA_DISABLE_EXTERNAL_LLVM");
        let prev_disable_aot = env::var_os("AMDA_DISABLE_AOT");
        env::set_var("AMDA_DISABLE_EXTERNAL_LLVM", "1");
        env::remove_var("AMDA_DISABLE_AOT");

        let compiler = crate::Compiler::with_cache_dir(None);
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1103,
            IsaTarget::Gfx1151,
            IsaTarget::Gfx1200,
            IsaTarget::Gfx1201,
        ] {
            let tile_art = compiler
                .compile_tile_gemm_module(target)
                .unwrap_or_else(|e| panic!("embedded AOT tile GEMM failed for {target}: {e}"));
            assert!(tile_art.cache_hit);
            let parsed_tile = amda_elf::parse_hsaco(&tile_art.hsaco).expect("parse tile HSACO");
            assert_eq!(parsed_tile.isa, target);
            let expected_tile_kernels = if target == IsaTarget::Gfx942 {
                89
            } else if crate::tile_m8::tile_pingpong_supported(target) {
                65
            } else {
                18
            };
            assert_eq!(parsed_tile.kernels.len(), expected_tile_kernels);

            let fa_art = compiler
                .compile_flash_attn_module(target)
                .unwrap_or_else(|e| panic!("embedded AOT FlashAttention failed for {target}: {e}"));
            assert!(fa_art.cache_hit);
            let parsed_fa = amda_elf::parse_hsaco(&fa_art.hsaco).expect("parse FA HSACO");
            assert_eq!(parsed_fa.isa, target);
            let expected_fa_kernels = if target == IsaTarget::Gfx942 { 9 } else { 2 };
            assert_eq!(parsed_fa.kernels.len(), expected_fa_kernels);

            let q4_art = compiler
                .compile_q4_gemv_module(target)
                .unwrap_or_else(|e| panic!("embedded AOT Q4 GEMV/MMVQ failed for {target}: {e}"));
            assert!(q4_art.cache_hit);
            let parsed_q4 = amda_elf::parse_hsaco(&q4_art.hsaco).expect("parse Q4 HSACO");
            assert_eq!(parsed_q4.isa, target);
            assert_eq!(parsed_q4.kernels.len(), 25);

            let mmq_art = compiler
                .compile_mmq_module(target)
                .unwrap_or_else(|e| panic!("embedded AOT Matrix-Core MMQ failed for {target}: {e}"));
            assert!(mmq_art.cache_hit);
            let parsed_mmq = amda_elf::parse_hsaco(&mmq_art.hsaco).expect("parse MMQ HSACO");
            assert_eq!(parsed_mmq.isa, target);
            assert_eq!(parsed_mmq.kernels.len(), crate::MMQ_KERNEL_COUNT);
        }

        match prev_disable {
            Some(v) => env::set_var("AMDA_DISABLE_EXTERNAL_LLVM", v),
            None => env::remove_var("AMDA_DISABLE_EXTERNAL_LLVM"),
        }
        match prev_disable_aot {
            Some(v) => env::set_var("AMDA_DISABLE_AOT", v),
            None => env::remove_var("AMDA_DISABLE_AOT"),
        }
    }
}
