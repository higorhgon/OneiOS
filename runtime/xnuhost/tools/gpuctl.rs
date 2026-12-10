// SPDX-License-Identifier: MIT
//! gpuctl: tries the GPU path on the phone, without xnuhost or a guest (the port of tools/gpuctl.c). Run as root (su):
//!   gpuctl nodes      the three device nodes, their SELinux labels' effect (can this process open them) and udmabuf's limits
//!   gpuctl routes     KGSL alone, by raw ioctls (no drm2kgsl), each way memory could reach it, PASS or FAIL with the errno:
//!                     a udmabuf of memfd pages imported, a /dev/dma_heap/system buffer imported, a /dev/dma_heap/qcom,system
//!                     buffer imported, KGSL's own GPUOBJ_ALLOC mapped; each also bound into a small VBO and written by the
//!                     CPU. Then the address room: a udmabuf imported beside a VBO of each size drm2kgsl would try
//!   gpuctl probe      opens /dev/kgsl-3d0 through drm2kgsl: the chip, the GPU address range, the DRM capset a guest gets
//!   gpuctl submit     probe, then what one guest context does: the context, its response buffer from the pool, GET_PARAM
//!                     answered there, a buffer of "guest" pages imported through /dev/udmabuf and bound at a GPU address,
//!                     a submit queue, one command buffer of CP_NOPs run by the GPU, and its fence retired
//!   gpuctl large      probe, then buffers past udmabuf's limits, split the way xnuhost splits them: 96 MiB in one run
//!                     (two udmabufs, by size) and 1100 separate pages (two, by count); commands at the end of each are
//!                     run by the GPU, so the last udmabuf is bound where it belongs
//!   gpuctl            all of them, in this order; `routes` only reports there (its failures are not the run's)
//!   gpuctl amdgpu [NODE] [--heap]
//!                     the Galaxy A56's path (an amdgpu render node, default /dev/dri/renderD128; not in the run of
//!                     all): xnuhost's start-time self-test (gpu3d_amdgpu/selftest.rs), the fork's raw steps (a udmabuf
//!                     imported, mapped, a GFX NOP IB run, its fence waited for), then the same through the amdgpu
//!                     renderer's own calls (capset, context, shmem, GEM_NEW and a blob of 3 udmabufs, BO_VA_OP,
//!                     CS_SUBMIT, the virtio fence retired); "gpu: self-test: PASS ..." lines, then "ok" or the FAIL line.
//!                     --heap: the self-test's RAM is a /dev/dma_heap/system dma-buf instead of a udmabuf of a sealed
//!                     memfd (ram-heap=1, the Galaxy A55's route B: its sgpu calls dma_buf->ops->get_flags unguarded)
//!   gpuctl heap       (not in the run of all) the zero-copy route for a kernel without udmabuf, the guest's RAM as
//!                     memory KGSL can bind by ranges: a /dev/dma_heap/system buffer (1 and 2 GiB allocations timed)
//!                     imported once, then KGSL's own object (1 and 2 GiB, cached, IO-coherent; the CPU's write speed
//!                     through each); ranges of each bound into a VBO at offsets of their own, a GPU write and a GPU copy
//!                     read back through the CPU's map; the S23's import bug (it maps length - child_offset) and its
//!                     limit; whether a page of KGSL's object maps alone (the guest's tasks map the RAM by pages); the
//!                     memfd RAM imported by address; what one bind and unbind cost. PASS when one of them can be the
//!                     guest's RAM. The import's ranges at child offsets that are not 0 run only with --import-ranges:
//!                     on the Galaxy S23 they can panic the kernel (kgsl_iopgtbl_map_child, 2026-12-09)
//!   gpuctl blobs      (not in the run of all) the host-blob route for a kernel without udmabuf: each GPU buffer a
//!                     whole /dev/dma_heap/system buffer. Whether one page of a heap buffer maps alone (the guest's tasks
//!                     map page by page); 50 rounds of 6 buffers (4 KiB to 64 MiB) imported whole, bound into a VBO at
//!                     child offset 0, their first and last pages written and a word copied between two by the GPU, read
//!                     back by the CPU, unbound and freed; what a whole 16 MiB bind and unbind cost (300 pairs)
//!   gpuctl useraddr   (not in the run of all) user memory imported into KGSL by address: anonymous private and
//!                     shared memory (the control), a memfd mapped through a second open closed at once, and one with
//!                     its descriptor open; through GPUOBJ_IMPORT and MAP_USER_MEM, each with no flag, io-coherent,
//!                     cpu-map and both; each import a GPU write and copy read back by the CPU (the memfd's own map)
//! It stands where virtio_gpu.rs stands in xnuhost: the same renderer (gpu3d_kgsl.rs), a memfd of its own as the guest's
//! RAM. Each step prints what it found; the last line is "ok" or the step that failed and why. Nothing is left behind:
//! the KGSL contexts and the memory go with the process.
use std::io;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use xh_core::bytes::le;
use xh_core::sys::error_text;

use xnuhost::gpu3d::{
    self, Entry, Gpu3d, BLOB_FLAG_GUEST_HANDLE, BLOB_FLAG_MAPPABLE, BLOB_HOST3D, BLOB_HOST3D_GUEST, CAPSET_DRM,
};

const RAM_PHYS: u64 = 0x8_0000_0000; // any address: the "guest physical" base of the memfd
const RAM_BYTES: u64 = 256 << 20; // sparse: only the pages a step imports are ever allocated (about 110 MiB in `large`)
const POOL_BYTES: u64 = 8 << 20; // as xnuhost carves it (the session's GPU_POOL_BYTES)
const SHMEM_BYTES: u32 = 16384;

// The msm protocol a guest's Turnip speaks (virglrenderer src/drm/msm/msm_proto.h, drm-uapi/msm_drm.h), the few
// messages used here.
const CCMD_IOCTL_SIMPLE: u32 = 2;
const CCMD_GEM_NEW: u32 = 3;
const CCMD_GEM_SUBMIT: u32 = 7;
const IOCTL_GET_PARAM: u32 = 0xc018_6440; // DRM_IOWR(0x40 + nr, struct)
const IOCTL_SUBMITQUEUE_NEW: u32 = 0xc00c_644a;
const PIPE_3D0: u32 = 0x10;
const PARAM_GPU_ID: u32 = 1;
const PARAM_CHIP_ID: u32 = 3;
const PARAM_VA_START: u32 = 0x0e;
const PARAM_VA_SIZE: u32 = 0x0f;
const BO_WC: u32 = 0x0002_0000;
const BO_GUEST_ALLOC: u32 = 0x8000_0000;
const SUBMIT_CMD_BUF: u32 = 1;
const SUBMIT_BO_READ: u32 = 1;
const SUBMIT_FENCE_SN_IN: u32 = 0x0200_0000;

static VERBOSE: AtomicBool = AtomicBool::new(false);

fn log_line(level: u8, line: &str) {
    if level <= 1 || VERBOSE.load(Ordering::Relaxed) {
        println!("  {}{}", if level == 0 { "ERROR " } else { "" }, line);
    }
}

/// A device node, close-on-exec: read-write, or read only.
fn open(path: &str, write: bool) -> io::Result<OwnedFd> {
    std::fs::OpenOptions::new().read(true).write(write).open(path).map(OwnedFd::from)
}

/// An error as the steps print it: strerror's text and the errno, "Permission denied (13)".
fn why(e: &io::Error) -> String {
    format!("{} ({})", error_text(e), e.raw_os_error().unwrap_or(0))
}

/// A KGSL ioctl on its structure.
fn ioctl<T>(fd: BorrowedFd<'_>, request: u32, arg: &mut T) -> io::Result<()> {
    // SAFETY: each caller passes the structure its request encodes.
    unsafe { xh_core::ioctl::ioctl(fd.as_raw_fd(), request, arg) }.map(drop)
}

fn nodes() -> bool {
    let paths = ["/dev/kgsl-3d0", "/dev/udmabuf", "/dev/dma_heap/system"];
    let limits = ["/sys/module/udmabuf/parameters/list_limit", "/sys/module/udmabuf/parameters/size_limit_mb"];
    let mut bad = false;
    for (i, p) in paths.iter().enumerate() {
        let opened = open(p, i != 2);
        println!("{:<22} {}", p, opened.as_ref().map_or_else(error_text, |_| "opens".into()));
        bad |= opened.is_err();
    }
    for l in limits {
        // One udmabuf: at most list_limit runs of adjacent pages and size_limit_mb MiB. A blob past either is several.
        let text =
            std::fs::read_to_string(l).ok().and_then(|t| t.lines().next().map(str::to_owned)).unwrap_or_default();
        println!("{:<44} {}", l, if text.is_empty() { "(not readable)" } else { &text });
    }
    let (bytes, runs) = gpu3d::udmabuf_limits();
    println!("xnuhost splits a guest buffer into udmabufs of at most {} MiB and {} runs of pages", bytes >> 20, runs);
    bad
}

// ---- routes: KGSL by raw ioctls ---------------------------------------------------------------------------------------
// The structures and numbers of msm_kgsl.h used here (external/virglrenderer src/drm/drm2kgsl/msm_kgsl.h).
#[repr(C)]
#[derive(Default)]
struct KAlloc {
    size: u64,
    flags: u64,
    va_len: u64,
    mmapsize: u64,
    id: u32,
    metadata_len: u32,
    metadata: u64,
}
#[repr(C)]
#[derive(Default)]
struct KFree {
    flags: u64,
    private: u64,
    id: u32,
    kind: u32,
    len: u32,
}
#[repr(C)]
#[derive(Default)]
struct KInfo {
    gpuaddr: u64,
    flags: u64,
    size: u64,
    va_len: u64,
    va_addr: u64,
    id: u32,
}
#[repr(C)]
#[derive(Default)]
struct KImport {
    private: u64,
    priv_len: u64,
    flags: u64,
    kind: u32,
    id: u32,
}
#[repr(C)]
#[derive(Default)]
struct KRange {
    child_offset: u64,
    target_offset: u64,
    length: u64,
    child_id: u32,
    op: u32,
}
#[repr(C)]
#[derive(Default)]
struct KRanges {
    ranges: u64,
    nents: u32,
    size: u32,
    id: u32,
    flags: u32,
    fence_id: i32,
    padding: u32,
}
/// KGSL's ioctls: type 0x09.
const fn iow(nr: u8, size: usize) -> u32 {
    xh_core::ioctl::iow(0x09, nr, size)
}
const fn iowr(nr: u8, size: usize) -> u32 {
    xh_core::ioctl::iowr(0x09, nr, size)
}
const K_ALLOC: u32 = iowr(0x45, std::mem::size_of::<KAlloc>());
const K_FREE: u32 = iow(0x46, std::mem::size_of::<KFree>());
const K_INFO: u32 = iowr(0x47, std::mem::size_of::<KInfo>());
const K_IMPORT: u32 = iowr(0x48, std::mem::size_of::<KImport>());
const K_BIND: u32 = iowr(0x56, std::mem::size_of::<KRanges>());
const K_VBO: u64 = 1 << 34;
const K_VBO_NO_MAP_ZERO: u64 = 1 << 35; // the reservation alone, without the zero page mapped over it: quick
const K_IOCOHERENT: u64 = 1 << 31;
/// KGSL_CACHEMODE_WRITEBACK (bits 26-27 = 3): KGSL honours io-coherence only for cached memory.
const K_WB: u64 = 3 << 26;
const ROUTE_BYTES: u64 = 1 << 20;

/// UDMABUF_CREATE (linux/udmabuf.h): `_IOW('u', 0x42, struct udmabuf_create)`.
const UDMABUF_CREATE: u32 = xh_core::ioctl::iow(b'u', 0x42, 24);
/// DMA_HEAP_IOCTL_ALLOC (linux/dma-heap.h): `_IOWR('H', 0, struct dma_heap_allocation_data)`.
const DMA_HEAP_ALLOC: u32 = xh_core::ioctl::iowr(b'H', 0, 24);

/// A VBO of `size` (KGSL_MEMFLAGS_VBO and `flags`): its id and GPU address.
fn k_vbo(kgsl: BorrowedFd<'_>, size: u64, flags: u64) -> io::Result<(u32, u64)> {
    let mut a = KAlloc { size, flags: K_VBO | flags, ..Default::default() };
    ioctl(kgsl, K_ALLOC, &mut a)?;
    let mut info = KInfo { id: a.id, ..Default::default() };
    ioctl(kgsl, K_INFO, &mut info)?;
    Ok((a.id, info.gpuaddr))
}

fn k_release(kgsl: BorrowedFd<'_>, id: u32) {
    let mut f = KFree { id, ..Default::default() };
    let _ = ioctl(kgsl, K_FREE, &mut f);
}

/// A dma-buf imported into KGSL: the object's id.
fn k_import(kgsl: BorrowedFd<'_>, dmabuf: BorrowedFd<'_>) -> io::Result<u32> {
    let fd: RawFd = dmabuf.as_raw_fd();
    let mut req = KImport {
        private: &fd as *const RawFd as u64,
        priv_len: 4,
        flags: K_IOCOHERENT,
        kind: 3, // KGSL_USER_MEM_TYPE_DMABUF
        ..Default::default()
    };
    ioctl(kgsl, K_IMPORT, &mut req)?;
    Ok(req.id)
}

/// A udmabuf of a sealed memfd's first `bytes` (the memfd is closed after: the dma-buf holds its pages).
fn a_udmabuf(bytes: u64) -> io::Result<OwnedFd> {
    let memfd = xh_core::fd::sealed_memfd(c"gpuctl-route", 0, bytes)?;
    let dev = open("/dev/udmabuf", true)?;
    // struct udmabuf_create { u32 memfd, flags; u64 offset, size }
    #[repr(C)]
    struct Create {
        memfd: u32,
        flags: u32,
        offset: u64,
        size: u64,
    }
    let mut c = Create { memfd: memfd.as_raw_fd() as u32, flags: 1, offset: 0, size: bytes };
    // SAFETY: UDMABUF_CREATE with its structure.
    let fd = unsafe { xh_core::ioctl::ioctl(dev.as_raw_fd(), UDMABUF_CREATE, &mut c) }?;
    // SAFETY: the new dma-buf's descriptor, ours.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// A buffer of `bytes` from a DMA heap (`path`).
fn a_heap(path: &str, bytes: u64) -> io::Result<OwnedFd> {
    let heap = open(path, false)?;
    // struct dma_heap_allocation_data { u64 len; u32 fd, fd_flags; u64 heap_flags }
    #[repr(C)]
    struct Alloc {
        len: u64,
        fd: u32,
        fd_flags: u32,
        heap_flags: u64,
    }
    let mut a = Alloc { len: bytes, fd: 0, fd_flags: (libc::O_RDWR | libc::O_CLOEXEC) as u32, heap_flags: 0 };
    // SAFETY: DMA_HEAP_IOCTL_ALLOC with its structure.
    unsafe { xh_core::ioctl::ioctl(heap.as_raw_fd(), DMA_HEAP_ALLOC, &mut a) }?;
    // SAFETY: the buffer's new descriptor, ours.
    Ok(unsafe { OwnedFd::from_raw_fd(a.fd as RawFd) })
}

/// Where a route's memory comes from.
#[derive(Clone, Copy)]
enum Memory<'a> {
    /// a udmabuf of memfd pages
    Udmabuf,
    /// a DMA heap's buffer
    Heap(&'a str),
    /// KGSL's own GPUOBJ_ALLOC
    Kgsl,
}

/// One route: the memory, KGSL's object of it, its place in a VBO, the CPU's view of it. Whether the GPU side passed.
fn route(kgsl: BorrowedFd<'_>, vbo: u32, slot: u64, name: &str, memory: Memory<'_>) -> bool {
    let mut line = format!("  {name:<28}");
    let (mut dmabuf, mut id, mut ok) = (None::<OwnedFd>, 0u32, false);
    let fail = |line: &mut String, what: &str, e: &io::Error| *line += &format!("FAIL {}: {}", what, why(e));
    'out: {
        if let Memory::Kgsl = memory {
            let mut a = KAlloc { size: ROUTE_BYTES, ..Default::default() };
            if let Err(e) = ioctl(kgsl, K_ALLOC, &mut a) {
                fail(&mut line, "GPUOBJ_ALLOC", &e);
                break 'out;
            }
            id = a.id;
            line += "PASS alloc";
        } else {
            let (made, what) = match memory {
                Memory::Heap(path) => (a_heap(path, ROUTE_BYTES), "the heap's allocation"),
                _ => (a_udmabuf(ROUTE_BYTES), "UDMABUF_CREATE"),
            };
            let buf = match made {
                Ok(buf) => dmabuf.insert(buf),
                Err(e) => {
                    fail(&mut line, what, &e);
                    break 'out;
                }
            };
            match k_import(kgsl, buf.as_fd()) {
                Ok(i) => id = i,
                Err(e) => {
                    fail(&mut line, "GPUOBJ_IMPORT", &e);
                    break 'out;
                }
            }
            line += "PASS import";
        }
        let mut info = KInfo { id, ..Default::default() };
        if ioctl(kgsl, K_INFO, &mut info).is_ok() {
            line += &format!(" (id {}, GPU address 0x{:x}, {} KiB)", id, info.gpuaddr, info.size >> 10);
        }
        let mut range = KRange {
            target_offset: slot * 2 * ROUTE_BYTES,
            length: ROUTE_BYTES,
            child_id: id,
            op: 1,
            ..Default::default()
        };
        let mut bind = KRanges {
            ranges: &mut range as *mut KRange as u64,
            nents: 1,
            size: std::mem::size_of::<KRange>() as u32,
            id: vbo,
            ..Default::default()
        };
        if vbo == 0 {
            line += ", no VBO to bind in";
        } else if let Err(e) = ioctl(kgsl, K_BIND, &mut bind) {
            line += &format!(", FAIL bind in a VBO: {}", why(&e));
        } else {
            line += ", PASS bind in a VBO";
            ok = true;
            range.op = 2; // the same range, unbound
            bind.ranges = &mut range as *mut KRange as u64;
            let _ = ioctl(kgsl, K_BIND, &mut bind);
        }
        // KGSL's own object is mapped through KGSL at its id; a dma-buf through itself.
        let (fd, offset) = match &dmabuf {
            Some(buf) => (buf.as_raw_fd(), 0),
            None => (kgsl.as_raw_fd(), (id as i64) << 12),
        };
        // SAFETY: maps the object (or dma-buf) of ROUTE_BYTES; unmapped below.
        let at = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                ROUTE_BYTES as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                offset,
            )
        };
        if at == libc::MAP_FAILED {
            line += &format!(", FAIL mmap: {}", why(&io::Error::last_os_error()));
        } else {
            let words = at as *mut u32;
            let last = (ROUTE_BYTES / 4 - 1) as usize;
            // SAFETY: inside the map.
            let good = unsafe {
                words.write_volatile(0x6f6e_6569);
                words.add(last).write_volatile(0x6965_6e6f);
                words.read_volatile() == 0x6f6e_6569 && words.add(last).read_volatile() == 0x6965_6e6f
            };
            line += if good { ", PASS CPU mapping" } else { ", FAIL CPU mapping reads back wrong" };
            // SAFETY: the map made above.
            unsafe { libc::munmap(at, ROUTE_BYTES as usize) };
        }
    }
    println!("{line}");
    if id != 0 {
        k_release(kgsl, id);
    }
    drop(dmabuf); // after KGSL let go of its object
    ok
}

/// In a child: KGSL keeps a process's objects and GPU addresses by process, and the steps after this want them
/// untouched. (gpuctl has no other thread yet: the renderer is opened after the routes.)
fn in_child(run: fn(u64) -> i32, arg: u64) -> i32 {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    // SAFETY: fork of a process with one thread; the child only runs `run` and exits.
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        return -1;
    }
    if pid == 0 {
        let r = run(arg);
        let _ = std::io::stdout().flush();
        // SAFETY: the child's end.
        unsafe { libc::_exit(r) };
    }
    let mut status = 0;
    // SAFETY: waits for our child.
    if unsafe { libc::waitpid(pid, &mut status, 0) } != pid || !libc::WIFEXITED(status) {
        println!("  (the step's process ended abnormally, status 0x{status:x})");
        return -1;
    }
    libc::WEXITSTATUS(status)
}

fn routes_child(_: u64) -> i32 {
    let kgsl = match open("/dev/kgsl-3d0", true) {
        Ok(fd) => fd,
        Err(e) => {
            println!("  /dev/kgsl-3d0: {}", error_text(&e));
            return 3;
        }
    };
    let kgsl = kgsl.as_fd();
    let vbo = match k_vbo(kgsl, 4 << 30, 0) {
        Ok((id, base)) => {
            println!("  a 4 GiB VBO at GPU address 0x{base:x} to bind in");
            id
        }
        Err(e) => {
            println!("  a 4 GiB VBO (KGSL_MEMFLAGS_VBO): {}: nothing can be bound at a guest's address", why(&e));
            0
        }
    };
    let udmabuf = route(kgsl, vbo, 0, "udmabuf of memfd pages", Memory::Udmabuf);
    route(kgsl, vbo, 1, "/dev/dma_heap/system", Memory::Heap("/dev/dma_heap/system"));
    route(kgsl, vbo, 2, "/dev/dma_heap/qcom,system", Memory::Heap("/dev/dma_heap/qcom,system"));
    route(kgsl, vbo, 3, "KGSL GPUOBJ_ALLOC + mmap", Memory::Kgsl);
    svm_routes(kgsl);
    let svm_alloc = svm_alloc_routes(kgsl);
    if udmabuf {
        0
    } else if svm_alloc {
        println!("  routes summary: udmabuf/VBO unavailable, but KGSL SVM (USE_CPU_MAP + CP_MEM_WRITE) PASS");
        2
    } else {
        1
    }
}

/// KGSL_MEMFLAGS_USE_CPU_MAP: a user-memory import or GPUMEM_ALLOC_ID whose GPU address is its CPU mmap address (SVM).
const K_USE_CPU_MAP: u64 = 1 << 28;
const K_CACHEMODE_WC: u64 = 1 << 26;
/// IOCTL_KGSL_GPUMEM_ALLOC_ID (nr 0x34), IOCTL_KGSL_DRAWCTXT_CREATE (0x13), DESTROY (0x14), GPU_COMMAND (0x4a), WAIT (0x07).
#[repr(C)]
#[derive(Default)]
struct KGpumemAllocId {
    id: u32,
    flags: u32,
    size: u64,
    mmapsize: u64,
    gpuaddr: u64,
    pad: [u64; 2],
}
#[repr(C)]
#[derive(Default)]
struct KDrawCtxtCreate {
    flags: u32,
    drawctxt_id: u32,
}
#[repr(C)]
#[derive(Default)]
struct KDrawCtxtDestroy {
    drawctxt_id: u32,
}
#[repr(C)]
#[derive(Default)]
struct KCmdObj {
    offset: u64,
    gpuaddr: u64,
    size: u64,
    flags: u32,
    id: u32,
}
#[repr(C)]
#[derive(Default)]
struct KGpuCmd {
    flags: u64,
    cmdlist: u64,
    cmdsize: u32,
    numcmds: u32,
    objlist: u64,
    objsize: u32,
    numobjs: u32,
    synclist: u64,
    syncsize: u32,
    numsyncs: u32,
    context_id: u32,
    timestamp: u32,
}
#[repr(C)]
#[derive(Default)]
struct KWaitTs {
    context_id: u32,
    timestamp: u32,
    timeout: u32,
}
const K_GPUMEM_ALLOC_ID: u32 = iowr(0x34, std::mem::size_of::<KGpumemAllocId>());
const K_DRAWCTXT_CREATE: u32 = iowr(0x13, std::mem::size_of::<KDrawCtxtCreate>());
const K_DRAWCTXT_DESTROY: u32 = iow(0x14, std::mem::size_of::<KDrawCtxtDestroy>());
const K_GPU_COMMAND: u32 = iowr(0x4a, std::mem::size_of::<KGpuCmd>());
const K_WAIT_TS: u32 = iow(0x07, std::mem::size_of::<KWaitTs>());

/// Turnip's non-VBO 4.14 KGSL route (`tu_knl_kgsl.cc`): `IOCTL_KGSL_GPUMEM_ALLOC_ID` with `USE_CPU_MAP`, then
/// `mmap(at = base, MAP_SHARED | MAP_FIXED_NOREPLACE, kgsl, id << 12)` so KGSL assigns `gpuaddr == base`. Also tests
/// a real Adreno `CP_MEM_WRITE` GPU submit on the first passing address to prove end-to-end hardware execution.
/// Returns `true` when at least one SVM address passed both `GPU == CPU` mapping and `CP_MEM_WRITE` readback.
fn svm_alloc_routes(kgsl: BorrowedFd<'_>) -> bool {
    let mut ran_gpu = false;
    let mut svm_gpu_ok = false;
    for base in SVM_BASES {
        let mut line = format!("  SVM alloc  at 0x{base:<11x}   ");
        let mut req =
            KGpumemAllocId { flags: (K_USE_CPU_MAP | K_CACHEMODE_WC) as u32, size: ROUTE_BYTES, ..Default::default() };
        if let Err(e) = ioctl(kgsl, K_GPUMEM_ALLOC_ID, &mut req) {
            println!("{line}FAIL GPUMEM_ALLOC_ID(USE_CPU_MAP): {}", why(&e));
            continue;
        }
        let id = req.id;
        let map_len = (req.mmapsize as usize).max(ROUTE_BYTES as usize);
        // SAFETY: fixed-address mmap of our own KGSL object id << 12; unmapped before return.
        let map = unsafe {
            libc::mmap(
                base as *mut libc::c_void,
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | MAP_FIXED_NOREPLACE,
                kgsl.as_raw_fd(),
                (u64::from(id) << 12) as i64,
            )
        };
        if map == libc::MAP_FAILED {
            println!("{line}FAIL mmap(id {id}): {}", why(&io::Error::last_os_error()));
            k_release(kgsl, id);
            continue;
        }
        let got_cpu = map as u64;
        let mut info = KInfo { id, ..Default::default() };
        let got_gpu = ioctl(kgsl, K_INFO, &mut info).map(|_| info.gpuaddr).unwrap_or(0);
        if got_cpu == base && got_gpu == base {
            line += &format!("PASS GPU=CPU=0x{got_gpu:x} (id {id}, {} KiB)", info.size >> 10);
            if !ran_gpu {
                ran_gpu = true;
                // Submit a real CP_MEM_WRITE writing 0x1357_2468 to base+256 via Adreno CP.
                let mut ctxt = KDrawCtxtCreate {
                    flags: 0x0000_0001 | 0x0000_0002 | 0x0000_0010, // SAVE_GMEM | NO_GMEM_ALLOC | PREAMBLE
                    drawctxt_id: 0,
                };
                match ioctl(kgsl, K_DRAWCTXT_CREATE, &mut ctxt) {
                    Ok(()) => {
                        let dst = base + 256;
                        let words: [u32; 5] = [
                            pkt7(0x10, 0), // CP_NOP
                            pkt7(0x3d, 3), // CP_MEM_WRITE (3 dwords)
                            dst as u32,
                            (dst >> 32) as u32,
                            0x1357_2468,
                        ];
                        // SAFETY: `map` is valid for `map_len >= 1 MiB` read/write.
                        unsafe {
                            let p = map as *mut u32;
                            for (i, &w) in words.iter().enumerate() {
                                p.add(i).write_volatile(w);
                            }
                            (dst as *mut u32).write_volatile(0);
                        }
                        let mut cmd_obj = KCmdObj {
                            offset: 0,
                            gpuaddr: base,
                            size: (words.len() * 4) as u64,
                            flags: 1, // KGSL_CMDLIST_IB
                            id,
                        };
                        let mut gcmd = KGpuCmd {
                            flags: 0,
                            cmdlist: &mut cmd_obj as *mut KCmdObj as u64,
                            cmdsize: std::mem::size_of::<KCmdObj>() as u32,
                            numcmds: 1,
                            context_id: ctxt.drawctxt_id,
                            ..Default::default()
                        };
                        match ioctl(kgsl, K_GPU_COMMAND, &mut gcmd) {
                            Ok(()) => {
                                let mut w =
                                    KWaitTs { context_id: ctxt.drawctxt_id, timestamp: gcmd.timestamp, timeout: 2000 };
                                match ioctl(kgsl, K_WAIT_TS, &mut w) {
                                    Ok(()) => {
                                        // SAFETY: `dst` lies inside `map`.
                                        let readback = unsafe { (dst as *const u32).read_volatile() };
                                        if readback == 0x1357_2468 {
                                            svm_gpu_ok = true;
                                            line += " + GPU CP_MEM_WRITE PASS (0x13572468)";
                                        } else {
                                            line += &format!(" + GPU CP_MEM_WRITE MISMATCH (got 0x{readback:x})");
                                        }
                                    }
                                    Err(e) => line += &format!(" + WAIT_TS FAIL: {}", why(&e)),
                                }
                            }
                            Err(e) => line += &format!(" + GPU_COMMAND FAIL: {}", why(&e)),
                        }
                        let mut d = KDrawCtxtDestroy { drawctxt_id: ctxt.drawctxt_id };
                        let _ = ioctl(kgsl, K_DRAWCTXT_DESTROY, &mut d);
                    }
                    Err(e) => line += &format!(" + DRAWCTXT_CREATE FAIL: {}", why(&e)),
                }
            }
        } else {
            line += &format!("cpu=0x{got_cpu:x} gpu=0x{got_gpu:x} (wanted 0x{base:x}, id {id})");
        }
        // SAFETY: unmap the allocation created above.
        unsafe { libc::munmap(map, map_len) };
        k_release(kgsl, id);
        println!("{line}");
    }
    svm_gpu_ok
}
/// MAP_FIXED_NOREPLACE (Linux 4.17; the libc crate has no Android constant): an older kernel takes it as a hint.
const MAP_FIXED_NOREPLACE: i32 = 0x10_0000;
/// The CPU (and so GPU) addresses tried for an SVM import: low, 32-bit, and 64-bit candidates.
const SVM_BASES: [u64; 10] = [
    0x0100_0000,
    0x4000_0000,
    0x8000_0000,
    0x1_0000_0000,
    0x3_0000_0000,
    0x7_0000_0000,
    0x7_4000_0000,
    0x7_8000_0000,
    0x7_ff00_0000,
    0x10_0000_0000,
];

/// The route of a kernel without VBO and udmabuf (KGSL of Linux 4.14, the Xiaomi Mi A3): memfd pages mapped at a chosen
/// address, as two separate maps of the memfd out of order (a guest buffer's scattered pages), imported by address
/// with USE_CPU_MAP: does KGSL give them that address as their GPU address? One line per address tried.
fn svm_routes(kgsl: BorrowedFd<'_>) {
    let half = ROUTE_BYTES / 2;
    let memfd = match xh_core::fd::sealed_memfd(c"gpuctl-svm", 0, ROUTE_BYTES) {
        Ok(fd) => fd,
        Err(e) => {
            println!("  SVM import by address        FAIL memfd: {}", why(&e));
            return;
        }
    };
    for base in SVM_BASES {
        let mut line = format!("  SVM import at 0x{base:<11x}   ");
        // KGSL of 4.14 (kgsl_setup_dmabuf_useraddr) looks the map's file up in this process's fd table and takes a
        // match for a dma-buf (EINVAL for a memfd); a map of the same pages through a second open of the memfd, closed
        // at once, is in no fd table, so KGSL pins its pages as user memory.
        let path = std::ffi::CString::new(format!("/proc/self/fd/{}", memfd.as_raw_fd())).unwrap_or_default();
        // SAFETY: opens a path; the descriptor is closed below.
        let view = unsafe { libc::open(path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        let map_fd = if view >= 0 { view } else { memfd.as_raw_fd() };
        // the memfd's second half first, then its first half: two maps, as a guest buffer's pages are
        let maps = [(base, half as i64), (base + half, 0i64)];
        let mut mapped = 0;
        for (at, offset) in maps {
            // SAFETY: a fixed map that never replaces one (MAP_FIXED_NOREPLACE), unmapped below.
            let got = unsafe {
                libc::mmap(
                    at as *mut libc::c_void,
                    half as usize,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | MAP_FIXED_NOREPLACE,
                    map_fd,
                    offset,
                )
            };
            if got as u64 != at {
                if got != libc::MAP_FAILED {
                    // SAFETY: the kernel placed it elsewhere (an old kernel without NOREPLACE): undone.
                    unsafe { libc::munmap(got, half as usize) };
                }
                break;
            }
            mapped += 1;
        }
        if view >= 0 {
            // SAFETY: the second open made above; its maps keep the pages, and KGSL then finds no descriptor of them.
            unsafe { libc::close(view) };
        }
        'out: {
            if mapped != 2 {
                line += &format!("FAIL mmap there: {}", why(&io::Error::last_os_error()));
                break 'out;
            }
            // The flags tried, in this order: the first KGSL takes is the one said.
            let tries =
                [(K_USE_CPU_MAP | K_IOCOHERENT, "cpu-map, io-coherent"), (K_USE_CPU_MAP, "cpu-map"), (0, "plain")];
            let mut errors = Vec::new();
            let mut taken = None;
            for (flags, name) in tries {
                let mut virtaddr: u64 = base;
                let mut req = KImport {
                    private: &mut virtaddr as *mut u64 as u64,
                    priv_len: 8,
                    flags,
                    kind: 2, // KGSL_USER_MEM_TYPE_ADDR
                    ..Default::default()
                };
                match ioctl(kgsl, K_IMPORT, &mut req) {
                    Ok(()) => {
                        taken = Some((req.id, name));
                        break;
                    }
                    Err(e) => errors.push(format!("{name}: {}", why(&e))),
                }
            }
            let Some((id, name)) = taken else {
                line += &format!("FAIL GPUOBJ_IMPORT by address ({})", errors.join("; "));
                break 'out;
            };
            let mut info = KInfo { id, ..Default::default() };
            let got = ioctl(kgsl, K_INFO, &mut info).map(|_| info.gpuaddr).unwrap_or(0);
            line += &if got == base {
                format!("PASS GPU address = CPU address ({name}; id {id}, {} KiB)", info.size >> 10)
            } else {
                format!("imported ({name}) at GPU address 0x{got:x}, not the CPU's (id {id}, {} KiB)", info.size >> 10)
            };
            k_release(kgsl, id);
        }
        for (at, _) in maps.iter().take(mapped) {
            // SAFETY: the maps made above.
            unsafe { libc::munmap(*at as *mut libc::c_void, half as usize) };
        }
        println!("{line}");
    }
}

/// A VBO of `size` where drm2kgsl reserves its own, then one import beside it. 0: imported; 1: the import failed; 2: no
/// such VBO.
fn room_child(size: u64) -> i32 {
    // Both are tried, in this order; the error said is the udmabuf's when both fail.
    let (kgsl, dmabuf) = match (open("/dev/kgsl-3d0", true), a_udmabuf(65536)) {
        (Ok(kgsl), Ok(dmabuf)) => (kgsl, dmabuf),
        (_, Err(e)) | (Err(e), Ok(_)) => {
            println!("  VBO of {:4} GiB: not tried: {}", size >> 30, error_text(&e));
            return 2;
        }
    };
    let base = match k_vbo(kgsl.as_fd(), size, K_VBO_NO_MAP_ZERO) {
        Ok((_, base)) => base,
        Err(e) => {
            println!("  VBO of {:4} GiB: not granted: {}", size >> 30, why(&e));
            return 2;
        }
    };
    let id = match k_import(kgsl.as_fd(), dmabuf.as_fd()) {
        Ok(id) => id,
        Err(e) => {
            println!(
                "  VBO of {:4} GiB at 0x{:x}: granted; a udmabuf import beside it FAIL: {}{}",
                size >> 30,
                base,
                why(&e),
                if e.raw_os_error() == Some(libc::ENOMEM) {
                    ": the VBO leaves KGSL no GPU address for the object"
                } else {
                    ""
                }
            );
            return 1;
        }
    };
    let mut info = KInfo { id, ..Default::default() };
    let _ = ioctl(kgsl.as_fd(), K_INFO, &mut info);
    println!(
        "  VBO of {:4} GiB at 0x{:x}: granted; a udmabuf import beside it PASS (its own GPU address 0x{:x})",
        size >> 30,
        base,
        info.gpuaddr
    );
    0
}

fn routes(alone: bool) -> bool {
    let ladder: [u64; 7] = [1024 << 30, 256 << 30, 192 << 30, 128 << 30, 64 << 30, 16 << 30, 4 << 30]; // drm2kgsl's
    println!("routes: how memory reaches KGSL on this kernel (raw ioctls, {} KiB each)", ROUTE_BYTES >> 10);
    let memory = in_child(routes_child, 0);
    if memory == 3 {
        println!("{}: no KGSL device", if alone { "FAILED at: routes" } else { "routes: FAIL" });
        return true;
    }
    println!("address room: KGSL gives every object a GPU address of its own, from the range a VBO is reserved in");
    let (mut fits, mut filled) = (0u64, 0u64);
    for &size in &ladder {
        if fits != 0 {
            break;
        }
        match in_child(room_child, size) {
            0 => fits = size,
            1 if filled == 0 => filled = size,
            _ => {}
        }
    }
    if fits != 0 && filled != 0 {
        println!(
            "routes: a {} GiB VBO fills KGSL's address range; drm2kgsl must reserve {} GiB or less (this build of drm2kgsl checks for that room)",
            filled >> 30,
            fits >> 30
        );
    } else if fits != 0 {
        println!("routes: the largest VBO still leaves room for imports ({} GiB)", fits >> 30);
    } else if memory == 2 {
        println!("routes: no VBO on this kernel; KGSL SVM (USE_CPU_MAP) route works for 3D fallback");
    } else {
        println!("routes: no VBO size leaves room for an import");
    }
    // "FAILED at:" is the run's verdict (the fork reads it): only when this step is the run.
    let verdict = if alone { "FAILED at: routes" } else { "routes: FAIL" };
    if memory == 2 {
        println!("routes: PASS via KGSL SVM (USE_CPU_MAP) fallback (udmabuf/VBO unavailable on this kernel)");
        return false;
    }
    if memory != 0 {
        println!(
            "{verdict}: a udmabuf of memfd pages does not reach KGSL (see the lines above for the routes that do)"
        );
        return true;
    }
    if fits == 0 {
        println!("{verdict}: no VBO with room for imports");
        return true;
    }
    false
}

// ---- heap: guest RAM from a DMA heap, bound by ranges (the zero-copy route without udmabuf) -------------------------
// A kernel without /dev/udmabuf (Galaxy S23: CONFIG_UDMABUF unset) leaves xnuhost the SVM renderer, which copies and
// scans the guest's buffers at every submit. The other way to give KGSL the guest's own pages: the guest's RAM itself
// is a /dev/dma_heap/system buffer (mapped by xnuhost as its RAM), imported once into KGSL, and each guest buffer is a
// range of it bound into a VBO at the GPU address the guest gave it. This step checks each piece of that on the phone.
const HEAP_BUF_BYTES: u64 = 256 << 20;
const HEAP_SIZES: [u64; 3] = [64 << 20, 1 << 30, 2 << 30];

fn heap_child(import_ranges: u64) -> i32 {
    let risky = import_ranges == 1;
    let path = "/dev/dma_heap/system";
    let kgsl = match open("/dev/kgsl-3d0", true) {
        Ok(fd) => fd,
        Err(e) => {
            println!("  /dev/kgsl-3d0: {}", error_text(&e));
            return 3;
        }
    };
    let kgsl = kgsl.as_fd();
    // 1. Sizes a guest's RAM needs: one allocation each, its time; freed at once.
    for size in HEAP_SIZES {
        let t = Instant::now();
        match a_heap(path, size) {
            Ok(buf) => {
                let took = t.elapsed();
                drop(buf);
                println!("  {path} {:>5} MiB in one buffer: PASS in {} ms", size >> 20, took.as_millis());
            }
            Err(e) => println!("  {path} {:>5} MiB in one buffer: FAIL {}", size >> 20, why(&e)),
        }
    }
    // 2. One buffer as the guest's RAM: the CPU's map, KGSL's object of all of it.
    let buf = match a_heap(path, HEAP_BUF_BYTES) {
        Ok(b) => b,
        Err(e) => {
            println!("  FAIL the {} MiB buffer: {}", HEAP_BUF_BYTES >> 20, why(&e));
            return 1;
        }
    };
    // SAFETY: a shared map of the whole dma-buf; unmapped at the end of this child.
    let cpu = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            HEAP_BUF_BYTES as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            buf.as_raw_fd(),
            0,
        )
    };
    if cpu == libc::MAP_FAILED {
        println!("  FAIL mmap of the buffer: {}", why(&io::Error::last_os_error()));
        return 1;
    }
    let cpu = cpu as *mut u8;
    let child = match k_import(kgsl, buf.as_fd()) {
        Ok(id) => id,
        Err(e) => {
            println!("  FAIL GPUOBJ_IMPORT of the {} MiB buffer: {}", HEAP_BUF_BYTES >> 20, why(&e));
            return 1;
        }
    };
    println!("  PASS the {} MiB buffer mapped by the CPU and imported once (id {child})", HEAP_BUF_BYTES >> 20);
    // 3. Ranges of it bound into a VBO at offsets of their own (as a guest's buffers would be).
    let (vbo, base) = match k_vbo(kgsl, 4 << 30, 0) {
        Ok(v) => v,
        Err(e) => {
            println!("  FAIL a 4 GiB VBO: {}", why(&e));
            return 1;
        }
    };
    // (offset in the buffer, place in the VBO, length)
    let ranges: [(u64, u64, u64); 3] = [(0, 0, 1 << 20), (100 << 20, 16 << 20, 1 << 20), (255 << 20, 1 << 30, 1 << 20)];
    let bind = |op: u32, child_offset: u64, target_offset: u64, length: u64| {
        let mut range = KRange { child_offset, target_offset, length, child_id: child, op };
        let mut b = KRanges {
            ranges: &mut range as *mut KRange as u64,
            nents: 1,
            size: std::mem::size_of::<KRange>() as u32,
            id: vbo,
            ..Default::default()
        };
        ioctl(kgsl, K_BIND, &mut b)
    };
    // Steps 3 to 4b3 bind ranges of the import at child offsets that are not 0: the S23's KGSL can panic on that
    // (2026-12-09: a NULL dereference in kgsl_iopgtbl_map_child, the phone rebooted), so they run only when asked.
    let mut bound = false;
    let mut gpu_ok = false;
    if !risky {
        println!(
            "  skipped: ranges of the import at child offsets that are not 0 (`gpuctl heap --import-ranges`; can panic \
             the S23's kernel in kgsl_iopgtbl_map_child)"
        );
    } else {
        bound = true;
        for &(at, to, len) in &ranges {
            match bind(1, at, to, len) {
                Ok(()) => println!("  PASS bind buffer+{} MiB at VBO+{} MiB ({} KiB)", at >> 20, to >> 20, len >> 10),
                Err(e) => {
                    println!("  FAIL bind buffer+{} MiB at VBO+{} MiB: {}", at >> 20, to >> 20, why(&e));
                    bound = false;
                }
            }
        }
        // 4. The GPU writes into one range and copies from another: the CPU's map must see both (no copy of ours).
        if bound {
            gpu_ok = heap_gpu(kgsl, buf.as_fd(), cpu, base, &ranges);
        }
        // 4b. The same, the ranges bound in one call of several entries (drm2kgsl's paged arena binds that way), with
        //     offsets in the buffer that are not 0 and one that is at a place in the VBO that is not 0.
        for &(at, to, len) in &ranges {
            let _ = bind(2, at, to, len);
        }
        let set: [(u64, u64, u64); 7] = [
            (0, 32 << 20, 4096),
            (4096, 33 << 20, 4096),
            (512 << 10, 34 << 20, 4096),
            ((1 << 20) - 4096, 35 << 20, 4096),
            (1 << 20, 36 << 20, 4096),
            ((1 << 20) + 4096, 37 << 20, 4096),
            (2 << 20, 38 << 20, 4096),
        ];
        let mut entries: Vec<KRange> = set
            .iter()
            .map(|&(child_offset, target_offset, length)| KRange {
                child_offset,
                target_offset,
                length,
                child_id: child,
                op: 1,
            })
            .collect();
        let mut many = KRanges {
            ranges: entries.as_mut_ptr() as u64,
            nents: entries.len() as u32,
            size: std::mem::size_of::<KRange>() as u32,
            id: vbo,
            ..Default::default()
        };
        match ioctl(kgsl, K_BIND, &mut many) {
            Err(e) => println!("  FAIL bind of 7 ranges in one call: {}", why(&e)),
            Ok(()) => {
                println!(
                "  PASS bind of 7 ranges of 4 KiB in one call (buffer+0, 4 KiB, 512 KiB, 1 MiB - 4 KiB, 1 MiB, 1 MiB + 4 KiB, 2 MiB)"
            );
                gpu_ok &= heap_gpu(kgsl, buf.as_fd(), cpu, base, &set);
                for &(at, to, len) in &set {
                    let _ = bind(2, at, to, len);
                }
            }
        }
        // 4b2. If KGSL maps (length - child_offset) of an import (what 4b shows), asking for (length + child_offset)
        //      maps the length wanted: each range's length below is its 4 KiB plus its offset.
        let comp: [(u64, u64, u64); 4] = [
            (4096, 256 << 20, 8192),
            (512 << 10, 512 << 20, (512 << 10) + 4096),
            (2 << 20, 768 << 20, (2 << 20) + 4096),
            (100 << 20, 1280 << 20, (100 << 20) + 4096),
        ];
        let mut ok_comp = true;
        for &(at, to, len) in &comp {
            if let Err(e) = bind(1, at, to, len) {
                println!(
                    "  FAIL bind buffer+{} KiB at VBO+{} MiB, length {} KiB: {}",
                    at >> 10,
                    to >> 20,
                    len >> 10,
                    why(&e)
                );
                ok_comp = false;
            }
        }
        if ok_comp {
            println!(
            "  PASS bind of 4 ranges, each asked as its 4 KiB plus its offset (buffer+4 KiB, 512 KiB, 2 MiB, 100 MiB)"
        );
            let ok = heap_gpu(kgsl, buf.as_fd(), cpu, base, &comp);
            println!(
                "  KGSL maps (length - child_offset) of an import: {}",
                if ok { "yes, asking for (length + offset) maps it" } else { "not that alone (see the lines above)" }
            );
        }
        for &(at, to, len) in &comp {
            let _ = bind(2, at, to, len);
        }
        // 4b3. What that costs: (a) an offset past half the buffer (offset + length + offset beyond its end); (b) ranges
        //      side by side in the VBO, each asked longer than its place (does a bind cut the one before it?).
        let high = (200u64 << 20, 1536u64 << 20, (200u64 << 20) + 4096);
        match bind(1, high.0, high.1, high.2) {
            Ok(()) => {
                println!("  PASS bind buffer+200 MiB asked as 200 MiB + 4 KiB (past the buffer's end by its sum)");
                let _ = bind(2, high.0, high.1, high.2);
            }
            Err(e) => println!(
                "  FAIL bind buffer+200 MiB asked as 200 MiB + 4 KiB (past the buffer's end by its sum): {}",
                why(&e)
            ),
        }
        let side: [(u64, u64, u64); 3] = [
            (4096, 2048 << 20, 8192),
            (64 << 10, (2048 << 20) + 4096, (64 << 10) + 4096),
            (128 << 10, (2048 << 20) + 8192, (128 << 10) + 4096),
        ];
        let mut ok_side = true;
        for &(at, to, len) in &side {
            if let Err(e) = bind(1, at, to, len) {
                println!("  FAIL bind of a side-by-side range (buffer+{} KiB): {}", at >> 10, why(&e));
                ok_side = false;
            }
        }
        if ok_side {
            println!("  PASS bind of 3 pages side by side at VBO+2 GiB (buffer+4, 64, 128 KiB), each asked longer than its place");
            let ok = heap_gpu(kgsl, buf.as_fd(), cpu, base, &side);
            println!(
                "  side by side: {}",
                if ok { "each keeps its page" } else { "a bind cuts the ranges before it (see the lines above)" }
            );
        }
        for &(at, to, len) in side.iter().rev() {
            let _ = bind(2, at, to, len);
        }
        for &(at, to, len) in &ranges {
            let _ = bind(2, at, to, len);
        }
    }
    // 4c. The control of 4b: KGSL's own object (GPUOBJ_ALLOC) as the child, at an offset that is not 0.
    gpu_ok &= heap_own_child(kgsl, vbo, base);
    // 4d. KGSL's own memory as the guest's RAM.
    let (kgsl_gpu, kgsl_pages) = heap_kgsl_ram(kgsl, vbo, base, cpu);
    println!(
        "  KGSL's own memory as the guest's RAM: {}",
        match (kgsl_gpu, kgsl_pages) {
            (true, true) => "PASS",
            (true, false) => "FAIL: the GPU sees its ranges, but a page of it does not map alone (the tasks need that)",
            _ => "FAIL",
        }
    );
    // 4e. The guest's RAM as it is (a memfd), imported by address.
    let memfd_ram = heap_memfd_import(kgsl, vbo, base);
    println!("  the memfd RAM imported by address: {}", if memfd_ram { "PASS" } else { "FAIL" });
    // 5. What a bind costs (a guest buffer's map and unmap would pay it each time): on the import with --import-ranges,
    //    else on KGSL's own object (the import's bind path is the one that can panic).
    if risky {
        heap_bind_cost(kgsl, vbo, child, "the import");
    } else {
        let mut own = KAlloc { size: 1 << 20, ..Default::default() };
        match ioctl(kgsl, K_ALLOC, &mut own) {
            Ok(()) => {
                heap_bind_cost(kgsl, vbo, own.id, "KGSL's own object");
                k_release(kgsl, own.id);
            }
            Err(e) => println!("  FAIL KGSL's own 1 MiB object for the bind cost: {}", why(&e)),
        }
    }
    k_release(kgsl, vbo);
    k_release(kgsl, child);
    // SAFETY: the map made above.
    unsafe { libc::munmap(cpu as *mut libc::c_void, HEAP_BUF_BYTES as usize) };
    if bound && gpu_ok {
        0
    } else if kgsl_gpu && kgsl_pages {
        4
    } else if memfd_ram {
        5
    } else if kgsl_gpu {
        6
    } else {
        1
    }
}

/// A 4 KiB range of `child` (at its offset 0) bound and unbound 200 times at VBO+2 GiB: what one pair costs.
fn heap_bind_cost(kgsl: BorrowedFd<'_>, vbo: u32, child: u32, what: &str) {
    let bind = |op: u32, target_offset: u64| {
        let mut range = KRange { child_offset: 0, target_offset, length: 4096, child_id: child, op };
        let mut b = KRanges {
            ranges: &mut range as *mut KRange as u64,
            nents: 1,
            size: std::mem::size_of::<KRange>() as u32,
            id: vbo,
            ..Default::default()
        };
        ioctl(kgsl, K_BIND, &mut b)
    };
    let n = 200u32;
    let t = Instant::now();
    let mut fails = 0;
    let mut first_error = None;
    for i in 0..n {
        let to = (2u64 << 30) + u64::from(i) * 4096;
        for op in [1, 2] {
            if let Err(e) = bind(op, to) {
                fails += 1;
                first_error.get_or_insert(format!("op {op} at pair {i}: {}", why(&e)));
                break;
            }
        }
    }
    println!(
        "  a 4 KiB range of {what} bound and unbound {n} times: {} us each pair{}",
        t.elapsed().as_micros() / u128::from(n),
        if let Some(e) = &first_error { format!(" ({fails} failed; the first: {e})") } else { String::new() }
    );
}

/// KGSL's own 4 MiB object bound into the VBO by ranges at offsets 0, 4 KiB and 2 MiB: whether a child offset that is
/// not 0 works at all on this kernel (it does for drm2kgsl's udmabuf arena on the S24 Ultra), or only for imports.
fn heap_own_child(kgsl: BorrowedFd<'_>, vbo: u32, base: u64) -> bool {
    const OWN: u64 = 4 << 20;
    let mut a = KAlloc { size: OWN, ..Default::default() };
    if let Err(e) = ioctl(kgsl, K_ALLOC, &mut a) {
        println!("  FAIL KGSL's own 4 MiB object: {}", why(&e));
        return false;
    }
    // SAFETY: KGSL's object at its id; unmapped below.
    let cpu = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            OWN as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            kgsl.as_raw_fd(),
            (i64::from(a.id)) << 12,
        )
    };
    if cpu == libc::MAP_FAILED {
        println!("  FAIL mmap of KGSL's own object: {}", why(&io::Error::last_os_error()));
        k_release(kgsl, a.id);
        return false;
    }
    let set: [(u64, u64, u64); 3] =
        [(0, 128 << 20, 1 << 20), (4096, 144 << 20, 1 << 20), (2 << 20, 160 << 20, 1 << 20)];
    let mut entries: Vec<KRange> = set
        .iter()
        .map(|&(child_offset, target_offset, length)| KRange {
            child_offset,
            target_offset,
            length,
            child_id: a.id,
            op: 1,
        })
        .collect();
    let mut many = KRanges {
        ranges: entries.as_mut_ptr() as u64,
        nents: entries.len() as u32,
        size: std::mem::size_of::<KRange>() as u32,
        id: vbo,
        ..Default::default()
    };
    let ok = match ioctl(kgsl, K_BIND, &mut many) {
        Err(e) => {
            println!("  FAIL bind of KGSL's own object by 3 ranges: {}", why(&e));
            false
        }
        Ok(()) => {
            println!(
                "  PASS bind of KGSL's own object by 3 ranges (+0 at VBO+128 MiB, +4 KiB at +144, +2 MiB at +160)"
            );
            // No dma-buf to sync: KGSL's descriptor stands in (the sync ioctl fails on it and is ignored).
            let ok = heap_gpu(kgsl, kgsl, cpu as *mut u8, base, &set);
            for e in entries.iter_mut() {
                e.op = 2;
            }
            many.ranges = entries.as_mut_ptr() as u64;
            let _ = ioctl(kgsl, K_BIND, &mut many);
            ok
        }
    };
    // SAFETY: the map made above.
    unsafe { libc::munmap(cpu, OWN as usize) };
    k_release(kgsl, a.id);
    ok
}

/// The guest's RAM as it is (a memfd), imported into KGSL by address through a second view of it (a map of a second
/// open of the memfd, closed at once: KGSL refuses an address whose file is in the fd table, `svm_routes`), without
/// USE_CPU_MAP, so KGSL gives it an address of its own; ranges of it bound into the VBO; the GPU's writes read through
/// the memfd's own map (what the guest's tasks map). If this passes, nothing of the RAM, the tasks or the helpers
/// changes: only how drm2kgsl's arena child is made.
fn heap_memfd_import(kgsl: BorrowedFd<'_>, vbo: u32, base: u64) -> bool {
    const RAM: u64 = 256 << 20;
    let memfd = match xh_core::fd::sealed_memfd(c"gpuctl-heap-ram", 0, RAM) {
        Ok(fd) => fd,
        Err(e) => {
            println!("  FAIL a {} MiB memfd: {}", RAM >> 20, error_text(&e));
            return false;
        }
    };
    let map = |fd: RawFd| {
        // SAFETY: a shared map of the whole memfd; unmapped below.
        unsafe {
            libc::mmap(std::ptr::null_mut(), RAM as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0)
        }
    };
    let own = map(memfd.as_raw_fd());
    let path = std::ffi::CString::new(format!("/proc/self/fd/{}", memfd.as_raw_fd())).unwrap_or_default();
    // SAFETY: opens a path; closed at once below.
    let second = unsafe { libc::open(path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
    let view = if second >= 0 { map(second) } else { libc::MAP_FAILED };
    if second >= 0 {
        // SAFETY: the second open; its map keeps the pages.
        unsafe { libc::close(second) };
    }
    if own == libc::MAP_FAILED || view == libc::MAP_FAILED {
        println!("  FAIL the memfd's maps: {}", why(&io::Error::last_os_error()));
        return false;
    }
    let own = own as *mut u8;
    // Prefaulted, as xnuhost's RAM is (`ram-prefault`): KGSL pins pages that exist.
    // SAFETY: inside the map.
    unsafe { std::ptr::write_bytes(own, 0, RAM as usize) };
    let t = Instant::now();
    let mut virtaddr: u64 = view as u64;
    let mut req = KImport {
        private: &mut virtaddr as *mut u64 as u64,
        priv_len: 8,
        flags: K_IOCOHERENT,
        kind: 2, // KGSL_USER_MEM_TYPE_ADDR
        ..Default::default()
    };
    let ok = match ioctl(kgsl, K_IMPORT, &mut req) {
        Err(e) => {
            println!("  FAIL import of the memfd's {} MiB by address (io-coherent): {}", RAM >> 20, why(&e));
            false
        }
        Ok(()) => {
            let id = req.id;
            let mut info = KInfo { id, ..Default::default() };
            let _ = ioctl(kgsl, K_INFO, &mut info);
            println!(
                "  PASS the memfd's {} MiB imported by address in {} ms (id {id}, GPU address 0x{:x}, {} KiB)",
                RAM >> 20,
                t.elapsed().as_millis(),
                info.gpuaddr,
                info.size >> 10
            );
            let set: [(u64, u64, u64); 6] = [
                (0, 3584 << 20, 4096),
                (4096, (3584 << 20) + (64 << 10), 4096),
                (512 << 10, (3584 << 20) + (128 << 10), 4096),
                (2 << 20, (3584 << 20) + (192 << 10), 8192),
                (100 << 20, (3584 << 20) + (256 << 10), 1 << 20),
                ((255 << 20) + 4096, (3584 << 20) + (2 << 20), 4096),
            ];
            let mut entries: Vec<KRange> = set
                .iter()
                .map(|&(child_offset, target_offset, length)| KRange {
                    child_offset,
                    target_offset,
                    length,
                    child_id: id,
                    op: 1,
                })
                .collect();
            let mut many = KRanges {
                ranges: entries.as_mut_ptr() as u64,
                nents: entries.len() as u32,
                size: std::mem::size_of::<KRange>() as u32,
                id: vbo,
                ..Default::default()
            };
            let ok = match ioctl(kgsl, K_BIND, &mut many) {
                Err(e) => {
                    println!("  FAIL bind of the memfd import by 6 ranges: {}", why(&e));
                    false
                }
                Ok(()) => {
                    println!("  PASS bind of the memfd import by 6 ranges (+0, 4 KiB, 512 KiB, 2 MiB, 100 MiB, 255 MiB + 4 KiB)");
                    // No dma-buf: KGSL's descriptor stands in for the sync (ignored); read through the memfd's own map.
                    let ok = heap_gpu(kgsl, kgsl, own, base, &set);
                    for e in entries.iter_mut() {
                        e.op = 2;
                    }
                    many.ranges = entries.as_mut_ptr() as u64;
                    let _ = ioctl(kgsl, K_BIND, &mut many);
                    ok
                }
            };
            k_release(kgsl, id);
            ok
        }
    };
    // SAFETY: the maps made above.
    unsafe {
        libc::munmap(own as *mut libc::c_void, RAM as usize);
        libc::munmap(view, RAM as usize);
    }
    ok
}

/// MB/s of the CPU writing `bytes` at `at`, twice (the first pass also takes the page faults of a lazy map).
fn cpu_write_speed(at: *mut u8, bytes: usize) -> (u64, u64) {
    let pass = || {
        let t = Instant::now();
        // SAFETY: the caller's map is at least `bytes` long and writable.
        unsafe { std::ptr::write_bytes(at, 0x5a, bytes) };
        (bytes as u64 >> 20) * 1_000_000 / (t.elapsed().as_micros().max(1) as u64)
    };
    (pass(), pass())
}

/// KGSL's own memory as the guest's RAM (its page path binds child offsets right, 4c): one large object, cached and
/// IO-coherent, its allocation timed, the CPU's write speed through its map (against the heap buffer's), and ranges
/// across all of it bound into the VBO without the import's length workaround. Returns whether the GPU saw the ranges
/// right, and whether one page of the object maps alone (what the guest's tasks do with the RAM, `task.rs`
/// `ram_offset`).
fn heap_kgsl_ram(kgsl: BorrowedFd<'_>, vbo: u32, base: u64, heap_cpu: *mut u8) -> (bool, bool) {
    const K_WRITEBACK: u64 = 3 << 26;
    const RAM: u64 = 1 << 30;
    for size in [RAM, 2 << 30] {
        let t = Instant::now();
        let mut a = KAlloc { size, flags: K_IOCOHERENT | K_WRITEBACK, ..Default::default() };
        match ioctl(kgsl, K_ALLOC, &mut a) {
            Ok(()) => {
                println!(
                    "  KGSL's own memory, {} MiB in one object (cached, IO-coherent): PASS in {} ms",
                    size >> 20,
                    t.elapsed().as_millis()
                );
                k_release(kgsl, a.id);
            }
            Err(e) => println!(
                "  KGSL's own memory, {} MiB in one object (cached, IO-coherent): FAIL {}",
                size >> 20,
                why(&e)
            ),
        }
    }
    let mut a = KAlloc { size: RAM, flags: K_IOCOHERENT | K_WRITEBACK, ..Default::default() };
    if let Err(e) = ioctl(kgsl, K_ALLOC, &mut a) {
        println!("  FAIL KGSL's own {} MiB object: {}", RAM >> 20, why(&e));
        return (false, false);
    }
    let mut info = KInfo { id: a.id, ..Default::default() };
    let _ = ioctl(kgsl, K_INFO, &mut info);
    println!("  KGSL's object: flags 0x{:x} as KGSL keeps them (cache mode {})", info.flags, (info.flags >> 26) & 3);
    // SAFETY: KGSL's object at its id; unmapped below.
    let cpu = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            RAM as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            kgsl.as_raw_fd(),
            (i64::from(a.id)) << 12,
        )
    };
    if cpu == libc::MAP_FAILED {
        println!("  FAIL mmap of KGSL's {} MiB object: {}", RAM >> 20, why(&io::Error::last_os_error()));
        k_release(kgsl, a.id);
        return (false, false);
    }
    let cpu = cpu as *mut u8;
    let n = 256usize << 20;
    let (k1, k2) = cpu_write_speed(cpu, n);
    let (h1, h2) = cpu_write_speed(heap_cpu, n);
    println!("  CPU writes 256 MiB: KGSL's object {k1} then {k2} MB/s; the heap buffer {h1} then {h2} MB/s");
    // The guest's tasks map single pages of the RAM at their offsets: can a page of a KGSL object be mapped alone?
    let mut pages = true;
    for (what, offset) in [("its first page", 0i64), ("its second page", 4096)] {
        // SAFETY: a 4 KiB map of KGSL's object, unmapped at once.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                kgsl.as_raw_fd(),
                ((i64::from(a.id)) << 12) + offset,
            )
        };
        if p == libc::MAP_FAILED {
            println!("  a map of {what} alone of KGSL's object: FAIL {}", why(&io::Error::last_os_error()));
            pages = false;
        } else {
            println!("  a map of {what} alone of KGSL's object: PASS");
            // SAFETY: the map made above.
            unsafe { libc::munmap(p, 4096) };
        }
    }
    let set: [(u64, u64, u64); 3] = [
        (4096, 3072 << 20, 4096),
        (600 << 20, (3072 << 20) + (64 << 10), 4096),
        (1020 << 20, (3072 << 20) + (128 << 10), 4096),
    ];
    let mut entries: Vec<KRange> = set
        .iter()
        .map(|&(child_offset, target_offset, length)| KRange {
            child_offset,
            target_offset,
            length,
            child_id: a.id,
            op: 1,
        })
        .collect();
    let mut many = KRanges {
        ranges: entries.as_mut_ptr() as u64,
        nents: entries.len() as u32,
        size: std::mem::size_of::<KRange>() as u32,
        id: vbo,
        ..Default::default()
    };
    let ok = match ioctl(kgsl, K_BIND, &mut many) {
        Err(e) => {
            println!("  FAIL bind of KGSL's object by 3 ranges: {}", why(&e));
            false
        }
        Ok(()) => {
            println!(
                "  PASS bind of KGSL's {} MiB object by 3 pages (+4 KiB, +600 MiB, +1020 MiB), lengths as they are",
                RAM >> 20
            );
            let ok = heap_gpu(kgsl, kgsl, cpu, base, &set);
            for e in entries.iter_mut() {
                e.op = 2;
            }
            many.ranges = entries.as_mut_ptr() as u64;
            let _ = ioctl(kgsl, K_BIND, &mut many);
            ok
        }
    };
    // SAFETY: the map made above.
    unsafe { libc::munmap(cpu as *mut libc::c_void, RAM as usize) };
    k_release(kgsl, a.id);
    (ok, pages)
}

/// DMA_BUF_IOCTL_SYNC (linux/dma-buf.h): `_IOW('b', 0, struct dma_buf_sync { u64 flags })`.
const DMA_BUF_SYNC: u32 = xh_core::ioctl::iow(b'b', 0, 8);
const DMA_BUF_SYNC_RW: u64 = 3;
const DMA_BUF_SYNC_END: u64 = 4;

/// Begins (`end` false) or ends the CPU's access to a dma-buf: its cache made coherent with the device's view.
fn dmabuf_sync(buf: BorrowedFd<'_>, end: bool) {
    let mut flags: u64 = DMA_BUF_SYNC_RW | if end { DMA_BUF_SYNC_END } else { 0 };
    // SAFETY: DMA_BUF_IOCTL_SYNC with its structure.
    let _ = unsafe { xh_core::ioctl::ioctl(buf.as_raw_fd(), DMA_BUF_SYNC, &mut flags) };
}

/// One command buffer: a CP_MEM_WRITE into the command buffer's own object (the control: did the GPU run it), one into
/// each bound range, and a CP_MEM_TO_MEM from the second range to the third; each read back through the CPU's map.
fn heap_gpu(kgsl: BorrowedFd<'_>, buf: BorrowedFd<'_>, cpu: *mut u8, base: u64, ranges: &[(u64, u64, u64)]) -> bool {
    const SEEDED: u32 = 0x00c0_ffee;
    let mut a = KAlloc { size: 4096, ..Default::default() };
    if let Err(e) = ioctl(kgsl, K_ALLOC, &mut a) {
        println!("  FAIL the command buffer (GPUOBJ_ALLOC): {}", why(&e));
        return false;
    }
    let mut info = KInfo { id: a.id, ..Default::default() };
    let _ = ioctl(kgsl, K_INFO, &mut info);
    // SAFETY: KGSL's object of 4 KiB at its id; unmapped below.
    let ib = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            4096,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            kgsl.as_raw_fd(),
            (i64::from(a.id)) << 12,
        )
    };
    if ib == libc::MAP_FAILED {
        println!("  FAIL mmap of the command buffer: {}", why(&io::Error::last_os_error()));
        k_release(kgsl, a.id);
        return false;
    }
    let ib = ib as *mut u32;
    let control = 2048 / 4;
    let mut words =
        vec![pkt7(0x3d, 3), (info.gpuaddr + 2048) as u32, ((info.gpuaddr + 2048) >> 32) as u32, 0x600d_cafe];
    for (i, &(_, to, _)) in ranges.iter().enumerate() {
        let gpu = base + to + 64;
        words.extend([pkt7(0x3d, 3), gpu as u32, (gpu >> 32) as u32, 0xa000_0000 | i as u32]);
    }
    let (s_at, s_gpu) = (ranges[1].0 + 256, base + ranges[1].1 + 256);
    let (c_at, c_gpu) = (ranges[2].0 + 512, base + ranges[2].1 + 512);
    words.extend([pkt7(0x73, 5), 0, c_gpu as u32, (c_gpu >> 32) as u32, s_gpu as u32, (s_gpu >> 32) as u32]);
    words.push(pkt7(0x10, 0));
    dmabuf_sync(buf, false);
    // SAFETY: inside the maps (the command buffer: 4 KiB; the heap buffer: HEAP_BUF_BYTES).
    unsafe {
        for (i, &w) in words.iter().enumerate() {
            ib.add(i).write_volatile(w);
        }
        ib.add(control).write_volatile(0);
        for &(at, _, _) in ranges {
            (cpu.add(at as usize + 64) as *mut u32).write_volatile(0);
        }
        (cpu.add(s_at as usize) as *mut u32).write_volatile(SEEDED);
        (cpu.add(c_at as usize) as *mut u32).write_volatile(0);
    }
    dmabuf_sync(buf, true);
    let mut ok = false;
    let mut ctxt = KDrawCtxtCreate { flags: 0x0000_0001 | 0x0000_0002 | 0x0000_0010, drawctxt_id: 0 };
    match ioctl(kgsl, K_DRAWCTXT_CREATE, &mut ctxt) {
        Err(e) => println!("  FAIL DRAWCTXT_CREATE: {}", why(&e)),
        Ok(()) => {
            let mut cmd =
                KCmdObj { offset: 0, gpuaddr: info.gpuaddr, size: (words.len() * 4) as u64, flags: 1, id: a.id };
            let mut g = KGpuCmd {
                cmdlist: &mut cmd as *mut KCmdObj as u64,
                cmdsize: std::mem::size_of::<KCmdObj>() as u32,
                numcmds: 1,
                context_id: ctxt.drawctxt_id,
                ..Default::default()
            };
            match ioctl(kgsl, K_GPU_COMMAND, &mut g) {
                Err(e) => println!("  FAIL GPU_COMMAND: {}", why(&e)),
                Ok(()) => {
                    let mut w = KWaitTs { context_id: ctxt.drawctxt_id, timestamp: g.timestamp, timeout: 2000 };
                    match ioctl(kgsl, K_WAIT_TS, &mut w) {
                        Err(e) => println!("  FAIL WAIT_TS: {}", why(&e)),
                        Ok(()) => {
                            dmabuf_sync(buf, false);
                            let read = |at: u64| {
                                // SAFETY: inside the heap buffer's map.
                                unsafe { (cpu.add(at as usize) as *const u32).read_volatile() }
                            };
                            let verdict = |got: u32, want: u32| {
                                if got == want {
                                    "PASS".to_string()
                                } else {
                                    format!("FAIL (0x{got:x})")
                                }
                            };
                            // SAFETY: inside the command buffer's map.
                            let c = unsafe { ib.add(control).read_volatile() };
                            println!(
                                "  control: GPU write into the command buffer's own object: {}",
                                verdict(c, 0x600d_cafe)
                            );
                            ok = c == 0x600d_cafe;
                            for (i, &(at, to, _)) in ranges.iter().enumerate() {
                                let want = 0xa000_0000 | i as u32;
                                let got = read(at + 64);
                                println!(
                                    "  GPU write at VBO+{} KiB seen by the CPU at buffer+{} KiB: {}",
                                    to >> 10,
                                    at >> 10,
                                    verdict(got, want)
                                );
                                ok &= got == want;
                            }
                            let got = read(c_at);
                            println!(
                                "  GPU copy of a CPU-written word (buffer+{} KiB -> buffer+{} KiB): {}",
                                ranges[1].0 >> 10,
                                ranges[2].0 >> 10,
                                verdict(got, SEEDED)
                            );
                            ok &= got == SEEDED;
                            dmabuf_sync(buf, true);
                        }
                    }
                }
            }
            let mut d = KDrawCtxtDestroy { drawctxt_id: ctxt.drawctxt_id };
            let _ = ioctl(kgsl, K_DRAWCTXT_DESTROY, &mut d);
        }
    }
    // SAFETY: the map made above.
    unsafe { libc::munmap(ib as *mut libc::c_void, 4096) };
    k_release(kgsl, a.id);
    ok
}

// ---- blobs: each GPU buffer a whole dma-heap buffer (the host-blob route without udmabuf) ----------------------------
// With no zero-copy route to the guest's RAM on the S23 (`gpuctl heap`), the route left gives each guest GPU buffer
// memory of its own: a /dev/dma_heap/system buffer, imported into KGSL whole and bound into the VBO at child offset 0
// (the import's bind at other offsets maps wrong and can panic the kernel), mapped by the guest's tasks page by page.
// This step checks that on the phone, many times over, before any of it is built.
const BLOB_SIZES: [u64; 6] = [4096, 64 << 10, 1 << 20, 4 << 20, 16 << 20, 64 << 20];
const BLOB_ROUNDS: u32 = 50;
const BLOB_PAIRS: u32 = 300;
/// Each buffer's place in the VBO: its index times this (more than the largest buffer).
const BLOB_SLOT: u64 = 128 << 20;

/// One buffer of a round: the dma-buf, the CPU's map of all of it, KGSL's object of it.
struct Blob {
    fd: OwnedFd,
    cpu: *mut u8,
    size: u64,
    id: u32,
}

impl Blob {
    /// A heap buffer of `size`, mapped and imported. Err(what failed).
    fn new(kgsl: BorrowedFd<'_>, size: u64) -> Result<Blob, String> {
        let fd = a_heap("/dev/dma_heap/system", size).map_err(|e| format!("a {size}-byte heap buffer: {}", why(&e)))?;
        // SAFETY: a shared map of the whole dma-buf; unmapped in drop.
        let cpu = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if cpu == libc::MAP_FAILED {
            return Err(format!("mmap of a {size}-byte buffer: {}", why(&io::Error::last_os_error())));
        }
        let mut b = Blob { fd, cpu: cpu as *mut u8, size, id: 0 };
        b.id =
            k_import(kgsl, b.fd.as_fd()).map_err(|e| format!("GPUOBJ_IMPORT of a {size}-byte buffer: {}", why(&e)))?;
        Ok(b)
    }

    fn write(&self, at: u64, v: u32) {
        assert!(at + 4 <= self.size);
        dmabuf_sync(self.fd.as_fd(), false);
        // SAFETY: inside the map (checked above).
        unsafe { (self.cpu.add(at as usize) as *mut u32).write_volatile(v) };
        dmabuf_sync(self.fd.as_fd(), true);
    }

    fn read(&self, at: u64) -> u32 {
        assert!(at + 4 <= self.size);
        dmabuf_sync(self.fd.as_fd(), false);
        // SAFETY: inside the map (checked above).
        let v = unsafe { (self.cpu.add(at as usize) as *const u32).read_volatile() };
        dmabuf_sync(self.fd.as_fd(), true);
        v
    }
}

impl Drop for Blob {
    fn drop(&mut self) {
        // SAFETY: the map made in new.
        unsafe { libc::munmap(self.cpu as *mut libc::c_void, self.size as usize) };
    }
}

/// Runs `words` (PM4) as one command buffer on a context of its own and waits for it (2 s). Err(what failed).
fn run_ib(kgsl: BorrowedFd<'_>, words: &[u32]) -> Result<(), String> {
    let bytes = (words.len() * 4).next_multiple_of(4096) as u64;
    let mut a = KAlloc { size: bytes, ..Default::default() };
    ioctl(kgsl, K_ALLOC, &mut a).map_err(|e| format!("the command buffer (GPUOBJ_ALLOC): {}", why(&e)))?;
    let mut info = KInfo { id: a.id, ..Default::default() };
    let _ = ioctl(kgsl, K_INFO, &mut info);
    // SAFETY: KGSL's object at its id; unmapped below.
    let ib = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            bytes as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            kgsl.as_raw_fd(),
            (i64::from(a.id)) << 12,
        )
    };
    if ib == libc::MAP_FAILED {
        let e = io::Error::last_os_error();
        k_release(kgsl, a.id);
        return Err(format!("mmap of the command buffer: {}", why(&e)));
    }
    // SAFETY: inside the map (bytes >= the words).
    unsafe {
        for (i, &w) in words.iter().enumerate() {
            (ib as *mut u32).add(i).write_volatile(w);
        }
    }
    let r;
    let mut ctxt = KDrawCtxtCreate { flags: 0x0000_0001 | 0x0000_0002 | 0x0000_0010, drawctxt_id: 0 };
    match ioctl(kgsl, K_DRAWCTXT_CREATE, &mut ctxt) {
        Err(e) => r = Err(format!("DRAWCTXT_CREATE: {}", why(&e))),
        Ok(()) => {
            let mut cmd =
                KCmdObj { offset: 0, gpuaddr: info.gpuaddr, size: (words.len() * 4) as u64, flags: 1, id: a.id };
            let mut g = KGpuCmd {
                cmdlist: &mut cmd as *mut KCmdObj as u64,
                cmdsize: std::mem::size_of::<KCmdObj>() as u32,
                numcmds: 1,
                context_id: ctxt.drawctxt_id,
                ..Default::default()
            };
            r = match ioctl(kgsl, K_GPU_COMMAND, &mut g) {
                Err(e) => Err(format!("GPU_COMMAND: {}", why(&e))),
                Ok(()) => {
                    let mut w = KWaitTs { context_id: ctxt.drawctxt_id, timestamp: g.timestamp, timeout: 2000 };
                    ioctl(kgsl, K_WAIT_TS, &mut w).map_err(|e| format!("WAIT_TS: {}", why(&e)))
                }
            };
            let mut d = KDrawCtxtDestroy { drawctxt_id: ctxt.drawctxt_id };
            let _ = ioctl(kgsl, K_DRAWCTXT_DESTROY, &mut d);
        }
    }
    // SAFETY: the map made above.
    unsafe { libc::munmap(ib, bytes as usize) };
    k_release(kgsl, a.id);
    r
}

/// One whole buffer bound (op 1) or unbound (op 2) at `target_offset` of the VBO, child offset 0.
fn bind_whole(kgsl: BorrowedFd<'_>, vbo: u32, child: u32, target_offset: u64, length: u64, op: u32) -> io::Result<()> {
    let mut range = KRange { child_offset: 0, target_offset, length, child_id: child, op };
    let mut b = KRanges {
        ranges: &mut range as *mut KRange as u64,
        nents: 1,
        size: std::mem::size_of::<KRange>() as u32,
        id: vbo,
        ..Default::default()
    };
    ioctl(kgsl, K_BIND, &mut b)
}

/// Whether one page of a heap buffer maps alone at its offset (the guest's tasks map memory page by page), and is the
/// same memory as the whole buffer's map.
fn blobs_page_map() -> bool {
    let size = 1u64 << 20;
    let fd = match a_heap("/dev/dma_heap/system", size) {
        Ok(fd) => fd,
        Err(e) => {
            println!("  FAIL a 1 MiB heap buffer: {}", why(&e));
            return false;
        }
    };
    let map = |len: u64, off: u64| {
        // SAFETY: a shared map of [off, off + len) of the dma-buf; unmapped below.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                off as i64,
            )
        };
        (p != libc::MAP_FAILED).then_some(p as *mut u32).ok_or_else(io::Error::last_os_error)
    };
    let whole = match map(size, 0) {
        Ok(p) => p,
        Err(e) => {
            println!("  FAIL mmap of the whole 1 MiB buffer: {}", why(&e));
            return false;
        }
    };
    let mut ok = true;
    for (what, off) in [("its second page", 4096u64), ("its last page", size - 4096)] {
        match map(4096, off) {
            Err(e) => {
                println!("  a map of {what} alone of a heap buffer: FAIL {}", why(&e));
                ok = false;
            }
            Ok(page) => {
                let v = 0x5a5a_0000 | (off >> 12) as u32;
                dmabuf_sync(fd.as_fd(), false);
                // SAFETY: word 8 of the page's map, and the same word of the whole map.
                let got = unsafe {
                    page.add(8).write_volatile(v);
                    whole.add((off / 4) as usize + 8).read_volatile()
                };
                dmabuf_sync(fd.as_fd(), true);
                let same = got == v;
                println!(
                    "  a map of {what} alone of a heap buffer: {}",
                    if same {
                        "PASS, the same memory as the whole map's".to_owned()
                    } else {
                        format!("FAIL (0x{got:x})")
                    }
                );
                ok &= same;
                // SAFETY: the map made above.
                unsafe { libc::munmap(page as *mut libc::c_void, 4096) };
            }
        }
    }
    // SAFETY: the map made above.
    unsafe { libc::munmap(whole as *mut libc::c_void, size as usize) };
    ok
}

/// One round: a buffer of each of BLOB_SIZES, each imported whole and bound at child offset 0 at its slot; the GPU
/// writes the first and the last page of each and copies a CPU-written word from the first buffer to the last one's
/// last page; the CPU reads all of it back; all unbound and freed. Err(what failed).
fn blobs_round(kgsl: BorrowedFd<'_>, vbo: u32, base: u64, round: u32) -> Result<(), String> {
    const SEEDED: u32 = 0x00c0_ffee;
    let mut blobs = Vec::new();
    for size in BLOB_SIZES {
        blobs.push(Blob::new(kgsl, size)?);
    }
    let mut bound = Vec::new();
    let mut r = Ok(());
    for (i, b) in blobs.iter().enumerate() {
        let to = i as u64 * BLOB_SLOT;
        match bind_whole(kgsl, vbo, b.id, to, b.size, 1) {
            Ok(()) => bound.push((b.id, to, b.size)),
            Err(e) => {
                r = Err(format!("bind of the whole {}-byte buffer at VBO+{} MiB: {}", b.size, to >> 20, why(&e)));
                break;
            }
        }
    }
    let tag = |i: usize, last: bool| 0xb000_0000 | (round << 8) | ((i as u32) << 1) | u32::from(last);
    let first = &blobs[0];
    let lastb = &blobs[blobs.len() - 1];
    let copy_to = lastb.size - 512;
    if r.is_ok() {
        for b in &blobs {
            b.write(64, 0);
            b.write(b.size - 4096 + 128, 0);
        }
        first.write(256, SEEDED ^ round);
        lastb.write(copy_to, 0);
        let mut words = Vec::new();
        for (i, b) in blobs.iter().enumerate() {
            let at = base + i as u64 * BLOB_SLOT;
            for (off, last) in [(64u64, false), (b.size - 4096 + 128, true)] {
                let gpu = at + off;
                words.extend([pkt7(0x3d, 3), gpu as u32, (gpu >> 32) as u32, tag(i, last)]);
            }
        }
        let (src, dst) = (base + 256, base + (blobs.len() as u64 - 1) * BLOB_SLOT + copy_to);
        words.extend([pkt7(0x73, 5), 0, dst as u32, (dst >> 32) as u32, src as u32, (src >> 32) as u32]);
        words.push(pkt7(0x10, 0));
        r = run_ib(kgsl, &words);
        if r.is_ok() {
            'check: for (i, b) in blobs.iter().enumerate() {
                for (off, last) in [(64u64, false), (b.size - 4096 + 128, true)] {
                    let got = b.read(off);
                    if got != tag(i, last) {
                        r = Err(format!(
                            "the GPU's write at +{off} of the {}-byte buffer: read 0x{got:x}, want 0x{:x}",
                            b.size,
                            tag(i, last)
                        ));
                        break 'check;
                    }
                }
            }
        }
        if r.is_ok() {
            let got = lastb.read(copy_to);
            if got != SEEDED ^ round {
                r = Err(format!("the GPU's copy between buffers: read 0x{got:x}, want 0x{:x}", SEEDED ^ round));
            }
        }
    }
    for &(id, to, len) in &bound {
        if let Err(e) = bind_whole(kgsl, vbo, id, to, len, 2) {
            r = r.and(Err(format!("unbind at VBO+{} MiB: {}", to >> 20, why(&e))));
        }
    }
    for b in &blobs {
        k_release(kgsl, b.id);
    }
    r
}

fn blobs_child(_: u64) -> i32 {
    let kgsl = match open("/dev/kgsl-3d0", true) {
        Ok(fd) => fd,
        Err(e) => {
            println!("  /dev/kgsl-3d0: {}", error_text(&e));
            return 3;
        }
    };
    let kgsl = kgsl.as_fd();
    let pages = blobs_page_map();
    let (vbo, base) = match k_vbo(kgsl, 1 << 30, 0) {
        Ok(v) => v,
        Err(e) => {
            println!("  FAIL a 1 GiB VBO: {}", why(&e));
            return 1;
        }
    };
    let t = Instant::now();
    let mut rounds_ok = 0;
    for round in 0..BLOB_ROUNDS {
        if let Err(e) = blobs_round(kgsl, vbo, base, round) {
            println!("  FAIL round {} of {BLOB_ROUNDS}: {e}", round + 1);
            break;
        }
        rounds_ok += 1;
    }
    println!(
        "  {rounds_ok} of {BLOB_ROUNDS} rounds of {} buffers (4 KiB to 64 MiB) imported whole, bound at child offset 0, \
         their first and last pages written and one word copied by the GPU, read back by the CPU: {} ({} ms)",
        BLOB_SIZES.len(),
        if rounds_ok == BLOB_ROUNDS { "PASS" } else { "FAIL" },
        t.elapsed().as_millis()
    );
    // What a whole buffer's bind and unbind cost (each guest buffer's creation and end would pay it once).
    let mut cost_ok = false;
    match Blob::new(kgsl, 16 << 20) {
        Err(e) => println!("  FAIL the bind cost's 16 MiB buffer: {e}"),
        Ok(b) => {
            let t = Instant::now();
            let mut first_error = None;
            let mut pairs = 0u32;
            'pairs: for _ in 0..BLOB_PAIRS {
                for op in [1, 2] {
                    if let Err(e) = bind_whole(kgsl, vbo, b.id, 0, b.size, op) {
                        first_error = Some(format!("op {op} at pair {}: {}", pairs + 1, why(&e)));
                        break 'pairs;
                    }
                }
                pairs += 1;
            }
            println!(
                "  a whole 16 MiB buffer bound and unbound {pairs} times: {} us each pair{}",
                t.elapsed().as_micros() / u128::from(pairs.max(1)),
                if let Some(e) = &first_error { format!(" (FAIL {e})") } else { String::new() }
            );
            cost_ok = first_error.is_none();
            k_release(kgsl, b.id);
        }
    }
    k_release(kgsl, vbo);
    if pages && rounds_ok == BLOB_ROUNDS && cost_ok {
        0
    } else {
        1
    }
}

// ---- useraddr: user memory imported into KGSL by address, a control beside the guest RAM's memfd -----------------
// `routes` and `heap` found KGSL refusing a memfd by address (EINVAL, every flag), but tried no other memory: is the
// call wrong, or the memfd refused? Qualcomm's own Vulkan driver takes host pointers (iDroid's GPU host gives it a
// memfd region that way), so this tries each kind of memory, both ioctls and four flag sets, and checks a GPU write.
#[repr(C)]
#[derive(Default)]
struct KMapUserMem {
    fd: i32,
    gpuaddr: u64,
    len: u64,
    offset: u64,
    hostptr: u64,
    memtype: u32,
    flags: u32,
}
const K_MAP_USER_MEM: u32 = iowr(0x15, std::mem::size_of::<KMapUserMem>());
/// IOCTL_KGSL_SHAREDMEM_FREE: `_IOW(0x09, 0x21, struct kgsl_sharedmem_free { unsigned long gpuaddr })`.
const K_SHAREDMEM_FREE: u32 = iow(0x21, 8);
const USERADDR_BYTES: u64 = 16 << 20;

/// The memory a try imports: where it is mapped (the import's address), and a map of the same pages the CPU checks
/// through (the same one, or the memfd's own map, as the guest's tasks would).
struct UserMem {
    at: *mut u8,
    check: *mut u8,
    maps: Vec<*mut libc::c_void>,
    _fd: Option<OwnedFd>,
}

impl Drop for UserMem {
    fn drop(&mut self) {
        for &m in &self.maps {
            // SAFETY: maps of USERADDR_BYTES made in user_mem.
            unsafe { libc::munmap(m, USERADDR_BYTES as usize) };
        }
    }
}

/// Memory of `kind`: 0 anonymous private, 1 anonymous shared, 2 a memfd mapped through a second open closed at once
/// (in no fd table, what xnuhost would do), 3 a memfd mapped with its descriptor open. Prefaulted.
fn user_mem(kind: u32) -> io::Result<UserMem> {
    let map = |flags: i32, fd: RawFd| {
        // SAFETY: a new map of USERADDR_BYTES; unmapped in drop.
        let p = unsafe {
            libc::mmap(std::ptr::null_mut(), USERADDR_BYTES as usize, libc::PROT_READ | libc::PROT_WRITE, flags, fd, 0)
        };
        if p == libc::MAP_FAILED {
            Err(io::Error::last_os_error())
        } else {
            Ok(p)
        }
    };
    let m = match kind {
        0 | 1 => {
            let share = if kind == 0 { libc::MAP_PRIVATE } else { libc::MAP_SHARED };
            let p = map(share | libc::MAP_ANONYMOUS, -1)?;
            UserMem { at: p as *mut u8, check: p as *mut u8, maps: vec![p], _fd: None }
        }
        _ => {
            let fd = xh_core::fd::sealed_memfd(c"gpuctl-useraddr", 0, USERADDR_BYTES)?;
            let own = map(libc::MAP_SHARED, fd.as_raw_fd())?;
            let at = if kind == 2 {
                let path = std::ffi::CString::new(format!("/proc/self/fd/{}", fd.as_raw_fd())).unwrap_or_default();
                // SAFETY: opens a path; closed at once below.
                let second = unsafe { libc::open(path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
                if second < 0 {
                    let e = io::Error::last_os_error();
                    // SAFETY: the map made above.
                    unsafe { libc::munmap(own, USERADDR_BYTES as usize) };
                    return Err(e);
                }
                let view = map(libc::MAP_SHARED, second);
                // SAFETY: the second open; its map keeps the pages.
                unsafe { libc::close(second) };
                match view {
                    Ok(v) => v,
                    Err(e) => {
                        // SAFETY: the map made above.
                        unsafe { libc::munmap(own, USERADDR_BYTES as usize) };
                        return Err(e);
                    }
                }
            } else {
                own
            };
            let maps = if at == own { vec![own] } else { vec![own, at] };
            UserMem { at: at as *mut u8, check: own as *mut u8, maps, _fd: Some(fd) }
        }
    };
    // SAFETY: inside the map.
    unsafe { std::ptr::write_bytes(m.at, 0, USERADDR_BYTES as usize) };
    Ok(m)
}

/// `dc civac` (clean and invalidate to the point of coherency) of every cache line of [p, p + len), then one `dsb sy`:
/// lets the CPU see what the GPU wrote, and the GPU what the CPU wrote, on memory the GPU does not snoop. Linux lets
/// EL0 run it.
fn cache_clean_invalidate_range(p: *const u8, len: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        let mut at = p as usize & !63;
        let end = p as usize + len;
        while at < end {
            // SAFETY: a cache maintenance of a mapped address; no memory is changed.
            unsafe { std::arch::asm!("dc civac, {0}", in(reg) at, options(nostack, preserves_flags)) };
            at += 64;
        }
        // SAFETY: a barrier.
        unsafe { std::arch::asm!("dsb sy", options(nostack, preserves_flags)) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (p, len);
}

/// [`cache_clean_invalidate_range`] of the one line of `p`.
fn cache_clean_invalidate(p: *const u8) {
    cache_clean_invalidate_range(p, 1);
}

/// The GPU writes the first and the last page of [gpu, +USERADDR_BYTES) and copies a CPU-written word between them;
/// the CPU reads all three through `check`, first as they are (does the GPU's write reach the CPU's cache?), then after
/// a clean and invalidate of their lines. With `clean` the CPU's lines are cleaned before the submit too (an import that
/// is not io-coherent needs it). "PASS", "PASS after a cache clean" or what failed.
fn useraddr_gpu(kgsl: BorrowedFd<'_>, gpu: u64, check: *mut u8, clean: bool) -> String {
    const SEEDED: u32 = 0x00c0_ffee;
    let last = USERADDR_BYTES - 4096 + 128;
    let copy_to = USERADDR_BYTES - 512;
    let word = |at: u64| check.wrapping_add(at as usize) as *mut u32;
    // SAFETY: inside the map (all offsets under USERADDR_BYTES).
    unsafe {
        word(64).write_volatile(0);
        word(last).write_volatile(0);
        word(256).write_volatile(SEEDED);
        word(copy_to).write_volatile(0);
    }
    // What the CPU wrote reaches memory before the GPU reads or writes there, unless the import is to show that the GPU
    // sees the CPU's caches by itself (io-coherent): the guest's tasks write through caches no one cleans.
    if clean {
        for at in [64, last, 256, copy_to] {
            cache_clean_invalidate(word(at) as *const u8);
        }
    }
    let mut words = Vec::new();
    for (off, v) in [(64u64, 0xd000_0001u32), (last, 0xd000_0002)] {
        let a = gpu + off;
        words.extend([pkt7(0x3d, 3), a as u32, (a >> 32) as u32, v]);
    }
    let (src, dst) = (gpu + 256, gpu + copy_to);
    words.extend([pkt7(0x73, 5), 0, dst as u32, (dst >> 32) as u32, src as u32, (src >> 32) as u32]);
    words.push(pkt7(0x10, 0));
    if let Err(e) = run_ib(kgsl, &words) {
        return format!("FAIL {e}");
    }
    let want = [0xd000_0001, 0xd000_0002, SEEDED];
    // SAFETY: as above.
    let read = || unsafe { [word(64).read_volatile(), word(last).read_volatile(), word(copy_to).read_volatile()] };
    let got = read();
    if got == want {
        return "PASS".to_owned();
    }
    for at in [64, last, copy_to] {
        cache_clean_invalidate(word(at) as *const u8);
    }
    let again = read();
    if again == want {
        "PASS after a cache clean (not coherent)".to_owned()
    } else {
        format!("FAIL read 0x{:x}, 0x{:x}, 0x{:x} (after a cache clean too)", again[0], again[1], again[2])
    }
}

fn useraddr_child(_: u64) -> i32 {
    let kgsl = match open("/dev/kgsl-3d0", true) {
        Ok(fd) => fd,
        Err(e) => {
            println!("  /dev/kgsl-3d0: {}", error_text(&e));
            return 3;
        }
    };
    let kgsl = kgsl.as_fd();
    let kinds =
        ["anonymous, private", "anonymous, shared", "memfd, its descriptor closed", "memfd, its descriptor open"];
    let flag_sets = [
        (0u64, "plain"),
        (K_IOCOHERENT | K_WB, "io-coherent, cached"),
        (K_USE_CPU_MAP, "cpu-map"),
        (K_USE_CPU_MAP | K_IOCOHERENT | K_WB, "cpu-map, io-coherent, cached"),
    ];
    let mut works = [false; 4];
    for (kind, name) in kinds.iter().enumerate() {
        for call in ["GPUOBJ_IMPORT", "MAP_USER_MEM"] {
            let mut parts = Vec::new();
            for (flags, fname) in flag_sets {
                let mem = match user_mem(kind as u32) {
                    Ok(m) => m,
                    Err(e) => {
                        parts.push(format!("{fname}: no memory ({})", why(&e)));
                        continue;
                    }
                };
                let imported = if call == "GPUOBJ_IMPORT" {
                    let mut virtaddr = mem.at as u64;
                    let mut req = KImport {
                        private: &mut virtaddr as *mut u64 as u64,
                        priv_len: 8,
                        flags,
                        kind: 2, // KGSL_USER_MEM_TYPE_ADDR
                        ..Default::default()
                    };
                    ioctl(kgsl, K_IMPORT, &mut req).map(|()| {
                        let mut info = KInfo { id: req.id, ..Default::default() };
                        let _ = ioctl(kgsl, K_INFO, &mut info);
                        (info.gpuaddr, Some(req.id))
                    })
                } else {
                    let mut req = KMapUserMem {
                        fd: -1,
                        len: USERADDR_BYTES,
                        hostptr: mem.at as u64,
                        memtype: 2, // KGSL_USER_MEM_TYPE_ADDR
                        flags: flags as u32,
                        ..Default::default()
                    };
                    ioctl(kgsl, K_MAP_USER_MEM, &mut req).map(|()| (req.gpuaddr, None))
                };
                match imported {
                    Err(e) => parts.push(format!("{fname}: {}", why(&e))),
                    Ok((gpu, id)) => {
                        let r = useraddr_gpu(kgsl, gpu, mem.check, flags & K_IOCOHERENT == 0);
                        works[kind] |= r.starts_with("PASS");
                        parts.push(format!("{fname}: imported at 0x{gpu:x}, GPU write and copy {r}"));
                        match id {
                            Some(id) => k_release(kgsl, id),
                            None => {
                                let mut g = gpu;
                                let _ = ioctl(kgsl, K_SHAREDMEM_FREE, &mut g);
                            }
                        }
                    }
                }
            }
            println!("  {name}, {call}: {}", parts.join("; "));
        }
    }
    println!(
        "  user memory by address that the GPU writes and the CPU sees: {}",
        kinds
            .iter()
            .zip(works)
            .map(|(n, w)| format!("{n} {}", if w { "yes" } else { "no" }))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let svm = useraddr_svm(kgsl);
    if works[2] && svm {
        0
    } else if works[2] {
        5
    } else if works[0] || works[1] {
        4
    } else {
        1
    }
}

/// The SVM renderer's model with no copy: a guest buffer's pages (here the two halves of a memfd, in the other order,
/// as a buffer's pages lie in the guest's RAM) mapped at the GPU address the guest chose, inside KGSL's SVM range, and
/// that range imported with MAP_USER_MEM and cpu-map, so the GPU's address is the CPU's. The memfd's descriptor stays
/// open, as xnuhost's RAM's does. True when one base works.
fn useraddr_svm(kgsl: BorrowedFd<'_>) -> bool {
    let half = USERADDR_BYTES / 2;
    let fd = match xh_core::fd::sealed_memfd(c"gpuctl-useraddr-svm", 0, USERADDR_BYTES) {
        Ok(fd) => fd,
        Err(e) => {
            println!("  FAIL a memfd for the SVM tries: {}", error_text(&e));
            return false;
        }
    };
    let mut any = false;
    for base in [0x4000_0000u64, 0x10_0000_0000, 0x3c_0000_0000] {
        let mut mapped = Vec::new();
        for (at, offset) in [(base, half as i64), (base + half, 0i64)] {
            // SAFETY: a fixed map that never replaces one (MAP_FIXED_NOREPLACE); unmapped below.
            let got = unsafe {
                libc::mmap(
                    at as *mut libc::c_void,
                    half as usize,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | MAP_FIXED_NOREPLACE,
                    fd.as_raw_fd(),
                    offset,
                )
            };
            if got as u64 != at {
                if got != libc::MAP_FAILED {
                    // SAFETY: placed elsewhere: undone.
                    unsafe { libc::munmap(got, half as usize) };
                }
                break;
            }
            mapped.push(at);
        }
        let mut line = format!("  memfd halves mapped at 0x{base:x} (SVM), MAP_USER_MEM: ");
        if mapped.len() == 2 {
            // SAFETY: inside the two maps.
            unsafe { std::ptr::write_bytes(base as *mut u8, 0, USERADDR_BYTES as usize) };
            let mut parts = Vec::new();
            for (flags, fname) in [
                (K_USE_CPU_MAP | K_IOCOHERENT | K_WB, "cpu-map, io-coherent, cached"),
                (K_USE_CPU_MAP | K_IOCOHERENT, "cpu-map, io-coherent"),
                (K_USE_CPU_MAP, "cpu-map"),
            ] {
                let mut req = KMapUserMem {
                    fd: -1,
                    len: USERADDR_BYTES,
                    hostptr: base,
                    memtype: 2, // KGSL_USER_MEM_TYPE_ADDR
                    flags: flags as u32,
                    ..Default::default()
                };
                match ioctl(kgsl, K_MAP_USER_MEM, &mut req) {
                    Err(e) => parts.push(format!("{fname}: {}", why(&e))),
                    Ok(()) => {
                        let gpu = req.gpuaddr;
                        let r = useraddr_gpu(kgsl, gpu, base as *mut u8, flags & K_IOCOHERENT == 0);
                        let same = gpu == base;
                        any |= same && r.starts_with("PASS");
                        parts.push(format!(
                            "{fname}: GPU address 0x{gpu:x} ({}), GPU write and copy {r}",
                            if same { "= the CPU's" } else { "not the CPU's" }
                        ));
                        let mut g = gpu;
                        let _ = ioctl(kgsl, K_SHAREDMEM_FREE, &mut g);
                    }
                }
            }
            line += &parts.join("; ");
        } else {
            line += &format!("FAIL mmap there: {}", why(&io::Error::last_os_error()));
        }
        for at in mapped {
            // SAFETY: the maps made above.
            unsafe { libc::munmap(at as *mut libc::c_void, half as usize) };
        }
        println!("{line}");
    }
    any && useraddr_cycles(kgsl, fd.as_fd())
}

/// What the renderer would do per guest buffer, again and again, on memory KGSL does not keep coherent: the memfd's
/// halves mapped at an SVM address in the other order, imported with cpu-map, every cache line of it cleaned and
/// invalidated before the submit (what the guest's CPU wrote reaches memory) and after it (the CPU then reads what the
/// GPU wrote), the GPU's write and copy checked, freed. The import and free, and the cache maintenance, timed alone.
const USERADDR_CYCLES: u32 = 200;
fn useraddr_cycles(kgsl: BorrowedFd<'_>, fd: BorrowedFd<'_>) -> bool {
    let base = 0x3c_0000_0000u64;
    let half = USERADDR_BYTES / 2;
    let mut ok = 0u32;
    let mut first_fail = None;
    let mut ioctl_us = 0u128;
    let mut maint_us = 0u128;
    let civac_all = |p: u64| {
        let t = Instant::now();
        cache_clean_invalidate_range(p as *const u8, USERADDR_BYTES as usize);
        t.elapsed().as_micros()
    };
    for i in 0..USERADDR_CYCLES {
        let mut mapped = 0;
        for (at, offset) in [(base, half as i64), (base + half, 0i64)] {
            // SAFETY: a fixed map that never replaces one; unmapped below.
            let got = unsafe {
                libc::mmap(
                    at as *mut libc::c_void,
                    half as usize,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | MAP_FIXED_NOREPLACE,
                    fd.as_raw_fd(),
                    offset,
                )
            };
            if got as u64 != at {
                if got != libc::MAP_FAILED {
                    // SAFETY: placed elsewhere: undone.
                    unsafe { libc::munmap(got, half as usize) };
                }
                break;
            }
            mapped += 1;
        }
        let r = if mapped != 2 {
            format!("mmap: {}", why(&io::Error::last_os_error()))
        } else {
            let t = Instant::now();
            let mut req = KMapUserMem {
                fd: -1,
                len: USERADDR_BYTES,
                hostptr: base,
                memtype: 2, // KGSL_USER_MEM_TYPE_ADDR
                flags: K_USE_CPU_MAP as u32,
                ..Default::default()
            };
            match ioctl(kgsl, K_MAP_USER_MEM, &mut req) {
                Err(e) => format!("MAP_USER_MEM: {}", why(&e)),
                Ok(()) => {
                    ioctl_us += t.elapsed().as_micros();
                    maint_us += civac_all(base);
                    let r = useraddr_gpu(kgsl, req.gpuaddr, base as *mut u8, true);
                    maint_us += civac_all(base);
                    let t = Instant::now();
                    let mut g = req.gpuaddr;
                    let _ = ioctl(kgsl, K_SHAREDMEM_FREE, &mut g);
                    ioctl_us += t.elapsed().as_micros();
                    r
                }
            }
        };
        for k in 0..mapped {
            // SAFETY: the maps made above.
            unsafe { libc::munmap((base + k * half) as *mut libc::c_void, half as usize) };
        }
        if r.starts_with("PASS") {
            ok += 1;
        } else {
            first_fail.get_or_insert(format!("cycle {}: {r}", i + 1));
        }
    }
    let n = u128::from(USERADDR_CYCLES);
    let per_pass = maint_us / (2 * n);
    println!(
        "  {ok} of {USERADDR_CYCLES} cycles of a {} MiB memfd mapped at 0x{base:x} in two halves, imported with cpu-map, \
         its cache lines cleaned and invalidated before and after the GPU's write and copy, freed: {}; the import and \
         free {} us each pair; one clean and invalidate of the {} MiB {} us ({} us for 210 MiB){}",
        USERADDR_BYTES >> 20,
        if ok == USERADDR_CYCLES { "PASS" } else { "FAIL" },
        ioctl_us / n,
        USERADDR_BYTES >> 20,
        per_pass,
        per_pass * 210 / u128::from(USERADDR_BYTES >> 20),
        first_fail.map_or(String::new(), |f| format!(" (first failure: {f})"))
    );
    ok == USERADDR_CYCLES
}

fn useraddr() -> bool {
    println!("useraddr: user memory imported into KGSL by address (anonymous as a control, then the memfd)");
    match in_child(useraddr_child, 0) {
        0 => {
            println!(
                "useraddr: PASS: a memfd imports by address (MAP_USER_MEM), also mapped at an SVM address with the GPU's \
                 address the CPU's, and the GPU writes it"
            );
            false
        }
        5 => {
            println!(
                "useraddr: PASS for a memfd at an address KGSL picks (MAP_USER_MEM); not at an SVM address (cpu-map)"
            );
            false
        }
        4 => {
            println!(
                "useraddr: FAIL for the memfd: anonymous memory imports by address (the call is right), a memfd does not"
            );
            true
        }
        3 => {
            println!("useraddr: FAIL: no KGSL device");
            true
        }
        _ => {
            println!("useraddr: FAIL: no memory imports by address, not even anonymous (the lines above)");
            true
        }
    }
}

fn blobs() -> bool {
    println!(
        "blobs: each GPU buffer a whole /dev/dma_heap/system buffer, bound into a VBO at child offset 0 (no udmabuf)"
    );
    match in_child(blobs_child, 0) {
        0 => {
            println!(
                "blobs: PASS: heap buffers bound whole at child offset 0 work, again and again, and map page by page"
            );
            false
        }
        3 => {
            println!("blobs: FAIL: no KGSL device");
            true
        }
        _ => {
            println!("blobs: FAIL (the line above says which piece)");
            true
        }
    }
}

fn heap(import_ranges: bool) -> bool {
    println!("heap: the guest's RAM as a /dev/dma_heap/system buffer, ranges of it bound into a VBO (no udmabuf)");
    match in_child(heap_child, u64::from(import_ranges)) {
        0 => {
            println!("heap: PASS: KGSL takes ranges of one heap buffer at GPU addresses of their own, coherently");
            false
        }
        4 => {
            println!("heap: PASS via KGSL's own memory: its objects, cached and IO-coherent, bind by ranges at any offset; a heap import binds only (length - child_offset) of a range (the lines above), so the guest's RAM must be KGSL's");
            false
        }
        5 => {
            println!("heap: PASS via the memfd RAM imported by address: its ranges bind into the VBO as they are");
            false
        }
        6 => {
            println!(
                "heap: FAIL: no zero-copy route here: a heap import binds only (length - child_offset) of a range, a \
                 KGSL object maps only whole (not a task's single page), and GPUOBJ_IMPORT refuses the memfd by \
                 address (the lines above); `gpuctl useraddr` tries MAP_USER_MEM, which takes it"
            );
            true
        }
        3 => {
            println!("heap: FAIL: no KGSL device");
            true
        }
        _ => {
            println!("heap: FAIL (the line above says which piece)");
            true
        }
    }
}

// ---- the renderer ---------------------------------------------------------------------------------------------------
/// The newest fence retired, and a wait for it.
struct Retired {
    fence: Mutex<u64>,
    cond: Condvar,
}

static RETIRED: Retired = Retired { fence: Mutex::new(0), cond: Condvar::new() };

/// What a step failed at: "FAILED at: <what>: <why>".
struct Failed;

fn step(what: &str, ok: bool, why: impl FnOnce() -> String) -> Result<(), Failed> {
    if ok {
        return Ok(());
    }
    println!("FAILED at: {}: {}", what, why());
    Err(Failed)
}

/// A step that gives a value: the value, or "FAILED at: <what>: <the error's text>".
fn check<T>(what: &str, r: io::Result<T>) -> Result<T, Failed> {
    r.map_err(|e| {
        println!("FAILED at: {}: {}", what, error_text(&e));
        Failed
    })
}

struct Gpu {
    gpu: Box<dyn Gpu3d>,
    /// the RAM memfd the renderer imports from (after `gpu`: dropped after it)
    _ram_fd: OwnedFd,
    ram: *mut u8,
    shmem: *mut u8,
    seqno: u32,
}

/// A request: its bytes, little-endian, whole words.
struct Req(Vec<u8>);

impl Req {
    /// vdrm_ccmd_req: cmd, len, seqno, rsp_off (filled at the submit)
    fn new(cmd: u32) -> Req {
        let mut r = Req(Vec::new());
        r.u32(cmd).u32(0).u32(0).u32(0);
        r
    }
    fn u32(&mut self, v: u32) -> &mut Req {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn u64(&mut self, v: u64) -> &mut Req {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
}

/// Validates a shmem response window `[rsp_at, rsp_at + rsp_size)` inside `SHMEM_BYTES`.
fn rsp_bounds_ok(rsp_at: u32, rsp_size: usize) -> bool {
    (8..=SHMEM_BYTES).contains(&rsp_at) && rsp_size >= 4 && rsp_size <= (SHMEM_BYTES - rsp_at) as usize
}

impl Gpu {
    fn shmem_u32(&self, i: usize) -> u32 {
        // SAFETY: the shmem lies in the pool, mapped for the process's life.
        unsafe { (self.shmem.add(i * 4) as *const u32).read_volatile() }
    }

    /// One request of the context; when `rsp` is given, its response (the guest says how long it may be, at rsp_off).
    fn ccmd(&mut self, ctx: u32, mut req: Req, rsp: Option<&mut [u8]>) -> Result<(), i32> {
        let rsp_mem = if let Some(r) = rsp.as_ref() {
            let rsp_at = self.shmem_u32(1);
            if !rsp_bounds_ok(rsp_at, r.len()) {
                return Err(-libc::EIO);
            }
            // SAFETY: rsp_bounds_ok checked 8 <= rsp_at <= SHMEM_BYTES and 4 <= r.len() <= SHMEM_BYTES - rsp_at.
            Some(unsafe { self.shmem.add(rsp_at as usize) })
        } else {
            None
        };
        self.seqno += 1;
        let len = req.0.len() as u32;
        req.0[4..8].copy_from_slice(&len.to_le_bytes());
        req.0[8..12].copy_from_slice(&self.seqno.to_le_bytes());
        if let (Some(rsp_mem), Some(r)) = (rsp_mem, rsp.as_ref()) {
            // SAFETY: rsp_bounds_ok checked r.len() >= 4 and rsp_at + r.len() <= SHMEM_BYTES.
            unsafe { (rsp_mem as *mut u32).write_unaligned(r.len() as u32) };
        }
        let words: Vec<u32> = req.0.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
        // SAFETY: the words' bytes.
        let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) };
        self.gpu.submit(ctx, bytes).map_err(|e| -e.0)?;
        if self.shmem_u32(0) != self.seqno {
            return Err(-libc::EIO);
        }
        if let (Some(rsp_mem), Some(r)) = (rsp_mem, rsp) {
            // SAFETY: rsp_bounds_ok checked rsp_at + r.len() <= SHMEM_BYTES.
            unsafe { std::ptr::copy_nonoverlapping(rsp_mem, r.as_mut_ptr(), r.len()) };
        }
        Ok(())
    }

    fn ioctl_simple(&mut self, ctx: u32, nr: u32, payload: &mut [u8]) -> Result<i32, i32> {
        let mut req = Req::new(CCMD_IOCTL_SIMPLE);
        req.u32(nr);
        req.0.extend_from_slice(payload);
        while !req.0.len().is_multiple_of(4) {
            req.0.push(0);
        }
        let mut rsp = vec![0u8; 8 + payload.len()];
        self.ccmd(ctx, req, Some(&mut rsp))?;
        payload.copy_from_slice(&rsp[8..]);
        Ok(le::i32(&rsp, 4))
    }

    fn get_param(&mut self, ctx: u32, param: u32) -> Result<u64, i32> {
        let mut p = [0u8; 24]; // pipe, param, value, len, pad
        p[0..4].copy_from_slice(&PIPE_3D0.to_le_bytes());
        p[4..8].copy_from_slice(&param.to_le_bytes());
        let r = self.ioctl_simple(ctx, IOCTL_GET_PARAM, &mut p)?;
        let value = le::u64(&p, 8);
        if r != 0 {
            Err(r)
        } else {
            Ok(value)
        }
    }
}

fn parity(v: u32) -> u32 {
    let x = v ^ (v >> 4) ^ (v >> 8) ^ (v >> 12) ^ (v >> 16) ^ (v >> 20) ^ (v >> 24) ^ (v >> 28);
    (0x9669 >> (0xf & x)) & 1
}

fn pkt7(opcode: u32, count: u32) -> u32 {
    7 << 28 | count | parity(count) << 15 | (opcode & 0x7f) << 16 | parity(opcode) << 23
}

fn format_va_size(bytes: u64) -> String {
    if bytes >= 1 << 30 && bytes.is_multiple_of(1 << 30) {
        format!("{} GiB", bytes >> 30)
    } else if bytes >= 1 << 20 {
        format!("{} MiB", bytes >> 20)
    } else {
        format!("{} KiB", bytes >> 10)
    }
}

/// Offsets within a context's VA slice for `large()`'s 96 MiB and 1100-page buffers.
/// Keeps the original 256/512 MiB offsets on >= 1 GiB VBO slices, and packs into 16/128 MiB on smaller SVM slices.
fn large_offsets(va_size: u64, many_bytes: u64) -> (u64, u64) {
    if va_size >= (512 << 20) + many_bytes {
        (256u64 << 20, 512u64 << 20)
    } else {
        (16u64 << 20, 128u64 << 20)
    }
}

fn open_renderer() -> Result<Gpu, Failed> {
    // The guest's RAM: sealed against shrinking, as xnuhost's (udmabuf takes no other memfd).
    let fd = check("the RAM memfd", xh_core::fd::sealed_memfd(c"gpuctl-ram", 0, RAM_BYTES))?;
    // SAFETY: a shared map of our memfd, kept for the process's life.
    let ram = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            RAM_BYTES as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd.as_raw_fd(),
            0,
        )
    };
    step("mapping the RAM", ram != libc::MAP_FAILED, || error_text(&io::Error::last_os_error()))?;
    let ram = ram as *mut u8;
    let pool = RAM_BYTES - POOL_BYTES;
    // SAFETY: inside the map.
    let host = unsafe { ram.add(pool as usize) };
    let gpu = match gpu3d::kgsl_open(fd.as_raw_fd(), RAM_PHYS, RAM_BYTES, host, RAM_PHYS + pool, POOL_BYTES, log_line) {
        Ok(g) => g,
        Err(why) => {
            println!("FAILED at: opening the renderer: {why}");
            return Err(Failed);
        }
    };
    gpu.set_retire(Arc::new(|_ctx, _ring, fence| {
        let mut f = RETIRED.fence.lock().unwrap();
        if fence > *f {
            *f = fence;
        }
        RETIRED.cond.notify_all();
    }));
    let mut bytes = [0u8; 4096];
    let (id, version, size) = gpu.capset_info(0).unwrap_or((0, 0, 0));
    // virgl_renderer_capset_drm, its msm part: wire_format, major, minor, patch, context_type, pad, has_cached_coherent,
    // priorities; va_start, va_size; gpu_id, gmem_size; gmem_base, chip_id
    let ok = gpu.capset_count() == 1
        && id == CAPSET_DRM
        && size >= 72
        && gpu.capset(id, version, &mut bytes) == size as usize;
    step("the capset", ok, || format!("id {id} size {size}"))?;
    let w = |i: usize| le::u32(&bytes, i * 4);
    let q = |at: usize| le::u64(&bytes, at);
    let (va_start, va_size, chip_id) = (q(32), q(40), q(64));
    println!(
        "capset: DRM (6), {} bytes: wire format {}, msm {}.{}, context type {}, chip 0x{:x}, gpu id {}, GPU addresses 0x{:x} + {}, gmem {} KiB, priorities {}",
        size,
        w(0),
        w(1),
        w(2),
        w(4),
        chip_id,
        w(12),
        va_start,
        format_va_size(va_size),
        w(13) >> 10,
        w(7)
    );
    step("the capset's content", w(4) == 1 && va_size != 0 && chip_id != 0, || {
        "not an msm context or no GPU address range".into()
    })?;
    Ok(Gpu { gpu, _ram_fd: fd, ram, shmem: std::ptr::null_mut(), seqno: 0 })
}

/// A context as a guest opens one: its response buffer from the pool, GET_PARAM answered there, a submit queue. Its
/// GPU addresses' start, slice size, and the queue.
fn context_open(g: &mut Gpu, ctx: u32, shmem_res: u32) -> Result<(u64, u64, u32), Failed> {
    g.seqno = 0;
    *RETIRED.fence.lock().unwrap() = 0;
    let r = g.gpu.ctx_create(ctx, CAPSET_DRM, b"gpuctl");
    step("the context", r.is_ok(), || {
        format!("{} (a KGSL context needs /dev/kgsl-3d0 with /dev/dma_heap/system or KGSL SVM)", r.err().unwrap())
    })?;
    let r = g.gpu.create_blob(ctx, shmem_res, BLOB_HOST3D, BLOB_FLAG_MAPPABLE, 0, SHMEM_BYTES as u64, &[]);
    step("the response buffer (HOST3D blob 0)", r.is_ok(), || r.err().unwrap().to_string())?;
    let m = g.gpu.map_blob(shmem_res);
    let (offset, info) = m.unwrap_or((0, 0));
    step("mapping it from the pool", m.is_ok() && offset + SHMEM_BYTES as u64 <= POOL_BYTES, || {
        format!("{}, offset 0x{:x}", m.err().map_or("Success".to_owned(), |e| e.to_string()), offset)
    })?;
    // SAFETY: the pool's blob, inside the map.
    g.shmem = unsafe { g.ram.add((RAM_BYTES - POOL_BYTES + offset) as usize) };
    let rsp_at = g.shmem_u32(1);
    println!(
        "context {ctx}: response buffer at pool offset 0x{offset:x} (cache mode {info}), responses from byte {rsp_at}"
    );
    step("the response buffer's header", (8..SHMEM_BYTES).contains(&rsp_at), || format!("offset {rsp_at}"))?;

    let r = g.get_param(ctx, PARAM_GPU_ID);
    step("GET_PARAM(GPU_ID)", r.is_ok_and(|v| v != 0), || {
        format!("{}, value {}", r.err().unwrap_or(0), r.unwrap_or(0))
    })?;
    print!("GET_PARAM: gpu id {}", r.unwrap());
    let r = g.get_param(ctx, PARAM_CHIP_ID);
    step("GET_PARAM(CHIP_ID)", r.is_ok(), || format!("{}", r.err().unwrap()))?;
    print!(", chip 0x{:x}", r.unwrap());
    let start = g.get_param(ctx, PARAM_VA_START);
    let size = start.and_then(|_| g.get_param(ctx, PARAM_VA_SIZE));
    step("GET_PARAM(VA_START, VA_SIZE)", size.is_ok_and(|s| s >= 32 << 20), || match size {
        Ok(s) => format!("VA_SIZE too small ({s} bytes)"),
        Err(e) => format!("{e}"),
    })?;
    let va_start = start.unwrap();
    let va_size = size.unwrap();
    println!(", this context's GPU addresses 0x{:x} + {}", va_start, format_va_size(va_size));
    let mut queue = [0u8; 12]; // flags, prio, id
    let r = g.ioctl_simple(ctx, IOCTL_SUBMITQUEUE_NEW, &mut queue);
    step("SUBMITQUEUE_NEW (a KGSL draw context)", r == Ok(0), || format!("{}", r.unwrap_or_else(|e| e)))?;
    Ok((va_start, va_size, le::u32(&queue, 8)))
}

/// A buffer object as a guest makes one: its own pages, announced with GEM_NEW at a GPU address of the context's
/// range, then given as a HOST3D_GUEST blob: udmabuf (one or several), KGSL import, bind at the address.
fn guest_buffer(
    g: &mut Gpu,
    ctx: u32,
    res: u32,
    blob: u32,
    iova: u64,
    bytes: u64,
    pages: &[Entry],
) -> Result<(), Failed> {
    let mut gem = Req::new(CCMD_GEM_NEW);
    gem.u64(iova).u64(bytes).u32(BO_WC | BO_GUEST_ALLOC).u32(blob);
    let r = g.ccmd(ctx, gem, None);
    let errors = g.shmem_u32(2);
    step("GEM_NEW (guest-allocated)", r.is_ok() && errors == 0, || {
        format!("{}, async errors {}", r.err().unwrap_or(0), errors)
    })?;
    let r = g.gpu.create_blob(ctx, res, BLOB_HOST3D_GUEST, BLOB_FLAG_GUEST_HANDLE, blob as u64, bytes, pages);
    step("the buffer's pages (udmabuf -> KGSL import -> bind)", r.is_ok(), || {
        format!("{} KiB in {} segments: {}", bytes >> 10, pages.len(), r.err().unwrap())
    })
}

/// 32 CP_NOPs at `offset` of the buffer `res` (bound at `iova`, its bytes at `words`), run by the GPU; its fence
/// retired.
#[allow(clippy::too_many_arguments)]
fn run_nops(
    g: &mut Gpu,
    ctx: u32,
    queue: u32,
    res: u32,
    iova: u64,
    offset: u32,
    words: *mut u32,
    fence: u32,
) -> Result<(), Failed> {
    for i in (0..64).step_by(2) {
        // SAFETY: 64 words inside the guest RAM's map.
        unsafe {
            words.add(i).write_volatile(pkt7(0x10 /* CP_NOP */, 1));
            words.add(i + 1).write_volatile(0x6f6e_6569);
        }
    }
    let mut job = Req::new(CCMD_GEM_SUBMIT);
    job.u32(PIPE_3D0 | SUBMIT_FENCE_SN_IN).u32(queue).u32(1).u32(1).u32(fence); // flags, queue_id, nr_bos, nr_cmds, fence
    job.u32(SUBMIT_BO_READ).u32(res).u64(iova); // the bo: flags, handle, presumed
    job.u32(SUBMIT_CMD_BUF).u32(0).u32(offset).u32(64 * 4).u32(0).u32(0).u64(0); // the cmd
    let before = g.get_param(ctx, 0x09 /* FAULTS */);
    let start = Instant::now();
    let r = g.ccmd(ctx, job, None);
    let errors = g.shmem_u32(2);
    step("GEM_SUBMIT (32 CP_NOPs)", r.is_ok() && errors == 0, || {
        format!("{}, async errors {}: KGSL refused the command", r.err().unwrap_or(0), errors)
    })?;
    let r = g.gpu.submit_fence(ctx, 1, fence as u64); // the queue's ring: priority 0 is ring 1
    step("the fence", r.is_ok(), || r.err().unwrap().to_string())?;
    let until = Instant::now() + Duration::from_secs(5);
    let mut done = RETIRED.fence.lock().unwrap();
    while *done < fence as u64 && Instant::now() < until {
        done = RETIRED.cond.wait_timeout(done, until - Instant::now()).unwrap().0;
    }
    let retired = *done >= fence as u64;
    drop(done);
    let took = start.elapsed();
    step("the fence retiring", retired, || {
        "not within 5 s: the GPU did not run the command, or KGSL did not report it".into()
    })?;
    let faults = g.get_param(ctx, 0x09 /* FAULTS */);
    let errors = g.shmem_u32(2);
    println!(
        "submit: queue {}, 256 bytes of commands at 0x{:x} run by the GPU, fence retired after {:.2} ms; GPU faults {}, async errors {}",
        queue,
        iova + offset as u64,
        took.as_secs_f64() * 1e3,
        faults.unwrap_or(0),
        errors
    );
    let ok = errors == 0 && (faults.is_err() || before.is_err() || faults == before);
    step("no fault", ok, || {
        format!(
            "async errors {}, GPU faults {} ({} before): the GPU did not find the commands at that address",
            errors,
            faults.unwrap_or(0),
            before.unwrap_or(0)
        )
    })
}

fn ram_words(g: &Gpu, offset: u64) -> *mut u32 {
    // SAFETY: inside the guest RAM's map.
    unsafe { g.ram.add(offset as usize) as *mut u32 }
}

fn submit(g: &mut Gpu) -> Result<(), Failed> {
    let (ctx, shmem_res, bo_res, bo_bytes) = (1, 1, 2, 0x4000u32);
    let (va_start, _va_size, queue) = context_open(g, ctx, shmem_res)?;
    // 16 KiB at 1 MiB of the "RAM".
    let iova = va_start + (16 << 20);
    guest_buffer(g, ctx, bo_res, 1, iova, bo_bytes as u64, &[Entry::new(RAM_PHYS + (1 << 20), bo_bytes)])?;
    let via = if std::path::Path::new("/dev/udmabuf").exists() {
        "imported through /dev/udmabuf, bound"
    } else {
        "mapped via KGSL SVM"
    };
    println!("buffer: 16 KiB of guest pages {via} at GPU address 0x{iova:x}");
    let words = ram_words(g, 1 << 20);
    run_nops(g, ctx, queue, bo_res, iova, 0, words, 1)?;
    g.gpu.unref(bo_res);
    g.gpu.unref(shmem_res);
    g.gpu.ctx_destroy(ctx);
    Ok(())
}

/// Buffers one udmabuf cannot hold (64 MiB, 1024 runs of pages on this phone): several, bound in a row.
/// Also exercises large and multi-segment buffers on the KGSL SVM fallback within the context's VA slice.
fn large(g: &mut Gpu) -> Result<(), Failed> {
    const PAGES: u64 = 1100;
    let (ctx, shmem_res, big_res, many_res) = (2, 11, 12, 13);
    let (big_bytes, big_at, many_at, many_bytes) = (96u64 << 20, 16u64 << 20, 120u64 << 20, PAGES * 4096);
    let has_udmabuf = std::path::Path::new("/dev/udmabuf").exists();
    let (limit, runs) = gpu3d::udmabuf_limits();
    let (va_start, va_size, queue) = context_open(g, ctx, shmem_res)?;

    let (big_off, many_off) = large_offsets(va_size, many_bytes);
    step("large: VA room for 96 MiB + 1100-page buffers", many_off + many_bytes <= va_size, || {
        format!("context VA slice ({}) too small", format_va_size(va_size))
    })?;

    // 96 MiB in one run of pages: more than one udmabuf's bytes.
    let big_iova = va_start + big_off;
    guest_buffer(g, ctx, big_res, 1, big_iova, big_bytes, &[Entry::new(RAM_PHYS + big_at, big_bytes as u32)])?;
    if has_udmabuf {
        println!(
            "large: {} MiB in 1 run of pages as {} udmabufs of up to {} MiB, bound at GPU address 0x{:x}",
            big_bytes >> 20,
            big_bytes.div_ceil(limit),
            limit >> 20,
            big_iova
        );
    } else {
        println!(
            "large: {} MiB in 1 run of pages mapped via KGSL SVM at GPU address 0x{:x}",
            big_bytes >> 20,
            big_iova
        );
    }
    // Commands in its first udmabuf, then in its last 64 KiB: the last udmabuf is bound after the others.
    let w = ram_words(g, big_at);
    run_nops(g, ctx, queue, big_res, big_iova, 0, w, 1)?;
    let w = ram_words(g, big_at + big_bytes - 65536);
    run_nops(g, ctx, queue, big_res, big_iova, (big_bytes - 65536) as u32, w, 2)?;

    // 1100 pages, every second page of a range: more than one udmabuf's runs.
    let pages: Vec<Entry> = (0..PAGES).map(|i| Entry::new(RAM_PHYS + many_at + i * 8192, 4096)).collect();
    let many_iova = va_start + many_off;
    guest_buffer(g, ctx, many_res, 2, many_iova, many_bytes, &pages)?;
    if has_udmabuf {
        println!(
            "large: {} KiB in {} separate pages as {} udmabufs of up to {} runs, bound at GPU address 0x{:x}",
            many_bytes >> 10,
            PAGES,
            PAGES.div_ceil(runs as u64),
            runs,
            many_iova
        );
    } else {
        println!(
            "large: {} KiB in {} separate pages mapped via KGSL SVM at GPU address 0x{:x}",
            many_bytes >> 10,
            PAGES,
            many_iova
        );
    }
    // Commands in its last page: page 1099 of the buffer, the 76th of its second udmabuf.
    let w = ram_words(g, many_at + (PAGES - 1) * 8192);
    run_nops(g, ctx, queue, many_res, many_iova, ((PAGES - 1) * 4096) as u32, w, 3)?;
    g.gpu.unref(many_res);
    g.gpu.unref(big_res);
    g.gpu.unref(shmem_res);
    g.gpu.ctx_destroy(ctx);
    Ok(())
}

/// `gpuctl amdgpu [NODE] [--heap] [-v]`: the amdgpu self-test xnuhost runs at the start; the exit status.
fn amdgpu(args: &[String]) -> i32 {
    use xnuhost::gpu3d_amdgpu as amd;
    VERBOSE.store(args.iter().any(|a| a == "-v"), Ordering::Relaxed);
    let heap = args.iter().any(|a| a == "--heap");
    let node = args.iter().find(|a| *a != "-v" && *a != "--heap").map_or(amd::DEFAULT_NODE, String::as_str);
    let sys: Arc<dyn amd::Dev> = Arc::new(amd::System);
    match amd::node_check(&*sys, node) {
        Ok(driver) => println!("{node}: {driver}"),
        Err(why) => {
            println!("FAILED at: the render node: {why}");
            return 1;
        }
    }
    println!(
        "RAM: {}",
        if heap { "a dma-buf of /dev/dma_heap/system (ram-heap)" } else { "a udmabuf of a sealed memfd" }
    );
    match amd::selftest::run(sys, node, heap, log_line) {
        Ok(()) => {
            println!("ok");
            0
        }
        Err(line) => {
            println!("FAILED at: {line}");
            1
        }
    }
}

/// `gpuctl addon FILE [BUILD]`: whether a gpuaddon (the kernel's `kernel.kc.gpuaddon`, or `oneios-tool ios gpuaddon`'s
/// output) carries the Galaxy A56's Metal plug-in as xnuhost's GPU choice reads it (gpu3d_amdgpu::plugin_in_addon), and
/// for which image build; with BUILD (e.g. 20F66) its oneios-target must name it. Reads the file only; the exit status.
fn addon(args: &[String]) -> i32 {
    use xnuhost::gpu3d_amdgpu as amd;
    let Some(path) = args.first() else {
        eprintln!("usage: gpuctl addon FILE [BUILD]");
        return 2;
    };
    let blob = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            println!("FAILED at: {path}: {e}");
            return 1;
        }
    };
    match amd::plugin_in_addon(Some(&blob), args.get(1).map(String::as_str)) {
        Ok(p) => {
            println!("{path}: the {} plug-in, {} files, oneios-target \"{}\"", amd::PLUGIN, p.files, p.target);
            println!("ok");
            0
        }
        Err(why) => {
            println!("FAILED at: {path}: {why}");
            1
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut what = args.get(1).map_or("all", String::as_str);
    VERBOSE.store(args.get(2).is_some_and(|a| a == "-v"), Ordering::Relaxed);
    if what == "-v" {
        VERBOSE.store(true, Ordering::Relaxed);
        what = "all";
    }
    if what == "amdgpu" {
        std::process::exit(amdgpu(&args[2..]));
    }
    if what == "addon" {
        std::process::exit(addon(&args[2..]));
    }
    if what == "useraddr" {
        let bad = useraddr();
        println!("{}", if bad { "FAILED at: useraddr" } else { "ok" });
        std::process::exit(bad as i32);
    }
    if what == "blobs" {
        let bad = blobs();
        println!("{}", if bad { "FAILED at: blobs" } else { "ok" });
        std::process::exit(bad as i32);
    }
    if what == "heap" {
        let bad = heap(args.get(2).is_some_and(|a| a == "--import-ranges"));
        println!("{}", if bad { "FAILED at: heap" } else { "ok" });
        std::process::exit(bad as i32);
    }
    let all = what == "all";
    if !all && !["nodes", "routes", "probe", "submit", "large"].contains(&what) {
        eprintln!("usage: gpuctl [nodes|routes|probe|submit|large] [-v]\n       gpuctl amdgpu [NODE] [--heap] [-v]\n       gpuctl addon FILE [BUILD]\n       gpuctl heap [--import-ranges]\n       gpuctl blobs\n       gpuctl useraddr");
        std::process::exit(2);
    }
    if all || what == "nodes" {
        let bad = nodes();
        if !all {
            println!("{}", if bad { "FAILED at: the device nodes" } else { "ok" });
            std::process::exit(bad as i32);
        }
    }
    // Before the renderer: its threads and its KGSL state are not for a fork. Alone, its result is the run's; in a
    // whole run it only reports.
    if all || what == "routes" {
        let bad = routes(!all);
        if !all {
            if !bad {
                println!("ok");
            }
            std::process::exit(bad as i32);
        }
    }
    let Ok(mut g) = open_renderer() else { std::process::exit(1) };
    if (all || what == "submit") && submit(&mut g).is_err() {
        std::process::exit(1);
    }
    if (all || what == "large") && large(&mut g).is_err() {
        std::process::exit(1);
    }
    println!("ok");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rsp_bounds_reject_out_of_range() {
        assert!(rsp_bounds_ok(16, 32));
        assert!(rsp_bounds_ok(8, (SHMEM_BYTES - 8) as usize));
        assert!(rsp_bounds_ok(SHMEM_BYTES - 4, 4));
        assert!(!rsp_bounds_ok(7, 4));
        assert!(!rsp_bounds_ok(16, 3));
        assert!(!rsp_bounds_ok(16, (SHMEM_BYTES - 16) as usize + 1));
        assert!(!rsp_bounds_ok(SHMEM_BYTES, 4));
        assert!(!rsp_bounds_ok(SHMEM_BYTES + 4, 4));
        assert!(!rsp_bounds_ok(16, usize::MAX));
    }

    #[test]
    fn va_size_formatting_and_large_offsets() {
        assert_eq!(format_va_size(192 << 30), "192 GiB");
        assert_eq!(format_va_size(4 << 30), "4 GiB");
        assert_eq!(format_va_size(256 << 20), "256 MiB");
        assert_eq!(format_va_size(512 << 10), "512 KiB");

        let many_bytes = 1100 * 4096;
        // S24 Ultra VBO slices (>= 1 GiB) keep original 256 / 512 MiB offsets.
        assert_eq!(large_offsets(2 << 30, many_bytes), (256 << 20, 512 << 20));
        // 256 MiB KGSL SVM slices pack 96 MiB at +16 MiB and 1100 pages at +128 MiB.
        let (big_off, many_off) = large_offsets(256 << 20, many_bytes);
        assert_eq!((big_off, many_off), (16 << 20, 128 << 20));
        assert!(big_off + (96 << 20) <= many_off);
        assert!(many_off + many_bytes <= 256 << 20);
    }
}
