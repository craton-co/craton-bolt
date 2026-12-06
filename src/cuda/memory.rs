// SPDX-License-Identifier: AGPL-3.0-only

//! Capability-driven CUDA memory topology detection and zero-copy host ingestion.
//!
//! Supports discrete PCIe GPUs, integrated shared-DRAM SoCs (Jetson Orin/Thor),
//! and hardware-coherent C2C/ATS systems (GH200, GB200, DGX Spark).

use std::marker::PhantomData;
use std::mem::{align_of, size_of};

use bytemuck::Pod;
use libc::c_void;
use parking_lot::Mutex;

use crate::cuda::buffer::{fence_all_streams, real_stream_fence, StreamSet};
use crate::cuda::cuda_sys::{
    align_host_range_to_page, device_attribute, device_compute_capability, driver_version,
    host_page_size, mem_host_get_device_pointer, mem_host_register, mem_host_unregister, CUdevice,
    CUdeviceptr, CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED, CUDA_ERROR_NOT_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, CU_DEVICE_ATTRIBUTE_INTEGRATED,
    CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
    CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES, CU_MEMHOSTREGISTER_DEVICEMAP,
    CU_MEMHOSTREGISTER_READ_ONLY,
};
use crate::cuda::smart_ptrs::{GpuVec, GpuView};
use crate::error::{BoltError, BoltResult};

/// CUDA memory topology detected for a physical device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryTopology {
    /// Traditional discrete GPU over PCIe; requires explicit H2D / D2H transfers.
    DiscretePcie,
    /// Shared physical DRAM without OS page-table ATS (e.g. Jetson Orin / Thor).
    IntegratedZeroCopy,
    /// Hardware cache-coherent system memory sharing OS page tables (GH200 / GB200 / DGX Spark).
    HardwareCoherentSystem,
}

impl MemoryTopology {
    /// Pure classification from the four CUDA device attributes.
    #[inline]
    pub const fn from_attributes(
        pageable_memory_access: bool,
        uses_host_page_tables: bool,
        integrated: bool,
        can_map_host_memory: bool,
    ) -> Self {
        if pageable_memory_access && uses_host_page_tables {
            Self::HardwareCoherentSystem
        } else if integrated && can_map_host_memory {
            Self::IntegratedZeroCopy
        } else {
            Self::DiscretePcie
        }
    }

    /// Query the CUDA driver attributes for `dev` and classify its memory topology.
    pub fn detect(dev: CUdevice) -> BoltResult<Self> {
        let pageable = optional_device_attr(dev, CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS);
        let host_tables = optional_device_attr(
            dev,
            CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
        );
        let integrated = device_attribute(dev, CU_DEVICE_ATTRIBUTE_INTEGRATED)? == 1;
        let can_map = device_attribute(dev, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY)? == 1;
        Ok(Self::from_attributes(
            pageable,
            host_tables,
            integrated,
            can_map,
        ))
    }
}

fn optional_device_attr(dev: CUdevice, attrib: crate::cuda::cuda_sys::CUdevice_attribute) -> bool {
    match device_attribute(dev, attrib) {
        Ok(v) => v == 1,
        Err(e) => {
            log::debug!("craton-bolt: device attribute {attrib} unavailable ({e}), assuming false");
            false
        }
    }
}

/// Policy controlling whether host Arrow buffers use zero-copy or explicit H2D copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemoryMode {
    /// Select zero-copy or discrete copy based on the detected [`MemoryTopology`].
    #[default]
    Auto,
    /// Always allocate device memory and copy via H2D/D2H.
    ForceDiscreteCopy,
    /// Prefer zero-copy whenever hardware or driver mapping supports it.
    PreferZeroCopy,
}

impl MemoryMode {
    /// Parse a `BOLT_MEMORY_MODE` string (`auto`, `force_copy`, `prefer_zero_copy`).
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Self::Auto,
            "force_copy" | "force_discrete_copy" | "discrete" => Self::ForceDiscreteCopy,
            "prefer_zero_copy" | "zero_copy" => Self::PreferZeroCopy,
            other => {
                log::warn!("craton-bolt: unknown BOLT_MEMORY_MODE='{other}', defaulting to Auto");
                Self::Auto
            }
        }
    }

    /// Read `BOLT_MEMORY_MODE` from the process environment, defaulting to [`MemoryMode::Auto`].
    pub fn from_env() -> Self {
        match std::env::var("BOLT_MEMORY_MODE") {
            Ok(val) => Self::parse(&val),
            Err(_) => Self::Auto,
        }
    }
}

/// Hardware and driver capability snapshot captured during engine initialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceCapabilities {
    pub compute_capability: (i32, i32),
    pub driver_version: i32,
    pub host_page_size: usize,
    pub topology: MemoryTopology,
}

impl DeviceCapabilities {
    /// Probe compute capability, driver version, OS page size, and memory topology for `dev`.
    pub fn probe(dev: CUdevice) -> BoltResult<Self> {
        let compute_capability = device_compute_capability(dev)?;
        let driver_version = driver_version()?;
        let host_page_size = host_page_size();
        let topology = MemoryTopology::detect(dev)?;
        Ok(Self {
            compute_capability,
            driver_version,
            host_page_size,
            topology,
        })
    }
}

/// RAII guard for a host slice page-locked and device-mapped via `cuMemHostRegister_v2`.
///
/// Synchronizes every stream recorded against its [`GpuView`]s before calling
/// `cuMemHostUnregister`, ensuring no kernel is still reading the host pages.
pub struct RegisteredHostSlice<'a, T: Pod> {
    aligned_ptr: *mut c_void,
    aligned_dptr: CUdeviceptr,
    offset: usize,
    len: usize,
    used_streams: Mutex<StreamSet>,
    _borrow: PhantomData<&'a [T]>,
}

// SAFETY: `aligned_ptr` is pinned read-only for `'a` and `used_streams` is a Mutex.
unsafe impl<'a, T: Pod> Send for RegisteredHostSlice<'a, T> {}

/// Selected host-to-GPU ingestion path for a typed buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IngestionStrategy {
    Coherent,
    Register,
    DiscreteCopy,
}

/// Choose how a host slice at `addr` (`byte_len` bytes, element alignment `align`)
/// should be exposed to CUDA kernels under `topology` and `mode`.
#[inline]
pub(crate) fn select_ingestion_strategy(
    addr: usize,
    byte_len: usize,
    align: usize,
    topology: MemoryTopology,
    mode: MemoryMode,
) -> IngestionStrategy {
    if byte_len == 0 || mode == MemoryMode::ForceDiscreteCopy {
        return IngestionStrategy::DiscreteCopy;
    }
    match topology {
        MemoryTopology::HardwareCoherentSystem => {
            if addr % align == 0 {
                IngestionStrategy::Coherent
            } else {
                IngestionStrategy::DiscreteCopy
            }
        }
        MemoryTopology::IntegratedZeroCopy => {
            // Below one OS page in Auto mode, page-pinning syscalls and 64 KB
            // page-sharing collisions cost more than copying a small slice.
            if mode == MemoryMode::Auto && byte_len < host_page_size() {
                IngestionStrategy::DiscreteCopy
            } else {
                IngestionStrategy::Register
            }
        }
        MemoryTopology::DiscretePcie => {
            if mode == MemoryMode::PreferZeroCopy {
                IngestionStrategy::Register
            } else {
                IngestionStrategy::DiscreteCopy
            }
        }
    }
}

/// Page-align `[addr, addr + byte_len)` and register it with `DEVICEMAP | READ_ONLY`.
///
/// Returns `(aligned_ptr, aligned_dptr, offset_from_aligned)`.
///
/// # Safety
/// `[addr, addr + byte_len)` must remain valid and immutable until the caller
/// unregisters `aligned_ptr` via `mem_host_unregister`.
pub(crate) unsafe fn register_host_range(
    addr: usize,
    byte_len: usize,
) -> BoltResult<(*mut c_void, CUdeviceptr, usize)> {
    let ps = host_page_size();
    let (aligned_addr, aligned_len, offset) = align_host_range_to_page(addr, byte_len, ps);
    let aligned_ptr = aligned_addr as *mut c_void;

    mem_host_register(
        aligned_ptr,
        aligned_len,
        CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_READ_ONLY,
    )?;
    match mem_host_get_device_pointer(aligned_ptr) {
        Ok(dptr) => Ok((aligned_ptr, dptr, offset)),
        Err(e) => {
            let _ = mem_host_unregister(aligned_ptr);
            Err(e)
        }
    }
}

/// Whether `cuMemHostRegister_v2` failure should fall back to an H2D copy.
#[inline]
pub(crate) fn is_registration_fallback_error(err: &BoltError) -> bool {
    matches!(
        err,
        BoltError::CudaWithCode { code, .. }
            if *code == CUDA_ERROR_NOT_SUPPORTED
                || *code == CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED
    )
}

impl<'a, T: Pod> RegisteredHostSlice<'a, T> {
    /// Page-align `slice` to [`host_page_size()`] and register it with `DEVICEMAP | READ_ONLY`.
    pub fn new(slice: &'a [T]) -> BoltResult<Self> {
        let byte_len = slice
            .len()
            .checked_mul(size_of::<T>())
            .ok_or_else(|| BoltError::Memory("RegisteredHostSlice byte_len overflow".into()))?;
        if byte_len == 0 {
            return Err(BoltError::Memory(
                "cannot register a zero-byte host slice".into(),
            ));
        }

        let (aligned_ptr, aligned_dptr, offset) =
            unsafe { register_host_range(slice.as_ptr() as usize, byte_len)? };

        Ok(Self {
            aligned_ptr,
            aligned_dptr,
            offset,
            len: slice.len(),
            used_streams: Mutex::new(StreamSet::default()),
            _borrow: PhantomData,
        })
    }

    /// Device pointer to the first element of the slice.
    #[inline]
    pub fn device_ptr(&self) -> CUdeviceptr {
        self.aligned_dptr + self.offset as u64
    }

    /// Borrow an immutable [`GpuView`] over the registered host slice.
    #[inline]
    pub fn view(&self) -> GpuView<'_, T> {
        let streams_ref: *const Mutex<StreamSet> = &self.used_streams;
        // SAFETY: `self` is borrowed for the lifetime of the returned view.
        unsafe { GpuView::from_raw_parts(self.device_ptr(), self.len, streams_ref) }
    }
}

impl<T: Pod> Drop for RegisteredHostSlice<'_, T> {
    fn drop(&mut self) {
        let guard = self.used_streams.lock();
        if !guard.is_empty() {
            fence_all_streams(&guard, real_stream_fence);
        }
        drop(guard);
        if let Err(e) = unsafe { mem_host_unregister(self.aligned_ptr) } {
            log::warn!("craton-bolt: cuMemHostUnregister failed on drop: {e}");
        }
    }
}

/// Borrowed hardware-coherent host slice (`HardwareCoherentSystem`).
pub struct CoherentHostSlice<'a, T: Pod> {
    dptr: CUdeviceptr,
    len: usize,
    used_streams: Mutex<StreamSet>,
    _borrow: PhantomData<&'a [T]>,
}

// SAFETY: `dptr` points to immutable `'a` host memory and `used_streams` is a Mutex.
unsafe impl<'a, T: Pod> Send for CoherentHostSlice<'a, T> {}

impl<'a, T: Pod> CoherentHostSlice<'a, T> {
    /// Device pointer to the first element of the slice.
    #[inline]
    pub fn device_ptr(&self) -> CUdeviceptr {
        self.dptr
    }

    /// Borrow an immutable [`GpuView`] over the coherent host slice.
    #[inline]
    pub fn view(&self) -> GpuView<'_, T> {
        let streams_ref: *const Mutex<StreamSet> = &self.used_streams;
        // SAFETY: `self` is borrowed for the lifetime of the returned view.
        unsafe { GpuView::from_raw_parts(self.dptr, self.len, streams_ref) }
    }
}

impl<T: Pod> Drop for CoherentHostSlice<'_, T> {
    fn drop(&mut self) {
        let guard = self.used_streams.lock();
        if !guard.is_empty() {
            // Fence all streams reading host memory before `'a` (RecordBatch) can drop.
            fence_all_streams(&guard, real_stream_fence);
        }
    }
}

/// Borrowed or device-copied input column backing [`GpuView`] creation.
pub enum DeviceColumnSource<'a, T: Pod> {
    /// Hardware-coherent host memory accessed directly over C2C/ATS.
    CoherentHost(CoherentHostSlice<'a, T>),
    /// Page-locked and device-mapped host slice (`IntegratedZeroCopy`).
    RegisteredHost(RegisteredHostSlice<'a, T>),
    /// Owned device allocation copied via H2D (`DiscretePcie` or fallback).
    OwnedDevice(GpuVec<T>),
}

impl<'a, T: Pod> DeviceColumnSource<'a, T> {
    /// Create a GPU-readable column source from `slice` according to `topology` and `mode`.
    pub fn from_slice(
        slice: &'a [T],
        topology: MemoryTopology,
        mode: MemoryMode,
    ) -> BoltResult<Self> {
        if slice.is_empty() {
            return Ok(Self::OwnedDevice(GpuVec::empty()));
        }
        let byte_len = std::mem::size_of_val(slice);
        let addr = slice.as_ptr() as usize;
        match select_ingestion_strategy(addr, byte_len, align_of::<T>(), topology, mode) {
            IngestionStrategy::Coherent => Ok(Self::CoherentHost(CoherentHostSlice {
                dptr: addr as CUdeviceptr,
                len: slice.len(),
                used_streams: Mutex::new(StreamSet::default()),
                _borrow: PhantomData,
            })),
            IngestionStrategy::Register => {
                Self::try_register_or_copy_with(slice, RegisteredHostSlice::new, GpuVec::from_slice)
            }
            IngestionStrategy::DiscreteCopy => Ok(Self::OwnedDevice(GpuVec::from_slice(slice)?)),
        }
    }

    fn try_register_or_copy_with(
        slice: &'a [T],
        register_fn: impl FnOnce(&'a [T]) -> BoltResult<RegisteredHostSlice<'a, T>>,
        copy_fn: impl FnOnce(&'a [T]) -> BoltResult<GpuVec<T>>,
    ) -> BoltResult<Self> {
        match register_fn(slice) {
            Ok(reg) => Ok(Self::RegisteredHost(reg)),
            Err(e) if is_registration_fallback_error(&e) => Ok(Self::OwnedDevice(copy_fn(slice)?)),
            Err(e) => Err(e),
        }
    }

    /// Borrow an immutable [`GpuView`] for kernel launch arguments.
    pub fn view(&self) -> GpuView<'_, T> {
        match self {
            Self::CoherentHost(c) => c.view(),
            Self::RegisteredHost(reg) => reg.view(),
            Self::OwnedDevice(vec) => vec.view(),
        }
    }

    /// Raw device pointer for the column data.
    pub fn device_ptr(&self) -> CUdeviceptr {
        match self {
            Self::CoherentHost(c) => c.device_ptr(),
            Self::RegisteredHost(reg) => reg.device_ptr(),
            Self::OwnedDevice(vec) => vec.device_ptr(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_classification_covers_all_arm_platforms() {
        // GH200 / GB200 / DGX Spark (ATS + pageable access)
        assert_eq!(
            MemoryTopology::from_attributes(true, true, false, true),
            MemoryTopology::HardwareCoherentSystem
        );
        // Jetson Orin / Thor (shared DRAM, no ATS page tables)
        assert_eq!(
            MemoryTopology::from_attributes(false, false, true, true),
            MemoryTopology::IntegratedZeroCopy
        );
        // Discrete PCIe GPU
        assert_eq!(
            MemoryTopology::from_attributes(false, false, false, true),
            MemoryTopology::DiscretePcie
        );
    }

    #[test]
    fn memory_mode_parsing() {
        assert_eq!(MemoryMode::parse("auto"), MemoryMode::Auto);
        assert_eq!(
            MemoryMode::parse("FORCE_COPY"),
            MemoryMode::ForceDiscreteCopy
        );
        assert_eq!(
            MemoryMode::parse("prefer_zero_copy"),
            MemoryMode::PreferZeroCopy
        );
        assert_eq!(MemoryMode::parse("unexpected"), MemoryMode::Auto);
    }

    #[test]
    fn coherent_host_zero_copy_needs_no_driver_call() {
        let data = [10i32, 20, 30, 40];
        let src = DeviceColumnSource::from_slice(
            &data,
            MemoryTopology::HardwareCoherentSystem,
            MemoryMode::Auto,
        )
        .expect("coherent host source should succeed without driver calls");
        assert!(matches!(src, DeviceColumnSource::CoherentHost { .. }));
        assert_eq!(src.device_ptr(), data.as_ptr() as usize as CUdeviceptr);
        assert_eq!(src.view().len(), 4);
    }

    #[test]
    fn empty_slice_short_circuits() {
        let empty: [i64; 0] = [];
        let src = DeviceColumnSource::from_slice(
            &empty,
            MemoryTopology::DiscretePcie,
            MemoryMode::ForceDiscreteCopy,
        )
        .expect("empty slice should not call driver");
        assert!(src.view().is_empty());
        assert_eq!(src.device_ptr(), 0);
    }

    #[test]
    fn integrated_zero_copy_skips_small_slices_in_auto_mode() {
        let ps = host_page_size();
        assert_eq!(
            select_ingestion_strategy(
                0x1000,
                ps / 2,
                4,
                MemoryTopology::IntegratedZeroCopy,
                MemoryMode::Auto,
            ),
            IngestionStrategy::DiscreteCopy
        );
        assert_eq!(
            select_ingestion_strategy(
                0x1000,
                ps,
                4,
                MemoryTopology::IntegratedZeroCopy,
                MemoryMode::Auto,
            ),
            IngestionStrategy::Register
        );
        assert_eq!(
            select_ingestion_strategy(
                0x1000,
                64,
                4,
                MemoryTopology::IntegratedZeroCopy,
                MemoryMode::PreferZeroCopy,
            ),
            IngestionStrategy::Register
        );
        assert_eq!(
            select_ingestion_strategy(
                0x1000,
                4096,
                4,
                MemoryTopology::HardwareCoherentSystem,
                MemoryMode::ForceDiscreteCopy,
            ),
            IngestionStrategy::DiscreteCopy
        );
        assert_eq!(
            select_ingestion_strategy(
                0x1002,
                4096,
                4,
                MemoryTopology::HardwareCoherentSystem,
                MemoryMode::Auto,
            ),
            IngestionStrategy::DiscreteCopy
        );
        assert_eq!(
            select_ingestion_strategy(
                0x1000,
                4096,
                4,
                MemoryTopology::DiscretePcie,
                MemoryMode::Auto,
            ),
            IngestionStrategy::DiscreteCopy
        );
        assert_eq!(
            select_ingestion_strategy(
                0x1000,
                4096,
                4,
                MemoryTopology::DiscretePcie,
                MemoryMode::PreferZeroCopy,
            ),
            IngestionStrategy::Register
        );
    }

    #[test]
    fn try_register_or_copy_falls_back_on_712_and_801() {
        let data = [1i32, 2, 3, 4];
        for code in [
            CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED,
            CUDA_ERROR_NOT_SUPPORTED,
        ] {
            let mut copied = false;
            let res = DeviceColumnSource::try_register_or_copy_with(
                &data,
                |_| {
                    Err(BoltError::CudaWithCode {
                        code,
                        message: "simulated".into(),
                    })
                },
                |_| {
                    copied = true;
                    Ok(GpuVec::empty())
                },
            )
            .expect("fallback should succeed");
            assert!(copied, "expected copy fallback for code {code}");
            assert!(matches!(res, DeviceColumnSource::OwnedDevice(_)));
        }

        let err = DeviceColumnSource::try_register_or_copy_with(
            &data,
            |_| {
                Err(BoltError::CudaWithCode {
                    code: 1,
                    message: "invalid value".into(),
                })
            },
            |_| Ok(GpuVec::empty()),
        );
        assert!(err.is_err());
    }
}
