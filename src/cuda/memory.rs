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
        let pageable = device_attribute(dev, CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS)? == 1;
        let host_tables = device_attribute(
            dev,
            CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
        )? == 1;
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
    // Boxed so the Mutex address stays stable if RegisteredHostSlice moves.
    used_streams: Box<Mutex<StreamSet>>,
    _borrow: PhantomData<&'a [T]>,
}

// SAFETY: `aligned_ptr` is pinned read-only for `'a` and `used_streams` is a Mutex.
unsafe impl<'a, T: Pod> Send for RegisteredHostSlice<'a, T> {}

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

        let ps = host_page_size();
        let (aligned_addr, aligned_len, offset) =
            align_host_range_to_page(slice.as_ptr() as usize, byte_len, ps);
        let aligned_ptr = aligned_addr as *mut c_void;

        unsafe {
            mem_host_register(
                aligned_ptr,
                aligned_len,
                CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_READ_ONLY,
            )?;
        }
        let aligned_dptr = match unsafe { mem_host_get_device_pointer(aligned_ptr) } {
            Ok(dptr) => dptr,
            Err(e) => {
                let _ = unsafe { mem_host_unregister(aligned_ptr) };
                return Err(e);
            }
        };

        Ok(Self {
            aligned_ptr,
            aligned_dptr,
            offset,
            len: slice.len(),
            used_streams: Box::new(Mutex::new(StreamSet::default())),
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
        let streams_ref: *const Mutex<StreamSet> = &*self.used_streams;
        // SAFETY: `self.used_streams` is boxed and outlives the returned view.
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
    used_streams: Box<Mutex<StreamSet>>,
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
        let streams_ref: *const Mutex<StreamSet> = &*self.used_streams;
        // SAFETY: `used_streams` is boxed and outlives the returned view.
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
        if mode == MemoryMode::ForceDiscreteCopy {
            return Ok(Self::OwnedDevice(GpuVec::from_slice(slice)?));
        }

        match topology {
            MemoryTopology::HardwareCoherentSystem => {
                let addr = slice.as_ptr() as usize;
                if addr % align_of::<T>() != 0 {
                    return Ok(Self::OwnedDevice(GpuVec::from_slice(slice)?));
                }
                Ok(Self::CoherentHost(CoherentHostSlice {
                    dptr: addr as CUdeviceptr,
                    len: slice.len(),
                    used_streams: Box::new(Mutex::new(StreamSet::default())),
                    _borrow: PhantomData,
                }))
            }
            MemoryTopology::IntegratedZeroCopy => Self::try_register_or_copy(slice),
            MemoryTopology::DiscretePcie => {
                if mode == MemoryMode::PreferZeroCopy {
                    Self::try_register_or_copy(slice)
                } else {
                    Ok(Self::OwnedDevice(GpuVec::from_slice(slice)?))
                }
            }
        }
    }

    fn try_register_or_copy(slice: &'a [T]) -> BoltResult<Self> {
        match RegisteredHostSlice::new(slice) {
            Ok(reg) => Ok(Self::RegisteredHost(reg)),
            Err(BoltError::CudaWithCode { code, .. })
                if code == CUDA_ERROR_NOT_SUPPORTED
                    || code == CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED =>
            {
                Ok(Self::OwnedDevice(GpuVec::from_slice(slice)?))
            }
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
}
