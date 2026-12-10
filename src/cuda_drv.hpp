#pragma once
// Dynamic CUDA Driver API loader (nvcuda.dll) - zero CUDA Toolkit link dependency on Windows.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

using CUresult   = int;
using CUdevice   = int;
using CUcontext  = void*;
using CUmodule   = void*;
using CUfunction = void*;
using CUstream   = void*;
using CUevent    = void*;
using CUgraph    = void*;
using CUgraphExec = void*;
using CUdeviceptr = uint64_t;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr unsigned int CU_STREAM_NON_BLOCKING = 0x01;
constexpr unsigned int CU_EVENT_DISABLE_TIMING = 0x02;
constexpr unsigned int CU_MEMHOSTALLOC_PORTABLE = 0x01;
constexpr unsigned int CU_MEMHOSTALLOC_DEVICEMAP = 0x02;

struct CudaDrv {
    HMODULE dll = nullptr;

    CUresult (__stdcall *cuInit)(unsigned int) = nullptr;
    CUresult (__stdcall *cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (__stdcall *cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (__stdcall *cuCtxCreate_v2)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult (__stdcall *cuCtxDestroy_v2)(CUcontext) = nullptr;
    CUresult (__stdcall *cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (__stdcall *cuCtxSynchronize)() = nullptr;
    CUresult (__stdcall *cuMemGetInfo_v2)(size_t*, size_t*) = nullptr;
    CUresult (__stdcall *cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
    CUresult (__stdcall *cuMemFree_v2)(CUdeviceptr) = nullptr;
    CUresult (__stdcall *cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream) = nullptr;
    CUresult (__stdcall *cuMemHostAlloc)(void**, size_t, unsigned int) = nullptr;
    CUresult (__stdcall *cuMemFreeHost)(void*) = nullptr;
    CUresult (__stdcall *cuMemHostGetDevicePointer_v2)(CUdeviceptr*, void*, unsigned int) = nullptr;
    CUresult (__stdcall *cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (__stdcall *cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (__stdcall *cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (__stdcall *cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (__stdcall *cuMemcpyDtoDAsync_v2)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (__stdcall *cuModuleLoad)(CUmodule*, const char*) = nullptr;
    CUresult (__stdcall *cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (__stdcall *cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (__stdcall *cuLaunchKernel)(CUfunction,
        unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, CUstream, void**, void**) = nullptr;
    CUresult (__stdcall *cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (__stdcall *cuStreamDestroy_v2)(CUstream) = nullptr;
    CUresult (__stdcall *cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (__stdcall *cuStreamWaitEvent)(CUstream, CUevent, unsigned int) = nullptr;
    CUresult (__stdcall *cuEventCreate)(CUevent*, unsigned int) = nullptr;
    CUresult (__stdcall *cuEventDestroy_v2)(CUevent) = nullptr;
    CUresult (__stdcall *cuEventRecord)(CUevent, CUstream) = nullptr;
    CUresult (__stdcall *cuEventRecordWithFlags)(CUevent, CUstream, unsigned int) = nullptr;
    CUresult (__stdcall *cuEventSynchronize)(CUevent) = nullptr;
    CUresult (__stdcall *cuEventQuery)(CUevent) = nullptr;
    CUresult (__stdcall *cuStreamBeginCapture_v2)(CUstream, int) = nullptr;
    CUresult (__stdcall *cuStreamEndCapture)(CUstream, CUgraph*) = nullptr;
    CUresult (__stdcall *cuGraphInstantiateWithFlags)(CUgraphExec*, CUgraph, unsigned long long) = nullptr;
    CUresult (__stdcall *cuGraphLaunch)(CUgraphExec, CUstream) = nullptr;
    CUresult (__stdcall *cuGraphDestroy)(CUgraph) = nullptr;
    CUresult (__stdcall *cuGraphExecDestroy)(CUgraphExec) = nullptr;
    CUresult (__stdcall *cuGetErrorString)(CUresult, const char**) = nullptr;

    template<typename T>
    void load_sym(T& fn, const char* name) {
        fn = reinterpret_cast<T>(GetProcAddress(dll, name));
        if (!fn) throw std::runtime_error(std::string("nvcuda.dll missing symbol: ") + name);
    }

    void check(CUresult r, const char* msg) const {
        if (r != CUDA_SUCCESS) {
            const char* es = "unknown";
            if (cuGetErrorString) cuGetErrorString(r, &es);
            throw std::runtime_error(std::string("CUDA error in ") + msg + ": " + (es ? es : "?") + " (" + std::to_string(r) + ")");
        }
    }

    void init() {
        dll = LoadLibraryA("nvcuda.dll");
        if (!dll) throw std::runtime_error("Failed to load nvcuda.dll");
        load_sym(cuInit, "cuInit");
        load_sym(cuDeviceGet, "cuDeviceGet");
        load_sym(cuDeviceGetName, "cuDeviceGetName");
        load_sym(cuCtxCreate_v2, "cuCtxCreate_v2");
        load_sym(cuCtxDestroy_v2, "cuCtxDestroy_v2");
        load_sym(cuCtxSetCurrent, "cuCtxSetCurrent");
        load_sym(cuCtxSynchronize, "cuCtxSynchronize");
        load_sym(cuMemGetInfo_v2, "cuMemGetInfo_v2");
        load_sym(cuMemAlloc_v2, "cuMemAlloc_v2");
        load_sym(cuMemFree_v2, "cuMemFree_v2");
        load_sym(cuMemsetD8Async, "cuMemsetD8Async");
        load_sym(cuMemHostAlloc, "cuMemHostAlloc");
        load_sym(cuMemFreeHost, "cuMemFreeHost");
        load_sym(cuMemHostGetDevicePointer_v2, "cuMemHostGetDevicePointer_v2");
        load_sym(cuMemcpyHtoD_v2, "cuMemcpyHtoD_v2");
        load_sym(cuMemcpyDtoH_v2, "cuMemcpyDtoH_v2");
        load_sym(cuMemcpyHtoDAsync_v2, "cuMemcpyHtoDAsync_v2");
        load_sym(cuMemcpyDtoHAsync_v2, "cuMemcpyDtoHAsync_v2");
        load_sym(cuMemcpyDtoDAsync_v2, "cuMemcpyDtoDAsync_v2");
        load_sym(cuModuleLoad, "cuModuleLoad");
        load_sym(cuModuleLoadData, "cuModuleLoadData");
        load_sym(cuModuleGetFunction, "cuModuleGetFunction");
        load_sym(cuLaunchKernel, "cuLaunchKernel");
        load_sym(cuStreamCreate, "cuStreamCreate");
        load_sym(cuStreamDestroy_v2, "cuStreamDestroy_v2");
        load_sym(cuStreamSynchronize, "cuStreamSynchronize");
        load_sym(cuStreamWaitEvent, "cuStreamWaitEvent");
        load_sym(cuEventCreate, "cuEventCreate");
        load_sym(cuEventDestroy_v2, "cuEventDestroy_v2");
        load_sym(cuEventRecord, "cuEventRecord");
        load_sym(cuEventRecordWithFlags, "cuEventRecordWithFlags");
        load_sym(cuEventSynchronize, "cuEventSynchronize");
        load_sym(cuEventQuery, "cuEventQuery");
        load_sym(cuStreamBeginCapture_v2, "cuStreamBeginCapture_v2");
        load_sym(cuStreamEndCapture, "cuStreamEndCapture");
        load_sym(cuGraphInstantiateWithFlags, "cuGraphInstantiateWithFlags");
        load_sym(cuGraphLaunch, "cuGraphLaunch");
        load_sym(cuGraphDestroy, "cuGraphDestroy");
        load_sym(cuGraphExecDestroy, "cuGraphExecDestroy");
        load_sym(cuGetErrorString, "cuGetErrorString");
        check(cuInit(0), "cuInit");
    }
};
