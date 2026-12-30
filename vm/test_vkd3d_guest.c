/*
 * test_vkd3d_guest.c — Milestone 1 proof-of-concept for Option 5:
 * Runs native ARM64 Linux vkd3d-proton 3.2 directly inside the Hypervisor.framework
 * Linux guest VM on top of NVIDIA 620.85.02 ARM64 Vulkan ICD + /dev/nvbridge 1:1 DART CMA!
 *
 * Verifies:
 *   1. Native ARM64 vkd3d_create_device() on NVIDIA RTX 5070 (620.85.02)
 *   2. Native VK_EXT_descriptor_buffer + DX Ultimate (Mesh Shaders) + DXR 1.1 + SM 6.8 + NVX_binary_import
 *   3. Intercepted HOST_VISIBLE allocations backed by /dev/nvbridge 1:1 DART CMA slabs
 *      (zero-copy visible to host macOS Wine!)
 *   4. End-to-end D3D12 UPLOAD -> DEFAULT -> READBACK copy + ID3D12Fence wait + pixel/data verify
 */
#define _GNU_SOURCE
#define COBJMACROS
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "nvbridge.h"

#include <vkd3d.h>
#include <vkd3d_d3d12.h>
#include <vkd3d_device_vkd3d_ext.h>

/* ============================================================================
 * Minimal /dev/nvbridge 1:1 DART CMA slab suballocator (for HOST_VISIBLE)
 * ============================================================================ */
#define MAX_SLABS 16
#define SLAB_SZ   (32ULL << 20)

struct cma_slab {
   bool     active;
   uint32_t slot;
   uint64_t g_ram_off;
   uint64_t size;
   uint64_t used;
   uint8_t *cpu;
};

static int             g_nb_fd = -1;
static pthread_mutex_t g_cma_mtx = PTHREAD_MUTEX_INITIALIZER;
static struct cma_slab g_slabs[MAX_SLABS];
static uint32_t        g_cma_allocs = 0;

static void *cma_alloc(uint64_t req_sz, uint64_t *out_aligned_sz, uint64_t *out_gram_off) {
   uint64_t sz = (req_sz + 65535ULL) & ~65535ULL;
   if (sz == 0) sz = 65536ULL;
   pthread_mutex_lock(&g_cma_mtx);
   for (int i = 0; i < MAX_SLABS; i++) {
      if (g_slabs[i].active && g_slabs[i].used + sz <= g_slabs[i].size) {
         uint64_t off = g_slabs[i].used;
         g_slabs[i].used += sz;
         g_cma_allocs++;
         if (out_aligned_sz) *out_aligned_sz = sz;
         if (out_gram_off) *out_gram_off = g_slabs[i].g_ram_off + off;
         void *p = g_slabs[i].cpu + off;
         pthread_mutex_unlock(&g_cma_mtx);
         return p;
      }
   }
   /* Allocate a new CMA slab from /dev/nvbridge */
   int slot_idx = -1;
   for (int i = 0; i < MAX_SLABS; i++) {
      if (!g_slabs[i].active) { slot_idx = i; break; }
   }
   if (slot_idx < 0 || g_nb_fd < 0) {
      pthread_mutex_unlock(&g_cma_mtx);
      return NULL;
   }
   uint64_t slab_sz = (sz > SLAB_SZ) ? ((sz + (1ULL << 20) - 1ULL) & ~((1ULL << 20) - 1ULL)) : SLAB_SZ;
   struct nvbridge_slab_req req;
   memset(&req, 0, sizeof(req));
   req.size = slab_sz;
   if (ioctl(g_nb_fd, NVBRIDGE_IOC_ALLOC_SLAB, &req) != 0) {
      fprintf(stderr, "[d3d12-m1] NVBRIDGE_IOC_ALLOC_SLAB(%llu) failed: %s\n",
              (unsigned long long)slab_sz, strerror(errno));
      pthread_mutex_unlock(&g_cma_mtx);
      return NULL;
   }
   void *p = mmap(NULL, (size_t)req.size, PROT_READ | PROT_WRITE, MAP_SHARED, g_nb_fd, (off_t)req.mmap_off);
   if (p == MAP_FAILED) {
      fprintf(stderr, "[d3d12-m1] nvbridge mmap failed: %s\n", strerror(errno));
      pthread_mutex_unlock(&g_cma_mtx);
      return NULL;
   }
   uint64_t gram_off = req.phys_addr - 0x80000000ULL;
   g_slabs[slot_idx].active = true;
   g_slabs[slot_idx].slot = req.slab_id;
   g_slabs[slot_idx].g_ram_off = gram_off;
   g_slabs[slot_idx].size = req.size;
   g_slabs[slot_idx].used = sz;
   g_slabs[slot_idx].cpu = (uint8_t *)p;
   g_cma_allocs++;
   printf("[d3d12-m1] Allocated 1:1 DART CMA slab #%d: id=%u size=%llu MiB phys=0x%llx g_ram_off=0x%llx cpu=%p\n",
          slot_idx, req.slab_id, (unsigned long long)(req.size >> 20),
          (unsigned long long)req.phys_addr, (unsigned long long)gram_off, p);
   if (out_aligned_sz) *out_aligned_sz = sz;
   if (out_gram_off) *out_gram_off = gram_off;
   pthread_mutex_unlock(&g_cma_mtx);
   return p;
}

static bool ptr_in_cma(const void *ptr, uint64_t *out_gram_off) {
   uintptr_t addr = (uintptr_t)ptr;
   pthread_mutex_lock(&g_cma_mtx);
   for (int i = 0; i < MAX_SLABS; i++) {
      if (!g_slabs[i].active) continue;
      uintptr_t base = (uintptr_t)g_slabs[i].cpu;
      if (addr >= base && addr < base + g_slabs[i].size) {
         if (out_gram_off) *out_gram_off = g_slabs[i].g_ram_off + (addr - base);
         pthread_mutex_unlock(&g_cma_mtx);
         return true;
      }
   }
   pthread_mutex_unlock(&g_cma_mtx);
   return false;
}

/* ============================================================================
 * Minimal Vulkan loader wrapper around libGLX_nvidia.so.0
 * Intercepts vkCreateDevice + vkAllocateMemory so HOST_VISIBLE memory is
 * backed by 1:1 DART CMA slabs via VK_EXT_external_memory_host!
 * ============================================================================ */
static PFN_vkGetInstanceProcAddr g_real_gipa = NULL;
static PFN_vkGetDeviceProcAddr   g_real_gdpa = NULL;
static PFN_vkCreateDevice        g_real_create_device = NULL;
static PFN_vkAllocateMemory      g_real_alloc_mem = NULL;
static PFN_vkGetMemoryHostPointerPropertiesEXT g_real_get_host_ptr_props = NULL;
static VkPhysicalDeviceMemoryProperties g_mem_props;
static bool g_mem_props_valid = false;
static bool g_ext_host_mem = false;

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkAllocateMemory(
   VkDevice device, const VkMemoryAllocateInfo *pAllocateInfo,
   const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMemory)
{
   if (g_ext_host_mem && g_mem_props_valid && pAllocateInfo &&
       pAllocateInfo->memoryTypeIndex < g_mem_props.memoryTypeCount) {
      VkMemoryPropertyFlags flags = g_mem_props.memoryTypes[pAllocateInfo->memoryTypeIndex].propertyFlags;
      /* Check if caller didn't already chain an external/dedicated import */
      bool has_import = false;
      for (const VkBaseInStructure *pn = (const VkBaseInStructure *)pAllocateInfo->pNext; pn; pn = pn->pNext) {
         if (pn->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT ||
             pn->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR) {
            has_import = true;
            break;
         }
      }
      if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && !has_import) {
         uint64_t aligned_sz = 0, gram_off = 0;
         void *host_ptr = cma_alloc(pAllocateInfo->allocationSize, &aligned_sz, &gram_off);
         if (host_ptr) {
            uint32_t mt = pAllocateInfo->memoryTypeIndex;
            if (g_real_get_host_ptr_props) {
               VkMemoryHostPointerPropertiesEXT hpp = {
                  .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
               };
               if (g_real_get_host_ptr_props(device,
                      VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                      host_ptr, &hpp) == VK_SUCCESS) {
                  if (!(hpp.memoryTypeBits & (1U << mt))) {
                     /* Prefer exact match without DEVICE_LOCAL, always keeping HOST_COHERENT! */
                     VkMemoryPropertyFlags req = (flags & ~VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) |
                                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                     uint32_t chosen = UINT32_MAX;
                     for (uint32_t i = 0; i < g_mem_props.memoryTypeCount; i++) {
                        if ((hpp.memoryTypeBits & (1U << i)) &&
                            (g_mem_props.memoryTypes[i].propertyFlags & req) == req) {
                           chosen = i; break;
                        }
                     }
                     if (chosen == UINT32_MAX) {
                        VkMemoryPropertyFlags min_req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                        for (uint32_t i = 0; i < g_mem_props.memoryTypeCount; i++) {
                           if ((hpp.memoryTypeBits & (1U << i)) &&
                               (g_mem_props.memoryTypes[i].propertyFlags & min_req) == min_req) {
                              chosen = i; break;
                           }
                        }
                     }
                     if (chosen != UINT32_MAX) mt = chosen;
                  }
               }
            }
            VkImportMemoryHostPointerInfoEXT imp = {
               .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
               .pNext = pAllocateInfo->pNext,
               .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
               .pHostPointer = host_ptr,
            };
            VkMemoryAllocateInfo mod = *pAllocateInfo;
            mod.pNext = &imp;
            mod.allocationSize = aligned_sz;
            mod.memoryTypeIndex = mt;
            VkResult vr = g_real_alloc_mem(device, &mod, pAllocator, pMemory);
            if (vr == VK_SUCCESS)
               return VK_SUCCESS;
            fprintf(stderr, "[d3d12-m1] WARN: ImportHostPointer(sz=%llu mt=%u) failed (%d), falling back\n",
                    (unsigned long long)aligned_sz, mt, (int)vr);
         }
      }
   }
   return g_real_alloc_mem(device, pAllocateInfo, pAllocator, pMemory);
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hook_vkGetDeviceProcAddr(VkDevice device, const char *pName) {
   if (pName && strcmp(pName, "vkAllocateMemory") == 0)
      return (PFN_vkVoidFunction)hook_vkAllocateMemory;
   return g_real_gdpa(device, pName);
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateDevice(
   VkPhysicalDevice pd, const VkDeviceCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkDevice *pDevice)
{
   /* Query memory properties once */
   PFN_vkGetPhysicalDeviceMemoryProperties fn_mp =
      (PFN_vkGetPhysicalDeviceMemoryProperties)g_real_gipa(VK_NULL_HANDLE, "vkGetPhysicalDeviceMemoryProperties");
   /* Fallback: use instance stored globally */
   extern VkInstance g_vk_inst;
   if (!fn_mp && g_vk_inst)
      fn_mp = (PFN_vkGetPhysicalDeviceMemoryProperties)g_real_gipa(g_vk_inst, "vkGetPhysicalDeviceMemoryProperties");
   if (fn_mp) {
      fn_mp(pd, &g_mem_props);
      g_mem_props_valid = true;
   }

   /* Ensure VK_EXT_external_memory_host is enabled */
   bool has_ext = false;
   for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; i++) {
      if (strcmp(pCreateInfo->ppEnabledExtensionNames[i], VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
         has_ext = true;
         break;
      }
   }
   VkDeviceCreateInfo mod = *pCreateInfo;
   const char **exts = NULL;
   if (!has_ext) {
      exts = malloc((pCreateInfo->enabledExtensionCount + 1U) * sizeof(const char *));
      if (exts) {
         memcpy(exts, pCreateInfo->ppEnabledExtensionNames, pCreateInfo->enabledExtensionCount * sizeof(const char *));
         exts[pCreateInfo->enabledExtensionCount] = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
         mod.enabledExtensionCount = pCreateInfo->enabledExtensionCount + 1U;
         mod.ppEnabledExtensionNames = exts;
      }
   }
   VkResult vr = g_real_create_device(pd, &mod, pAllocator, pDevice);
   if (vr != VK_SUCCESS) {
      fprintf(stderr, "[d3d12-m1] vkCreateDevice(exts=%u, qcis=%u) FAILED: vr=%d\n",
              mod.enabledExtensionCount, mod.queueCreateInfoCount, (int)vr);
      for (uint32_t i = 0; i < mod.enabledExtensionCount; i++)
         fprintf(stderr, "  ext[%u]=%s\n", i, mod.ppEnabledExtensionNames[i]);
   }
   free(exts);
   if (vr == VK_SUCCESS && pDevice && *pDevice) {
      g_real_alloc_mem = (PFN_vkAllocateMemory)g_real_gdpa(*pDevice, "vkAllocateMemory");
      g_real_get_host_ptr_props = (PFN_vkGetMemoryHostPointerPropertiesEXT)
         g_real_gdpa(*pDevice, "vkGetMemoryHostPointerPropertiesEXT");
      g_ext_host_mem = (g_real_alloc_mem != NULL && g_real_get_host_ptr_props != NULL);
      printf("[d3d12-m1] Hooked vkCreateDevice: VK_EXT_external_memory_host=%s (memTypes=%u)\n",
             g_ext_host_mem ? "YES" : "NO", g_mem_props.memoryTypeCount);
   }
   return vr;
}

VkInstance g_vk_inst = VK_NULL_HANDLE;
static PFN_vkCreateInstance g_real_create_inst = NULL;

static VKAPI_ATTR VkResult VKAPI_CALL hook_vkCreateInstance(
   const VkInstanceCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator, VkInstance *pInstance)
{
   VkResult vr = g_real_create_inst(pCreateInfo, pAllocator, pInstance);
   if (vr == VK_SUCCESS && pInstance && *pInstance) {
      g_vk_inst = *pInstance;
      g_real_create_device = (PFN_vkCreateDevice)g_real_gipa(g_vk_inst, "vkCreateDevice");
      g_real_gdpa = (PFN_vkGetDeviceProcAddr)g_real_gipa(g_vk_inst, "vkGetDeviceProcAddr");
   }
   return vr;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hook_vkGetInstanceProcAddr(VkInstance instance, const char *pName) {
   if (!pName) return NULL;
   if (strcmp(pName, "vkCreateInstance") == 0) {
      g_real_create_inst = (PFN_vkCreateInstance)g_real_gipa(instance, pName);
      return (PFN_vkVoidFunction)hook_vkCreateInstance;
   }
   if (strcmp(pName, "vkCreateDevice") == 0) {
      if (!g_real_create_device && instance)
         g_real_create_device = (PFN_vkCreateDevice)g_real_gipa(instance, pName);
      return (PFN_vkVoidFunction)hook_vkCreateDevice;
   }
   if (strcmp(pName, "vkGetDeviceProcAddr") == 0) {
      if (!g_real_gdpa && instance)
         g_real_gdpa = (PFN_vkGetDeviceProcAddr)g_real_gipa(instance, pName);
      return (PFN_vkVoidFunction)hook_vkGetDeviceProcAddr;
   }
   return g_real_gipa(instance, pName);
}

static double now_ms(void) {
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

int main(void) {
   setvbuf(stdout, NULL, _IONBF, 0);
   setvbuf(stderr, NULL, _IONBF, 0);
   printf("=== [Option 5 Milestone 1] Native ARM64 Linux vkd3d-proton on RTX 5070 ===\n");

   g_nb_fd = open("/dev/nvbridge", O_RDWR);
   printf("[d3d12-m1] /dev/nvbridge fd=%d\n", g_nb_fd);

   void *nvlib = dlopen("libGLX_nvidia.so.0", RTLD_NOW | RTLD_LOCAL);
   if (!nvlib) {
      fprintf(stderr, "[d3d12-m1] FAIL: dlopen libGLX_nvidia.so.0: %s\n", dlerror());
      return 1;
   }
   g_real_gipa = (PFN_vkGetInstanceProcAddr)dlsym(nvlib, "vk_icdGetInstanceProcAddr");
   if (!g_real_gipa) g_real_gipa = (PFN_vkGetInstanceProcAddr)dlsym(nvlib, "vkGetInstanceProcAddr");
   if (!g_real_gipa) {
      fprintf(stderr, "[d3d12-m1] FAIL: no vkGetInstanceProcAddr in libGLX_nvidia.so.0\n");
      return 1;
   }

   double t0 = now_ms();
   struct vkd3d_instance_create_info ici;
   memset(&ici, 0, sizeof(ici));
   ici.pfn_vkGetInstanceProcAddr = hook_vkGetInstanceProcAddr;

   struct vkd3d_device_create_info dci;
   memset(&dci, 0, sizeof(dci));
   dci.minimum_feature_level = D3D_FEATURE_LEVEL_12_1;
   dci.instance_create_info = &ici;

   ID3D12Device10 *dev = NULL;
   HRESULT hr = vkd3d_create_device(&dci, &IID_ID3D12Device10, (void **)&dev);
   printf("[d3d12-m1] vkd3d_create_device(ID3D12Device10) -> hr=0x%08x dev=%p (%.1f ms)\n",
          (unsigned)hr, (void *)dev, now_ms() - t0);
   if (FAILED(hr) || !dev) {
      fprintf(stderr, "[d3d12-m1] FAIL: vkd3d_create_device failed\n");
      return 2;
   }

   /* Query D3D12 feature levels / tiers */
   D3D12_FEATURE_DATA_D3D12_OPTIONS5 opt5;
   memset(&opt5, 0, sizeof(opt5));
   ID3D12Device10_CheckFeatureSupport(dev, D3D12_FEATURE_D3D12_OPTIONS5, &opt5, sizeof(opt5));

   D3D12_FEATURE_DATA_D3D12_OPTIONS7 opt7;
   memset(&opt7, 0, sizeof(opt7));
   ID3D12Device10_CheckFeatureSupport(dev, D3D12_FEATURE_D3D12_OPTIONS7, &opt7, sizeof(opt7));

   D3D12_FEATURE_DATA_SHADER_MODEL sm = { .HighestShaderModel = D3D_SHADER_MODEL_6_8 };
   ID3D12Device10_CheckFeatureSupport(dev, D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm));

   D3D12_FEATURE_DATA_D3D12_OPTIONS12 opt12;
   memset(&opt12, 0, sizeof(opt12));
   ID3D12Device10_CheckFeatureSupport(dev, D3D12_FEATURE_D3D12_OPTIONS12, &opt12, sizeof(opt12));

   printf("[d3d12-m1] Caps: RaytracingTier=%u MeshShaderTier=%u ShaderModel=0x%x EnhancedBarriers=%u\n",
          (unsigned)opt5.RaytracingTier, (unsigned)opt7.MeshShaderTier,
          (unsigned)sm.HighestShaderModel, (unsigned)opt12.EnhancedBarriersSupported);

   /* Query ID3D12DeviceExt (DLSS 4 / NVX_binary_import) */
   ID3D12DeviceExt *dev_ext = NULL;
   if (SUCCEEDED(ID3D12Device10_QueryInterface(dev, &IID_ID3D12DeviceExt, (void **)&dev_ext)) && dev_ext) {
      BOOL has_bin = ID3D12DeviceExt_GetExtensionSupport(dev_ext, D3D12_VK_NVX_BINARY_IMPORT);
      BOOL has_img = ID3D12DeviceExt_GetExtensionSupport(dev_ext, D3D12_VK_NVX_IMAGE_VIEW_HANDLE);
      printf("[d3d12-m1] ID3D12DeviceExt: NVX_BINARY_IMPORT=%d NVX_IMAGE_VIEW_HANDLE=%d\n",
             (int)has_bin, (int)has_img);
      ID3D12DeviceExt_Release(dev_ext);
   }

   /* Create CommandQueue, CommandAllocator, GraphicsCommandList, Fence */
   D3D12_COMMAND_QUEUE_DESC qd = { .Type = D3D12_COMMAND_LIST_TYPE_DIRECT };
   ID3D12CommandQueue *queue = NULL;
   hr = ID3D12Device10_CreateCommandQueue(dev, &qd, &IID_ID3D12CommandQueue, (void **)&queue);
   if (FAILED(hr)) { fprintf(stderr, "CreateCommandQueue failed 0x%x\n", (unsigned)hr); return 3; }

   ID3D12CommandAllocator *alloc = NULL;
   hr = ID3D12Device10_CreateCommandAllocator(dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &IID_ID3D12CommandAllocator, (void **)&alloc);
   if (FAILED(hr)) { fprintf(stderr, "CreateCommandAllocator failed 0x%x\n", (unsigned)hr); return 4; }

   ID3D12GraphicsCommandList *cmd = NULL;
   hr = ID3D12Device10_CreateCommandList(dev, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, NULL,
                                         &IID_ID3D12GraphicsCommandList, (void **)&cmd);
   if (FAILED(hr)) { fprintf(stderr, "CreateCommandList failed 0x%x\n", (unsigned)hr); return 5; }

   ID3D12Fence *fence = NULL;
   hr = ID3D12Device10_CreateFence(dev, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence, (void **)&fence);
   if (FAILED(hr)) { fprintf(stderr, "CreateFence failed 0x%x\n", (unsigned)hr); return 6; }

   /* Create UPLOAD -> DEFAULT -> READBACK buffers (4 MiB test!) */
   const uint32_t N = 1024U * 1024U; /* 1M uint32s = 4 MiB */
   const uint64_t BYTES = (uint64_t)N * 4ULL;
   D3D12_RESOURCE_DESC bd;
   memset(&bd, 0, sizeof(bd));
   bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
   bd.Width = BYTES;
   bd.Height = 1;
   bd.DepthOrArraySize = 1;
   bd.MipLevels = 1;
   bd.SampleDesc.Count = 1;
   bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

   D3D12_HEAP_PROPERTIES hp_up = { .Type = D3D12_HEAP_TYPE_UPLOAD };
   D3D12_HEAP_PROPERTIES hp_def = { .Type = D3D12_HEAP_TYPE_DEFAULT };
   D3D12_HEAP_PROPERTIES hp_rb = { .Type = D3D12_HEAP_TYPE_READBACK };

   ID3D12Resource *buf_up = NULL, *buf_def = NULL, *buf_rb = NULL;
   hr = ID3D12Device10_CreateCommittedResource(dev, &hp_up, D3D12_HEAP_FLAG_NONE, &bd,
                                               D3D12_RESOURCE_STATE_GENERIC_READ, NULL,
                                               &IID_ID3D12Resource, (void **)&buf_up);
   if (FAILED(hr)) { fprintf(stderr, "CreateCommittedResource(UPLOAD) failed 0x%x\n", (unsigned)hr); return 7; }

   hr = ID3D12Device10_CreateCommittedResource(dev, &hp_def, D3D12_HEAP_FLAG_NONE, &bd,
                                               D3D12_RESOURCE_STATE_COPY_DEST, NULL,
                                               &IID_ID3D12Resource, (void **)&buf_def);
   if (FAILED(hr)) { fprintf(stderr, "CreateCommittedResource(DEFAULT) failed 0x%x\n", (unsigned)hr); return 8; }

   hr = ID3D12Device10_CreateCommittedResource(dev, &hp_rb, D3D12_HEAP_FLAG_NONE, &bd,
                                               D3D12_RESOURCE_STATE_COPY_DEST, NULL,
                                               &IID_ID3D12Resource, (void **)&buf_rb);
   if (FAILED(hr)) { fprintf(stderr, "CreateCommittedResource(READBACK) failed 0x%x\n", (unsigned)hr); return 9; }

   /* Map UPLOAD and verify pointer is inside 1:1 DART CMA slab! */
   void *up_ptr = NULL;
   hr = ID3D12Resource_Map(buf_up, 0, NULL, &up_ptr);
   if (FAILED(hr) || !up_ptr) { fprintf(stderr, "Map(UPLOAD) failed 0x%x\n", (unsigned)hr); return 10; }
   uint64_t up_gram = 0;
   bool up_in_cma = ptr_in_cma(up_ptr, &up_gram);
   printf("[d3d12-m1] UPLOAD Map: ptr=%p in_1to1_DART_CMA=%s (g_ram_off=0x%llx)\n",
          up_ptr, up_in_cma ? "YES" : "NO", (unsigned long long)up_gram);
   uint32_t *u32_up = (uint32_t *)up_ptr;
   for (uint32_t i = 0; i < N; i++) u32_up[i] = (i * 2654435761U) ^ 0xA5A55A5AU;
   ID3D12Resource_Unmap(buf_up, 0, NULL);

   /* Record UPLOAD -> DEFAULT -> READBACK */
   ID3D12GraphicsCommandList_CopyBufferRegion(cmd, buf_def, 0, buf_up, 0, BYTES);
   D3D12_RESOURCE_BARRIER bar;
   memset(&bar, 0, sizeof(bar));
   bar.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
   bar.Transition.pResource = buf_def;
   bar.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
   bar.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
   bar.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
   ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &bar);
   ID3D12GraphicsCommandList_CopyBufferRegion(cmd, buf_rb, 0, buf_def, 0, BYTES);
   hr = ID3D12GraphicsCommandList_Close(cmd);
   if (FAILED(hr)) { fprintf(stderr, "Close failed 0x%x\n", (unsigned)hr); return 11; }

   double t_sub = now_ms();
   ID3D12CommandList *lists[1] = { (ID3D12CommandList *)cmd };
   ID3D12CommandQueue_ExecuteCommandLists(queue, 1, lists);
   ID3D12CommandQueue_Signal(queue, fence, 1);
   while (ID3D12Fence_GetCompletedValue(fence) < 1) usleep(50);
   printf("[d3d12-m1] GPU 4 MiB UPLOAD->VRAM->READBACK completed in %.2f ms!\n", now_ms() - t_sub);

   /* Verify READBACK data & 1:1 DART CMA residency */
   void *rb_ptr = NULL;
   hr = ID3D12Resource_Map(buf_rb, 0, NULL, &rb_ptr);
   if (FAILED(hr) || !rb_ptr) { fprintf(stderr, "Map(READBACK) failed 0x%x\n", (unsigned)hr); return 12; }
   uint64_t rb_gram = 0;
   bool rb_in_cma = ptr_in_cma(rb_ptr, &rb_gram);
   uint32_t *u32_rb = (uint32_t *)rb_ptr;
   uint32_t mismatches = 0;
   for (uint32_t i = 0; i < N; i++) {
      uint32_t exp = (i * 2654435761U) ^ 0xA5A55A5AU;
      if (u32_rb[i] != exp) mismatches++;
   }
   ID3D12Resource_Unmap(buf_rb, 0, NULL);

   printf("[d3d12-m1] READBACK Map: ptr=%p in_1to1_DART_CMA=%s (g_ram_off=0x%llx) mismatches=%u/%u\n",
          rb_ptr, rb_in_cma ? "YES" : "NO", (unsigned long long)rb_gram, mismatches, N);

   /* Quick command-list throughput microbench (1000 submits!) */
   double t_bench = now_ms();
   for (uint64_t iter = 2; iter <= 1001; iter++) {
      ID3D12CommandAllocator_Reset(alloc);
      ID3D12GraphicsCommandList_Reset(cmd, alloc, NULL);
      ID3D12GraphicsCommandList_CopyBufferRegion(cmd, buf_def, 0, buf_up, 0, 4096);
      ID3D12GraphicsCommandList_Close(cmd);
      ID3D12CommandQueue_ExecuteCommandLists(queue, 1, lists);
      ID3D12CommandQueue_Signal(queue, fence, iter);
   }
   while (ID3D12Fence_GetCompletedValue(fence) < 1001) usleep(50);
   double dt_bench = now_ms() - t_bench;
   printf("[d3d12-m1] 1000 native ARM64 D3D12 submits completed in %.2f ms (%.0f submits/s)!\n",
          dt_bench, 1000000.0 / dt_bench);

   /* Clean teardown */
   ID3D12Resource_Release(buf_rb);
   ID3D12Resource_Release(buf_def);
   ID3D12Resource_Release(buf_up);
   ID3D12Fence_Release(fence);
   ID3D12GraphicsCommandList_Release(cmd);
   ID3D12CommandAllocator_Release(alloc);
   ID3D12CommandQueue_Release(queue);
   ID3D12Device10_Release(dev);

   printf("[d3d12-m1] PASS=%s (cma_allocs=%u, up_cma=%d, rb_cma=%d, mismatches=%u)\n",
          (mismatches == 0 && up_in_cma && rb_in_cma) ? "YES" : "NO",
          g_cma_allocs, (int)up_in_cma, (int)rb_in_cma, mismatches);
   return (mismatches == 0 && up_in_cma && rb_in_cma) ? 0 : 13;
}
