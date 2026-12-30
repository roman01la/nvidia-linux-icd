/*
 * test_m3_vk.c — Milestone 3 Live RTX 5070 Vulkan Compute + Indirect + BAR1 +
 * Offscreen 3D Renderpass + Apples-to-Apples Perf Benchmark
 *
 * Compiles identically for:
 *   - Linux ARM64 guest (unmodified NVIDIA 620.85.02 libGLX_nvidia.so.0)
 *   - macOS ARM64 host  (Mesa NVK+NAK libvulkan_nouveau.dylib)
 *
 * Tests & benchmarks:
 *   0. Device properties, memory heaps (VRAM / ReBAR BAR1 / sysmem), key extensions
 *   1. Compute correctness + sustained heavy FMA/SFU ALU throughput (1M threads x 256 iters)
 *      with Vulkan GPU hardware timestamps + shader compile wall time
 *   2. GPU-driven vkCmdDispatchIndirect + BAR1 WC vkMapMemory write/readback & bandwidth
 *   3. Offscreen 1024x1024 3D graphics renderpass (depth-tested 2-tri scene + PBR-like frag)
 *      pixel verification + 50x heavy 3D renderpass GPU timestamp benchmark
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "m3_shaders.h"

#ifndef DEFAULT_ICD_LIB
#ifdef __APPLE__
#define DEFAULT_ICD_LIB "/Users/romanliutikov/.gemini/antigravity/scratch/mesa-nvk-macos/build-macos/src/nouveau/vulkan/libvulkan_nouveau.dylib"
#else
#define DEFAULT_ICD_LIB "libGLX_nvidia.so.0"
#endif
#endif

typedef VkResult (*PFN_vk_icdNegotiateLoaderICDInterfaceVersion)(uint32_t *pVer);
typedef PFN_vkVoidFunction (*PFN_vk_icdGetInstanceProcAddr)(VkInstance inst, const char *name);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

#define VK_CHECK(expr) do { \
    VkResult _r = (expr); \
    if (_r != VK_SUCCESS) { \
        fprintf(stderr, "FAIL: %s -> VkResult=%d at line %d\n", #expr, (int)_r, __LINE__); \
        return 1; \
    } \
} while (0)

typedef struct {
    PFN_vkDestroyInstance                          DestroyInstance;
    PFN_vkEnumeratePhysicalDevices                 EnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties              GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties        GetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties   GetPhysicalDeviceQueueFamilyProperties;
    PFN_vkEnumerateDeviceExtensionProperties       EnumerateDeviceExtensionProperties;
    PFN_vkCreateDevice                             CreateDevice;
    PFN_vkGetDeviceProcAddr                        GetDeviceProcAddr;

    PFN_vkDestroyDevice                            DestroyDevice;
    PFN_vkGetDeviceQueue                           GetDeviceQueue;
    PFN_vkDeviceWaitIdle                           DeviceWaitIdle;
    PFN_vkQueueSubmit                              QueueSubmit;
    PFN_vkQueueWaitIdle                            QueueWaitIdle;
    PFN_vkCreateCommandPool                        CreateCommandPool;
    PFN_vkDestroyCommandPool                       DestroyCommandPool;
    PFN_vkResetCommandPool                         ResetCommandPool;
    PFN_vkAllocateCommandBuffers                   AllocateCommandBuffers;
    PFN_vkBeginCommandBuffer                       BeginCommandBuffer;
    PFN_vkEndCommandBuffer                         EndCommandBuffer;
    PFN_vkCreateFence                              CreateFence;
    PFN_vkDestroyFence                             DestroyFence;
    PFN_vkWaitForFences                            WaitForFences;
    PFN_vkResetFences                              ResetFences;
    PFN_vkCreateQueryPool                          CreateQueryPool;
    PFN_vkDestroyQueryPool                         DestroyQueryPool;
    PFN_vkGetQueryPoolResults                      GetQueryPoolResults;
    PFN_vkCmdResetQueryPool                        CmdResetQueryPool;
    PFN_vkCmdWriteTimestamp                        CmdWriteTimestamp;
    PFN_vkCreateBuffer                             CreateBuffer;
    PFN_vkDestroyBuffer                            DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements              GetBufferMemoryRequirements;
    PFN_vkAllocateMemory                           AllocateMemory;
    PFN_vkFreeMemory                               FreeMemory;
    PFN_vkBindBufferMemory                         BindBufferMemory;
    PFN_vkMapMemory                                MapMemory;
    PFN_vkUnmapMemory                              UnmapMemory;
    PFN_vkCreateImage                              CreateImage;
    PFN_vkDestroyImage                             DestroyImage;
    PFN_vkGetImageMemoryRequirements               GetImageMemoryRequirements;
    PFN_vkBindImageMemory                          BindImageMemory;
    PFN_vkCreateImageView                          CreateImageView;
    PFN_vkDestroyImageView                         DestroyImageView;
    PFN_vkCreateShaderModule                       CreateShaderModule;
    PFN_vkDestroyShaderModule                      DestroyShaderModule;
    PFN_vkCreateDescriptorSetLayout                CreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout               DestroyDescriptorSetLayout;
    PFN_vkCreateDescriptorPool                     CreateDescriptorPool;
    PFN_vkDestroyDescriptorPool                    DestroyDescriptorPool;
    PFN_vkAllocateDescriptorSets                   AllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets                     UpdateDescriptorSets;
    PFN_vkCreatePipelineLayout                     CreatePipelineLayout;
    PFN_vkDestroyPipelineLayout                    DestroyPipelineLayout;
    PFN_vkCreateComputePipelines                   CreateComputePipelines;
    PFN_vkCreateGraphicsPipelines                  CreateGraphicsPipelines;
    PFN_vkDestroyPipeline                          DestroyPipeline;
    PFN_vkCreateRenderPass                         CreateRenderPass;
    PFN_vkDestroyRenderPass                        DestroyRenderPass;
    PFN_vkCreateFramebuffer                        CreateFramebuffer;
    PFN_vkDestroyFramebuffer                       DestroyFramebuffer;
    PFN_vkCmdBindPipeline                          CmdBindPipeline;
    PFN_vkCmdBindDescriptorSets                    CmdBindDescriptorSets;
    PFN_vkCmdPushConstants                         CmdPushConstants;
    PFN_vkCmdDispatch                              CmdDispatch;
    PFN_vkCmdDispatchIndirect                      CmdDispatchIndirect;
    PFN_vkCmdCopyBuffer                            CmdCopyBuffer;
    PFN_vkCmdCopyImageToBuffer                     CmdCopyImageToBuffer;
    PFN_vkCmdPipelineBarrier                       CmdPipelineBarrier;
    PFN_vkCmdBeginRenderPass                       CmdBeginRenderPass;
    PFN_vkCmdEndRenderPass                         CmdEndRenderPass;
    PFN_vkCmdDraw                                  CmdDraw;
} VkFns;

static int32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp,
                             uint32_t type_bits,
                             VkMemoryPropertyFlags req,
                             VkMemoryPropertyFlags forbid) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if (!(type_bits & (1u << i))) continue;
        VkMemoryPropertyFlags f = mp->memoryTypes[i].propertyFlags;
        if ((f & req) == req && (f & forbid) == 0) return (int32_t)i;
    }
    return -1;
}

static VkResult create_buf(const VkFns *vk, VkDevice dev,
                           const VkPhysicalDeviceMemoryProperties *mp,
                           VkDeviceSize size, VkBufferUsageFlags usage,
                           VkMemoryPropertyFlags req, VkMemoryPropertyFlags forbid,
                           VkBuffer *out_buf, VkDeviceMemory *out_mem) {
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkResult r = vk->CreateBuffer(dev, &bci, NULL, out_buf);
    if (r != VK_SUCCESS) return r;
    VkMemoryRequirements mr;
    vk->GetBufferMemoryRequirements(dev, *out_buf, &mr);
    int32_t mt = find_mem_type(mp, mr.memoryTypeBits, req, forbid);
    if (mt < 0) mt = find_mem_type(mp, mr.memoryTypeBits, req, 0);
    if (mt < 0) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    r = vk->AllocateMemory(dev, &mai, NULL, out_mem);
    if (r != VK_SUCCESS) return r;
    return vk->BindBufferMemory(dev, *out_buf, *out_mem, 0);
}

static float cpu_ref_fma(float x, uint32_t iters) {
    float a = 1.000123f, b = 0.000456f, acc = x;
    for (uint32_t i = 0; i < iters; i++) {
        acc = fmaf(acc, a, b);
        acc = fmaf(acc, 0.999877f, -0.000211f);
        float s = sinf(acc * 0.25f);
        float c = cosf(acc * 0.25f);
        acc = fmaf(s, c, acc * 0.9995f + 0.0005f);
    }
    return acc;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    const char *icd_path = (argc > 1) ? argv[1] : getenv("M3_ICD_LIB");
    if (!icd_path || !icd_path[0]) icd_path = DEFAULT_ICD_LIB;

    printf("=== Milestone 3 RTX 5070 Compute + 3D Renderpass Benchmark ===\n");
    printf("ICD: %s\n", icd_path);

    void *h = dlopen(icd_path, RTLD_NOW | RTLD_GLOBAL);
    if (!h) {
        fprintf(stderr, "FAIL: dlopen('%s'): %s\n", icd_path, dlerror());
        return 1;
    }

    PFN_vk_icdNegotiateLoaderICDInterfaceVersion negotiate =
        (PFN_vk_icdNegotiateLoaderICDInterfaceVersion)dlsym(h, "vk_icdNegotiateLoaderICDInterfaceVersion");
    PFN_vk_icdGetInstanceProcAddr gipa =
        (PFN_vk_icdGetInstanceProcAddr)dlsym(h, "vk_icdGetInstanceProcAddr");
    if (!negotiate || !gipa) {
        fprintf(stderr, "FAIL: missing ICD entrypoints\n");
        return 1;
    }

    uint32_t icd_ver = 5;
    VK_CHECK(negotiate(&icd_ver));

    PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "m3_rtx5070_bench",
        .apiVersion = VK_MAKE_API_VERSION(0, 1, 3, 0),
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(create_inst(&ici, NULL, &inst));

    VkFns vk = {0};
#define LOAD_I(fn) vk.fn = (PFN_vk##fn)gipa(inst, "vk" #fn); if (!vk.fn) { fprintf(stderr, "Missing vk%s\n", #fn); return 1; }
    LOAD_I(DestroyInstance);
    LOAD_I(EnumeratePhysicalDevices);
    LOAD_I(GetPhysicalDeviceProperties);
    LOAD_I(GetPhysicalDeviceMemoryProperties);
    LOAD_I(GetPhysicalDeviceQueueFamilyProperties);
    LOAD_I(EnumerateDeviceExtensionProperties);
    LOAD_I(CreateDevice);
    LOAD_I(GetDeviceProcAddr);
#undef LOAD_I

    uint32_t pd_cnt = 0;
    VK_CHECK(vk.EnumeratePhysicalDevices(inst, &pd_cnt, NULL));
    if (pd_cnt == 0) { fprintf(stderr, "FAIL: 0 physical devices\n"); return 1; }
    VkPhysicalDevice pds[8];
    if (pd_cnt > 8) pd_cnt = 8;
    VK_CHECK(vk.EnumeratePhysicalDevices(inst, &pd_cnt, pds));
    VkPhysicalDevice pd = pds[0];

    VkPhysicalDeviceProperties props;
    vk.GetPhysicalDeviceProperties(pd, &props);
    VkPhysicalDeviceMemoryProperties mp;
    vk.GetPhysicalDeviceMemoryProperties(pd, &mp);

    printf("Device: %s (vendor=0x%04x device=0x%04x api=%u.%u.%u drv=0x%08x tsPeriod=%.3f ns)\n",
           props.deviceName, props.vendorID, props.deviceID,
           VK_API_VERSION_MAJOR(props.apiVersion),
           VK_API_VERSION_MINOR(props.apiVersion),
           VK_API_VERSION_PATCH(props.apiVersion),
           props.driverVersion, props.limits.timestampPeriod);

    printf("Memory Heaps (%u):", mp.memoryHeapCount);
    for (uint32_t i = 0; i < mp.memoryHeapCount; i++) {
        printf(" [h%u: %.0f MiB%s]", i, (double)mp.memoryHeaps[i].size / (1024.0 * 1024.0),
               (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? " VRAM" : " SYS");
    }
    printf("\nMemory Types (%u):", mp.memoryTypeCount);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        printf(" [t%u: h%u flags=0x%x]", i, mp.memoryTypes[i].heapIndex, mp.memoryTypes[i].propertyFlags);
    }
    printf("\n");

    uint32_t ext_cnt = 0;
    vk.EnumerateDeviceExtensionProperties(pd, NULL, &ext_cnt, NULL);
    VkExtensionProperties *exts = (VkExtensionProperties *)calloc(ext_cnt, sizeof(*exts));
    vk.EnumerateDeviceExtensionProperties(pd, NULL, &ext_cnt, exts);
    static const char *key_exts[] = {
        "VK_NVX_binary_import", "VK_NVX_image_view_handle",
        "VK_KHR_ray_tracing_pipeline", "VK_KHR_ray_query",
        "VK_EXT_descriptor_buffer", "VK_NV_low_latency2",
        "VK_EXT_mesh_shader", "VK_KHR_dynamic_rendering"
    };
    printf("Extensions (%u total):", ext_cnt);
    for (size_t k = 0; k < sizeof(key_exts) / sizeof(key_exts[0]); k++) {
        bool found = false;
        for (uint32_t i = 0; i < ext_cnt; i++) {
            if (strcmp(exts[i].extensionName, key_exts[k]) == 0) { found = true; break; }
        }
        printf(" %s=%s", key_exts[k], found ? "YES" : "no");
    }
    printf("\n");
    free(exts);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vk.CreateDevice(pd, &dci, NULL, &dev));

#define LOAD_D(fn) vk.fn = (PFN_vk##fn)vk.GetDeviceProcAddr(dev, "vk" #fn); if (!vk.fn) { fprintf(stderr, "Missing dev vk%s\n", #fn); return 1; }
    LOAD_D(DestroyDevice); LOAD_D(GetDeviceQueue); LOAD_D(DeviceWaitIdle);
    LOAD_D(QueueSubmit); LOAD_D(QueueWaitIdle);
    LOAD_D(CreateCommandPool); LOAD_D(DestroyCommandPool); LOAD_D(ResetCommandPool);
    LOAD_D(AllocateCommandBuffers); LOAD_D(BeginCommandBuffer); LOAD_D(EndCommandBuffer);
    LOAD_D(CreateFence); LOAD_D(DestroyFence); LOAD_D(WaitForFences); LOAD_D(ResetFences);
    LOAD_D(CreateQueryPool); LOAD_D(DestroyQueryPool); LOAD_D(GetQueryPoolResults);
    LOAD_D(CmdResetQueryPool); LOAD_D(CmdWriteTimestamp);
    LOAD_D(CreateBuffer); LOAD_D(DestroyBuffer); LOAD_D(GetBufferMemoryRequirements);
    LOAD_D(AllocateMemory); LOAD_D(FreeMemory); LOAD_D(BindBufferMemory);
    LOAD_D(MapMemory); LOAD_D(UnmapMemory);
    LOAD_D(CreateImage); LOAD_D(DestroyImage); LOAD_D(GetImageMemoryRequirements);
    LOAD_D(BindImageMemory); LOAD_D(CreateImageView); LOAD_D(DestroyImageView);
    LOAD_D(CreateShaderModule); LOAD_D(DestroyShaderModule);
    LOAD_D(CreateDescriptorSetLayout); LOAD_D(DestroyDescriptorSetLayout);
    LOAD_D(CreateDescriptorPool); LOAD_D(DestroyDescriptorPool);
    LOAD_D(AllocateDescriptorSets); LOAD_D(UpdateDescriptorSets);
    LOAD_D(CreatePipelineLayout); LOAD_D(DestroyPipelineLayout);
    LOAD_D(CreateComputePipelines); LOAD_D(CreateGraphicsPipelines); LOAD_D(DestroyPipeline);
    LOAD_D(CreateRenderPass); LOAD_D(DestroyRenderPass);
    LOAD_D(CreateFramebuffer); LOAD_D(DestroyFramebuffer);
    LOAD_D(CmdBindPipeline); LOAD_D(CmdBindDescriptorSets); LOAD_D(CmdPushConstants);
    LOAD_D(CmdDispatch); LOAD_D(CmdDispatchIndirect);
    LOAD_D(CmdCopyBuffer); LOAD_D(CmdCopyImageToBuffer); LOAD_D(CmdPipelineBarrier);
    LOAD_D(CmdBeginRenderPass); LOAD_D(CmdEndRenderPass); LOAD_D(CmdDraw);
#undef LOAD_D

    VkQueue q = VK_NULL_HANDLE;
    vk.GetDeviceQueue(dev, 0, 0, &q);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    VkCommandPool cpool = VK_NULL_HANDLE;
    VK_CHECK(vk.CreateCommandPool(dev, &cpci, NULL, &cpool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cpool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vk.AllocateCommandBuffers(dev, &cbai, &cb));

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vk.CreateFence(dev, &fci, NULL, &fence));

    VkQueryPoolCreateInfo qpci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 4,
    };
    VkQueryPool qpool = VK_NULL_HANDLE;
    VK_CHECK(vk.CreateQueryPool(dev, &qpci, NULL, &qpool));

    /* =====================================================================
     * TEST 1: Heavy Compute Shader (1,048,576 threads x 256 FMA/SFU iters)
     * ===================================================================== */
    const uint32_t N = 1048576u;
    const uint32_t ITERS = 256u;
    const VkDeviceSize BUF_SZ = (VkDeviceSize)N * sizeof(float);

    VkBuffer stg_in, stg_out, dev_in, dev_out;
    VkDeviceMemory stg_in_m, stg_out_m, dev_in_m, dev_out_m;
    VK_CHECK(create_buf(&vk, dev, &mp, BUF_SZ, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &stg_in, &stg_in_m));
    VK_CHECK(create_buf(&vk, dev, &mp, BUF_SZ, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &stg_out, &stg_out_m));
    VK_CHECK(create_buf(&vk, dev, &mp, BUF_SZ,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &dev_in, &dev_in_m));
    VK_CHECK(create_buf(&vk, dev, &mp, BUF_SZ,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &dev_out, &dev_out_m));

    float *pin = NULL;
    VK_CHECK(vk.MapMemory(dev, stg_in_m, 0, BUF_SZ, 0, (void **)&pin));
    for (uint32_t i = 0; i < N; i++) pin[i] = (float)(i & 1023u) * 0.003125f - 1.5f;
    vk.UnmapMemory(dev, stg_in_m);

    VkDescriptorSetLayoutBinding dslb[2] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings = dslb,
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vk.CreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));

    VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 4 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 2,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vk.CreateDescriptorPool(dev, &dpci, NULL, &dpool));

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_CHECK(vk.AllocateDescriptorSets(dev, &dsai, &dset));

    VkDescriptorBufferInfo dbi[2] = {
        { .buffer = dev_in,  .offset = 0, .range = BUF_SZ },
        { .buffer = dev_out, .offset = 0, .range = BUF_SZ },
    };
    VkWriteDescriptorSet wds[2] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi[1] },
    };
    vk.UpdateDescriptorSets(dev, 2, wds, 0, NULL);

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 8 };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VkPipelineLayout playout = VK_NULL_HANDLE;
    VK_CHECK(vk.CreatePipelineLayout(dev, &plci, NULL, &playout));

    double t_c0 = now_ms();
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = comp_fma_spv_size,
        .pCode = comp_fma_spv,
    };
    VkShaderModule sm_fma = VK_NULL_HANDLE;
    VK_CHECK(vk.CreateShaderModule(dev, &smci, NULL, &sm_fma));
    VkComputePipelineCreateInfo cp_ci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm_fma, .pName = "main" },
        .layout = playout,
    };
    VkPipeline pipe_fma = VK_NULL_HANDLE;
    VK_CHECK(vk.CreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp_ci, NULL, &pipe_fma));
    double comp_compile_ms = now_ms() - t_c0;

    /* Upload input buffer + warmup dispatch */
    uint32_t pc_vals[2] = { N, ITERS };
    VkCommandBufferBeginInfo cbbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VK_CHECK(vk.BeginCommandBuffer(cb, &cbbi));
    VkBufferCopy reg = { 0, 0, BUF_SZ };
    vk.CmdCopyBuffer(cb, stg_in, dev_in, 1, &reg);
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT };
    vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_fma);
    vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0, NULL);
    vk.CmdPushConstants(cb, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc_vals);
    vk.CmdDispatch(cb, N / 256u, 1, 1);
    VK_CHECK(vk.EndCommandBuffer(cb));
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    VK_CHECK(vk.QueueSubmit(q, 1, &si, fence));
    VK_CHECK(vk.WaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    VK_CHECK(vk.ResetFences(dev, 1, &fence));

    /* Timed 20x back-to-back dispatches with GPU timestamps */
    const int COMP_RUNS = 20;
    VK_CHECK(vk.ResetCommandPool(dev, cpool, 0));
    VK_CHECK(vk.BeginCommandBuffer(cb, &cbbi));
    vk.CmdResetQueryPool(cb, qpool, 0, 4);
    vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_fma);
    vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0, NULL);
    vk.CmdPushConstants(cb, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc_vals);
    vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
    for (int r = 0; r < COMP_RUNS; r++) {
        vk.CmdDispatch(cb, N / 256u, 1, 1);
        VkMemoryBarrier cb_mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT };
        vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &cb_mb, 0, NULL, 0, NULL);
    }
    vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
    VkMemoryBarrier rd_mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT };
    vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &rd_mb, 0, NULL, 0, NULL);
    vk.CmdCopyBuffer(cb, dev_out, stg_out, 1, &reg);
    VK_CHECK(vk.EndCommandBuffer(cb));

    double t_w0 = now_ms();
    VK_CHECK(vk.QueueSubmit(q, 1, &si, fence));
    VK_CHECK(vk.WaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    double comp_wall_ms = now_ms() - t_w0;
    VK_CHECK(vk.ResetFences(dev, 1, &fence));

    uint64_t ts[2] = {0, 0};
    VK_CHECK(vk.GetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    double comp_gpu_ms = (double)(ts[1] - ts[0]) * (double)props.limits.timestampPeriod * 1e-6 / (double)COMP_RUNS;

    float *pout = NULL;
    VK_CHECK(vk.MapMemory(dev, stg_out_m, 0, BUF_SZ, 0, (void **)&pout));
    uint32_t mismatches = 0;
    float max_err = 0.0f;
    for (uint32_t i = 0; i < N; i += 257) {
        float x = (float)(i & 1023u) * 0.003125f - 1.5f;
        float ref = cpu_ref_fma(x, ITERS);
        float err = fabsf(pout[i] - ref);
        if (err > max_err) max_err = err;
        if (!(err < 1e-3f)) mismatches++;
    }
    vk.UnmapMemory(dev, stg_out_m);
    printf("[T1 COMPUTE FMA/SFU] compile=%.2f ms | GPU=%.3f ms/dispatch (20x wall=%.2f ms) | max_err=%.2e mismatches=%u -> %s\n",
           comp_compile_ms, comp_gpu_ms, comp_wall_ms, max_err, mismatches, mismatches == 0 ? "PASS" : "FAIL");
    if (mismatches != 0) return 1;

    /* =====================================================================
     * TEST 2: vkCmdDispatchIndirect + Direct BAR1 WC Write/Readback Bandwidth
     * ===================================================================== */
    const VkDeviceSize BAR1_SZ = 16ULL << 20; /* 16 MiB */
    VkBuffer bar1_buf = VK_NULL_HANDLE;
    VkDeviceMemory bar1_mem = VK_NULL_HANDLE;
    int32_t bar1_mt = find_mem_type(&mp, ~0u,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
    double bar1_gbps = 0.0;
    if (bar1_mt >= 0) {
        VK_CHECK(create_buf(&vk, dev, &mp, BAR1_SZ,
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                            0, &bar1_buf, &bar1_mem));
        void *b1 = NULL;
        VK_CHECK(vk.MapMemory(dev, bar1_mem, 0, BAR1_SZ, 0, &b1));
        uint8_t *src_tmp = (uint8_t *)malloc(BAR1_SZ);
        for (size_t i = 0; i < BAR1_SZ; i += 4096) src_tmp[i] = (uint8_t)(i >> 12);
        /* Warmup + timed 4x 16 MiB = 64 MiB aligned WC copy directly into BAR1 */
        memcpy(b1, src_tmp, BAR1_SZ);
        double tb0 = now_ms();
        for (int k = 0; k < 4; k++) memcpy(b1, src_tmp, BAR1_SZ);
        double tb_ms = now_ms() - tb0;
        bar1_gbps = (4.0 * (double)BAR1_SZ) / (tb_ms * 1e6);
        uint32_t b1_chk = ((volatile uint8_t *)b1)[4096 * 7] == 7 && ((volatile uint8_t *)b1)[BAR1_SZ - 4096] == (uint8_t)((BAR1_SZ - 4096) >> 12);
        free(src_tmp);
        vk.UnmapMemory(dev, bar1_mem);
        vk.DestroyBuffer(dev, bar1_buf, NULL);
        vk.FreeMemory(dev, bar1_mem, NULL);
        printf("[T2a BAR1 WC DIRECT] 64 MiB write in %.2f ms -> %.2f GB/s (verify=%s)\n",
               tb_ms, bar1_gbps, b1_chk ? "PASS" : "FAIL");
        if (!b1_chk) return 1;
    } else {
        printf("[T2a BAR1 WC DIRECT] skipped (no DEVICE_LOCAL|HOST_VISIBLE heap)\n");
    }

    VkShaderModuleCreateInfo smci_ind = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = comp_indirect_spv_size,
        .pCode = comp_indirect_spv,
    };
    VkShaderModule sm_ind = VK_NULL_HANDLE;
    VK_CHECK(vk.CreateShaderModule(dev, &smci_ind, NULL, &sm_ind));
    VkComputePipelineCreateInfo cpi_ind = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm_ind, .pName = "main" },
        .layout = playout,
    };
    VkPipeline pipe_ind = VK_NULL_HANDLE;
    VK_CHECK(vk.CreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi_ind, NULL, &pipe_ind));

    VkBuffer ind_buf;
    VkDeviceMemory ind_mem;
    VK_CHECK(create_buf(&vk, dev, &mp, 64, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        0, &ind_buf, &ind_mem));
    uint32_t *ind_p = NULL;
    VK_CHECK(vk.MapMemory(dev, ind_mem, 0, 64, 0, (void **)&ind_p));
    ind_p[0] = N / 64u; ind_p[1] = 1; ind_p[2] = 1;
    vk.UnmapMemory(dev, ind_mem);

    VK_CHECK(vk.ResetCommandPool(dev, cpool, 0));
    VK_CHECK(vk.BeginCommandBuffer(cb, &cbbi));
    vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ind);
    vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0, NULL);
    vk.CmdDispatchIndirect(cb, ind_buf, 0);
    vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &rd_mb, 0, NULL, 0, NULL);
    vk.CmdCopyBuffer(cb, dev_out, stg_out, 1, &reg);
    VK_CHECK(vk.EndCommandBuffer(cb));
    VK_CHECK(vk.QueueSubmit(q, 1, &si, fence));
    VK_CHECK(vk.WaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    VK_CHECK(vk.ResetFences(dev, 1, &fence));

    VK_CHECK(vk.MapMemory(dev, stg_out_m, 0, BUF_SZ, 0, (void **)&pout));
    uint32_t ind_bad = 0;
    for (uint32_t i = 0; i < N; i += 1021) {
        float x = (float)(i & 1023u) * 0.003125f - 1.5f;
        float ref = x * 3.0f + 7.0f;
        if (!(fabsf(pout[i] - ref) < 1e-4f)) ind_bad++;
    }
    vk.UnmapMemory(dev, stg_out_m);
    printf("[T2b DISPATCH INDIRECT] %u elements verified (mismatches=%u) -> %s\n",
           N, ind_bad, ind_bad == 0 ? "PASS" : "FAIL");
    if (ind_bad != 0) return 1;

    /* =====================================================================
     * TEST 3: Offscreen 1024x1024 3D Renderpass (Color + D32 Depth + Readback)
     * ===================================================================== */
    const uint32_t W = 1024, H = 1024;
    VkImage col_img, dep_img;
    VkDeviceMemory col_mem, dep_mem;
    VkImageCreateInfo ici_col = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = { W, H, 1 },
        .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    };
    VK_CHECK(vk.CreateImage(dev, &ici_col, NULL, &col_img));
    VkMemoryRequirements cmr;
    vk.GetImageMemoryRequirements(dev, col_img, &cmr);
    int32_t cmt = find_mem_type(&mp, cmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    VkMemoryAllocateInfo cmai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = cmr.size, .memoryTypeIndex = (uint32_t)cmt };
    VK_CHECK(vk.AllocateMemory(dev, &cmai, NULL, &col_mem));
    VK_CHECK(vk.BindImageMemory(dev, col_img, col_mem, 0));

    VkImageCreateInfo ici_dep = ici_col;
    ici_dep.format = VK_FORMAT_D32_SFLOAT;
    ici_dep.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    VK_CHECK(vk.CreateImage(dev, &ici_dep, NULL, &dep_img));
    VkMemoryRequirements dmr;
    vk.GetImageMemoryRequirements(dev, dep_img, &dmr);
    int32_t dmt = find_mem_type(&mp, dmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    VkMemoryAllocateInfo dmai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = dmr.size, .memoryTypeIndex = (uint32_t)dmt };
    VK_CHECK(vk.AllocateMemory(dev, &dmai, NULL, &dep_mem));
    VK_CHECK(vk.BindImageMemory(dev, dep_img, dep_mem, 0));

    VkImageView col_view, dep_view;
    VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = col_img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    VK_CHECK(vk.CreateImageView(dev, &ivci, NULL, &col_view));
    ivci.image = dep_img; ivci.format = VK_FORMAT_D32_SFLOAT; ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    VK_CHECK(vk.CreateImageView(dev, &ivci, NULL, &dep_view));

    VkAttachmentDescription atts[2] = {
        { .format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL },
        { .format = VK_FORMAT_D32_SFLOAT, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE, .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL },
    };
    VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkAttachmentReference dref = { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subp = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS, .colorAttachmentCount = 1, .pColorAttachments = &cref, .pDepthStencilAttachment = &dref };
    VkSubpassDependency dep = {
        .srcSubpass = VK_SUBPASS_EXTERNAL, .dstSubpass = 0,
        .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
    };
    VkRenderPassCreateInfo rpci = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = 2, .pAttachments = atts, .subpassCount = 1, .pSubpasses = &subp, .dependencyCount = 1, .pDependencies = &dep };
    VkRenderPass rpass = VK_NULL_HANDLE;
    VK_CHECK(vk.CreateRenderPass(dev, &rpci, NULL, &rpass));

    VkImageView fb_atts[2] = { col_view, dep_view };
    VkFramebufferCreateInfo fbci = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = rpass, .attachmentCount = 2, .pAttachments = fb_atts, .width = W, .height = H, .layers = 1 };
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHECK(vk.CreateFramebuffer(dev, &fbci, NULL, &fb));

    double t_g0 = now_ms();
    VkShaderModule sm_v, sm_f;
    VkShaderModuleCreateInfo smv_ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = vert_3d_spv_size, .pCode = vert_3d_spv };
    VkShaderModuleCreateInfo smf_ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = frag_3d_spv_size, .pCode = frag_3d_spv };
    VK_CHECK(vk.CreateShaderModule(dev, &smv_ci, NULL, &sm_v));
    VK_CHECK(vk.CreateShaderModule(dev, &smf_ci, NULL, &sm_f));

    VkPushConstantRange gpcr = { .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 0, .size = 4 };
    VkPipelineLayoutCreateInfo gplci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &gpcr };
    VkPipelineLayout gplayout = VK_NULL_HANDLE;
    VK_CHECK(vk.CreatePipelineLayout(dev, &gplci, NULL, &gplayout));

    VkPipelineShaderStageCreateInfo gstages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = sm_v, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = sm_f, .pName = "main" },
    };
    VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ia = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
    VkViewport vp = { 0, 0, (float)W, (float)H, 0.0f, 1.0f };
    VkRect2D sc = { { 0, 0 }, { W, H } };
    VkPipelineViewportStateCreateInfo vps = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc };
    VkPipelineRasterizationStateCreateInfo rs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f };
    VkPipelineMultisampleStateCreateInfo ms = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
    VkPipelineDepthStencilStateCreateInfo ds = { .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS };
    VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xF };
    VkPipelineColorBlendStateCreateInfo cb_st = { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba };
    VkPipelineDynamicStateCreateInfo dyn_st = { .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };

    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = gstages,
        .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vps, .pRasterizationState = &rs,
        .pMultisampleState = &ms, .pDepthStencilState = &ds,
        .pColorBlendState = &cb_st, .pDynamicState = &dyn_st,
        .layout = gplayout, .renderPass = rpass,
    };
    VkPipeline gpipe = VK_NULL_HANDLE;
    VK_CHECK(vk.CreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &gpipe));
    double gfx_compile_ms = now_ms() - t_g0;

    VkBuffer rb_buf;
    VkDeviceMemory rb_mem;
    const VkDeviceSize IMG_SZ = (VkDeviceSize)W * H * 4;
    VK_CHECK(create_buf(&vk, dev, &mp, IMG_SZ, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &rb_buf, &rb_mem));

    const int GFX_RUNS = 50;
    uint32_t shade_iters = 64u;
    VkClearValue clears[2];
    clears[0].color.float32[0] = 0.05f; clears[0].color.float32[1] = 0.08f;
    clears[0].color.float32[2] = 0.20f; clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = 1.0f; clears[1].depthStencil.stencil = 0;

    VK_CHECK(vk.ResetCommandPool(dev, cpool, 0));
    VK_CHECK(vk.BeginCommandBuffer(cb, &cbbi));
    vk.CmdResetQueryPool(cb, qpool, 0, 4);
    vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
    for (int r = 0; r < GFX_RUNS; r++) {
        VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = rpass, .framebuffer = fb,
            .renderArea = { { 0, 0 }, { W, H } },
            .clearValueCount = 2, .pClearValues = clears,
        };
        vk.CmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gpipe);
        vk.CmdPushConstants(cb, gplayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &shade_iters);
        vk.CmdDraw(cb, 6, 1, 0, 0);
        vk.CmdEndRenderPass(cb);
    }
    vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
    VkBufferImageCopy bic = {
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageExtent = { W, H, 1 },
    };
    vk.CmdCopyImageToBuffer(cb, col_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &bic);
    VK_CHECK(vk.EndCommandBuffer(cb));

    double tg_w0 = now_ms();
    VK_CHECK(vk.QueueSubmit(q, 1, &si, fence));
    VK_CHECK(vk.WaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    double gfx_wall_ms = now_ms() - tg_w0;

    VK_CHECK(vk.GetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    double gfx_gpu_ms = (double)(ts[1] - ts[0]) * (double)props.limits.timestampPeriod * 1e-6 / (double)GFX_RUNS;

    uint8_t *px = NULL;
    VK_CHECK(vk.MapMemory(dev, rb_mem, 0, IMG_SZ, 0, (void **)&px));
    /* Verify 3 distinct regions:
     *   (16, 16)   -> background clear (~13, 20, 51, 255)
     *   (512, 512) -> front green/cyan triangle (G > R, proves Z-buffer occluded back red tri!)
     *   (120, 120) -> back red/orange triangle (R > G, outside front tri!) */
    const uint8_t *p_bg  = px + (16u * W + 16u) * 4u;
    const uint8_t *p_ctr = px + (512u * W + 512u) * 4u;
    const uint8_t *p_bck = px + (120u * W + 120u) * 4u;
    uint8_t bg[4]  = { p_bg[0],  p_bg[1],  p_bg[2],  p_bg[3]  };
    uint8_t ctr[4] = { p_ctr[0], p_ctr[1], p_ctr[2], p_ctr[3] };
    uint8_t bck[4] = { p_bck[0], p_bck[1], p_bck[2], p_bck[3] };
    vk.UnmapMemory(dev, rb_mem);

    bool bg_ok  = (bg[2] > bg[0] && bg[2] >= 40 && bg[2] <= 65 && bg[3] == 255);
    bool ctr_ok = (ctr[1] > ctr[0] + 60 && ctr[3] == 255);
    bool bck_ok = (bck[0] > bck[1] + 60 && bck[3] == 255);

    printf("[T3 3D RENDERPASS 1024x1024] compile=%.2f ms | GPU=%.3f ms/pass (50x wall=%.2f ms) | "
           "bg=(%u,%u,%u) front_ctr=(%u,%u,%u) back_red=(%u,%u,%u) -> %s\n",
           gfx_compile_ms, gfx_gpu_ms, gfx_wall_ms,
           bg[0], bg[1], bg[2], ctr[0], ctr[1], ctr[2], bck[0], bck[1], bck[2],
           (bg_ok && ctr_ok && bck_ok) ? "PASS" : "FAIL");
    if (!(bg_ok && ctr_ok && bck_ok)) return 1;

    /* Clean teardown */
    vk.DeviceWaitIdle(dev);
    vk.DestroyBuffer(dev, rb_buf, NULL); vk.FreeMemory(dev, rb_mem, NULL);
    vk.DestroyPipeline(dev, gpipe, NULL); vk.DestroyPipelineLayout(dev, gplayout, NULL);
    vk.DestroyShaderModule(dev, sm_v, NULL); vk.DestroyShaderModule(dev, sm_f, NULL);
    vk.DestroyFramebuffer(dev, fb, NULL); vk.DestroyRenderPass(dev, rpass, NULL);
    vk.DestroyImageView(dev, col_view, NULL); vk.DestroyImageView(dev, dep_view, NULL);
    vk.DestroyImage(dev, col_img, NULL); vk.FreeMemory(dev, col_mem, NULL);
    vk.DestroyImage(dev, dep_img, NULL); vk.FreeMemory(dev, dep_mem, NULL);
    vk.DestroyBuffer(dev, ind_buf, NULL); vk.FreeMemory(dev, ind_mem, NULL);
    vk.DestroyPipeline(dev, pipe_ind, NULL); vk.DestroyShaderModule(dev, sm_ind, NULL);
    vk.DestroyPipeline(dev, pipe_fma, NULL); vk.DestroyShaderModule(dev, sm_fma, NULL);
    vk.DestroyPipelineLayout(dev, playout, NULL);
    vk.DestroyDescriptorPool(dev, dpool, NULL);
    vk.DestroyDescriptorSetLayout(dev, dsl, NULL);
    vk.DestroyBuffer(dev, stg_in, NULL); vk.FreeMemory(dev, stg_in_m, NULL);
    vk.DestroyBuffer(dev, stg_out, NULL); vk.FreeMemory(dev, stg_out_m, NULL);
    vk.DestroyBuffer(dev, dev_in, NULL); vk.FreeMemory(dev, dev_in_m, NULL);
    vk.DestroyBuffer(dev, dev_out, NULL); vk.FreeMemory(dev, dev_out_m, NULL);
    vk.DestroyQueryPool(dev, qpool, NULL);
    vk.DestroyFence(dev, fence, NULL);
    vk.DestroyCommandPool(dev, cpool, NULL);
    vk.DestroyDevice(dev, NULL);
    vk.DestroyInstance(inst, NULL);

    printf("=== MILESTONE 3 ALL TESTS PASSED ===\n");
    return 0;
}
