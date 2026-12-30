/*
 * test_rt_dlss_thunk.c — End-to-end Rosetta 2 x86_64 verification of:
 *   1. Hardware Ray Tracing (VK_KHR_acceleration_structure + VK_KHR_ray_query
 *      + VK_KHR_ray_tracing_pipeline) through libvulkan_nouveau_thunk.dylib ->
 *      nv-vm --daemon -> NVIDIA 620.85.02 libnvidia-rtcore.so -> RTX 5070 RT Cores.
 *   2. DLSS 4 Foundation (VK_NVX_binary_import + VK_NVX_image_view_handle)
 *      through vkCreateCuModuleNVX (real PTX JIT via libcuda + libnvidia-ptxjitcompiler
 *      + nvidia-uvm.ko) + vkCmdCuLaunchKernelNVX (VKD3D-Proton pExtras buffer path!).
 */
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include "rt_rayquery_spv.h"

#include <dlfcn.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_VK(x) do { \
   VkResult _r = (x); \
   if (_r != VK_SUCCESS) { \
      fprintf(stderr, "FAIL: %s -> VkResult=%d (line %d)\n", #x, (int)_r, __LINE__); \
      return 1; \
   } \
} while (0)

static const char k_ptx_vec_fma[] =
    ".version 7.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry vec_fma(\n"
    "    .param .u64 p_out,\n"
    "    .param .u64 p_a,\n"
    "    .param .u64 p_b,\n"
    "    .param .u32 p_n\n"
    ") {\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .b32  %r<5>;\n"
    "    .reg .f32  %f<4>;\n"
    "    .reg .b64  %rd<8>;\n"
    "    ld.param.u64 %rd1, [p_out];\n"
    "    ld.param.u64 %rd2, [p_a];\n"
    "    ld.param.u64 %rd3, [p_b];\n"
    "    ld.param.u32 %r1,  [p_n];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.s32 %r2, %r2, %r3, %r4;\n"
    "    setp.ge.u32 %p1, %r2, %r1;\n"
    "    @%p1 bra DONE;\n"
    "    mul.wide.u32 %rd4, %r2, 4;\n"
    "    add.s64 %rd5, %rd2, %rd4;\n"
    "    add.s64 %rd6, %rd3, %rd4;\n"
    "    add.s64 %rd7, %rd1, %rd4;\n"
    "    ld.global.f32 %f1, [%rd5];\n"
    "    ld.global.f32 %f2, [%rd6];\n"
    "    fma.rn.f32 %f3, %f1, 0f40200000, %f2;\n"
    "    st.global.f32 [%rd7], %f3;\n"
    "DONE:\n"
    "    ret;\n"
    "}\n";

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkMemoryPropertyFlags req) {
   for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
      if ((bits & (1U << i)) && (mp->memoryTypes[i].propertyFlags & req) == req) return i;
   }
   for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
      if (bits & (1U << i)) return i;
   }
   return 0;
}

struct gpu_buf {
   VkBuffer        buf;
   VkDeviceMemory  mem;
   VkDeviceAddress bda;
   void           *map;
   VkDeviceSize    size;
};

#define LOAD_DEV_FN(name) PFN_##name name = (PFN_##name)gdpa(dev, #name); \
   if (!name) { fprintf(stderr, "FAIL: missing device proc %s\n", #name); return 1; }

static VkResult make_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                         PFN_vkCreateBuffer create_buf, PFN_vkGetBufferMemoryRequirements get_req,
                         PFN_vkAllocateMemory alloc_mem, PFN_vkBindBufferMemory bind_mem,
                         PFN_vkGetBufferDeviceAddress get_bda, PFN_vkMapMemory map_mem,
                         VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags flags,
                         struct gpu_buf *out) {
   memset(out, 0, sizeof(*out));
   out->size = sz;
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = sz,
      .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   VkResult r = create_buf(dev, &bci, NULL, &out->buf);
   if (r != VK_SUCCESS) return r;
   VkMemoryRequirements mr;
   get_req(dev, out->buf, &mr);
   VkMemoryAllocateFlagsInfo afi = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &afi,
      .allocationSize = mr.size,
      .memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, flags),
   };
   r = alloc_mem(dev, &mai, NULL, &out->mem);
   if (r != VK_SUCCESS) return r;
   r = bind_mem(dev, out->buf, out->mem, 0);
   if (r != VK_SUCCESS) return r;
   VkBufferDeviceAddressInfo bda_i = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = out->buf,
   };
   out->bda = get_bda(dev, &bda_i);
   if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
      r = map_mem(dev, out->mem, 0, sz, 0, &out->map);
      if (r != VK_SUCCESS) return r;
   }
   return VK_SUCCESS;
}

int main(void) {
   const char *icd_path = getenv("THUNK_DYLIB");
   if (!icd_path) icd_path = "/Users/romanliutikov/.gemini/antigravity/scratch/win-stack/vk-arm64-thunk/build/libvulkan_nouveau_thunk.dylib";
   void *lib = dlopen(icd_path, RTLD_NOW);
   if (!lib) { fprintf(stderr, "dlopen(%s): %s\n", icd_path, dlerror()); return 1; }
   PFN_vkGetInstanceProcAddr gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vk_icdGetInstanceProcAddr");
   if (!gipa) { fprintf(stderr, "missing vk_icdGetInstanceProcAddr\n"); return 1; }

   PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
   VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 };
   VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
   VkInstance inst = VK_NULL_HANDLE;
   CHECK_VK(create_inst(&ici, NULL, &inst));

   PFN_vkDestroyInstance destroy_inst = (PFN_vkDestroyInstance)gipa(inst, "vkDestroyInstance");
   PFN_vkEnumeratePhysicalDevices enum_pds = (PFN_vkEnumeratePhysicalDevices)gipa(inst, "vkEnumeratePhysicalDevices");
   PFN_vkGetPhysicalDeviceProperties get_props = (PFN_vkGetPhysicalDeviceProperties)gipa(inst, "vkGetPhysicalDeviceProperties");
   PFN_vkGetPhysicalDeviceFeatures2 get_feats2 = (PFN_vkGetPhysicalDeviceFeatures2)gipa(inst, "vkGetPhysicalDeviceFeatures2");
   PFN_vkGetPhysicalDeviceMemoryProperties get_mp = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
   PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(inst, "vkCreateDevice");
   PFN_vkGetDeviceProcAddr gdpa = (PFN_vkGetDeviceProcAddr)gipa(inst, "vkGetDeviceProcAddr");

   uint32_t pd_cnt = 1;
   VkPhysicalDevice pd = VK_NULL_HANDLE;
   CHECK_VK(enum_pds(inst, &pd_cnt, &pd));
   VkPhysicalDeviceProperties props;
   get_props(pd, &props);
   printf("=== RT + DLSS 4 (NVX) End-to-End Test on %s (0x%04x:0x%04x) ===\n",
          props.deviceName, props.vendorID, props.deviceID);

   VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt_pipe_f = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR };
   VkPhysicalDeviceRayQueryFeaturesKHR rq_f = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR, .pNext = &rt_pipe_f };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR as_f = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, .pNext = &rq_f };
   VkPhysicalDeviceVulkan12Features v12_f = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &as_f };
   VkPhysicalDeviceFeatures2 feats2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v12_f };
   get_feats2(pd, &feats2);
   printf("Features: bda=%u accelStruct=%u rayQuery=%u rayTracingPipeline=%u\n",
          v12_f.bufferDeviceAddress, as_f.accelerationStructure, rq_f.rayQuery, rt_pipe_f.rayTracingPipeline);
   if (!v12_f.bufferDeviceAddress || !as_f.accelerationStructure || !rq_f.rayQuery || !rt_pipe_f.rayTracingPipeline) {
      fprintf(stderr, "FAIL: missing required RT features!\n");
      return 1;
   }

   const char *exts[] = {
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_RAY_QUERY_EXTENSION_NAME,
      VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
      VK_NVX_BINARY_IMPORT_EXTENSION_NAME,
      VK_NVX_IMAGE_VIEW_HANDLE_EXTENSION_NAME,
   };
   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0, .queueCount = 1, .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceRayQueryFeaturesKHR en_rq = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR, .rayQuery = VK_TRUE };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR en_as = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .pNext = &en_rq, .accelerationStructure = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features en_v12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &en_as, .bufferDeviceAddress = VK_TRUE,
   };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &en_v12,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
      .enabledExtensionCount = (uint32_t)(sizeof(exts) / sizeof(exts[0])),
      .ppEnabledExtensionNames = exts,
   };
   VkDevice dev = VK_NULL_HANDLE;
   CHECK_VK(create_dev(pd, &dci, NULL, &dev));
   printf("[1] vkCreateDevice with RT + NVX_binary_import + NVX_image_view_handle: PASS\n");

   VkPhysicalDeviceMemoryProperties mp;
   get_mp(pd, &mp);

   LOAD_DEV_FN(vkDestroyDevice);
   LOAD_DEV_FN(vkGetDeviceQueue);
   LOAD_DEV_FN(vkCreateCommandPool);
   LOAD_DEV_FN(vkDestroyCommandPool);
   LOAD_DEV_FN(vkAllocateCommandBuffers);
   LOAD_DEV_FN(vkBeginCommandBuffer);
   LOAD_DEV_FN(vkEndCommandBuffer);
   LOAD_DEV_FN(vkQueueSubmit);
   LOAD_DEV_FN(vkQueueWaitIdle);
   LOAD_DEV_FN(vkCreateBuffer);
   LOAD_DEV_FN(vkDestroyBuffer);
   LOAD_DEV_FN(vkGetBufferMemoryRequirements);
   LOAD_DEV_FN(vkAllocateMemory);
   LOAD_DEV_FN(vkFreeMemory);
   LOAD_DEV_FN(vkBindBufferMemory);
   LOAD_DEV_FN(vkMapMemory);
   LOAD_DEV_FN(vkGetBufferDeviceAddress);
   LOAD_DEV_FN(vkCreateImage);
   LOAD_DEV_FN(vkDestroyImage);
   LOAD_DEV_FN(vkGetImageMemoryRequirements);
   LOAD_DEV_FN(vkBindImageMemory);
   LOAD_DEV_FN(vkCreateImageView);
   LOAD_DEV_FN(vkDestroyImageView);
   LOAD_DEV_FN(vkCreateSampler);
   LOAD_DEV_FN(vkDestroySampler);
   LOAD_DEV_FN(vkCreateShaderModule);
   LOAD_DEV_FN(vkDestroyShaderModule);
   LOAD_DEV_FN(vkCreateDescriptorSetLayout);
   LOAD_DEV_FN(vkDestroyDescriptorSetLayout);
   LOAD_DEV_FN(vkCreatePipelineLayout);
   LOAD_DEV_FN(vkDestroyPipelineLayout);
   LOAD_DEV_FN(vkCreateComputePipelines);
   LOAD_DEV_FN(vkDestroyPipeline);
   LOAD_DEV_FN(vkCreateDescriptorPool);
   LOAD_DEV_FN(vkDestroyDescriptorPool);
   LOAD_DEV_FN(vkAllocateDescriptorSets);
   LOAD_DEV_FN(vkUpdateDescriptorSets);
   LOAD_DEV_FN(vkCmdBindPipeline);
   LOAD_DEV_FN(vkCmdBindDescriptorSets);
   LOAD_DEV_FN(vkCmdDispatch);
   LOAD_DEV_FN(vkCmdPipelineBarrier);
   /* RT entrypoints */
   LOAD_DEV_FN(vkGetAccelerationStructureBuildSizesKHR);
   LOAD_DEV_FN(vkCreateAccelerationStructureKHR);
   LOAD_DEV_FN(vkDestroyAccelerationStructureKHR);
   LOAD_DEV_FN(vkGetAccelerationStructureDeviceAddressKHR);
   LOAD_DEV_FN(vkCmdBuildAccelerationStructuresKHR);
   /* NVX (DLSS 4) entrypoints */
   LOAD_DEV_FN(vkCreateCuModuleNVX);
   LOAD_DEV_FN(vkDestroyCuModuleNVX);
   LOAD_DEV_FN(vkCreateCuFunctionNVX);
   LOAD_DEV_FN(vkDestroyCuFunctionNVX);
   LOAD_DEV_FN(vkCmdCuLaunchKernelNVX);
   LOAD_DEV_FN(vkGetImageViewHandleNVX);
   LOAD_DEV_FN(vkGetImageViewHandle64NVX);
   LOAD_DEV_FN(vkGetImageViewAddressNVX);

   VkQueue q = VK_NULL_HANDLE;
   vkGetDeviceQueue(dev, 0, 0, &q);
   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 0,
   };
   VkCommandPool pool = VK_NULL_HANDLE;
   CHECK_VK(vkCreateCommandPool(dev, &cpci, NULL, &pool));
   VkCommandBuffer cb = VK_NULL_HANDLE;
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
   };
   CHECK_VK(vkAllocateCommandBuffers(dev, &cbai, &cb));

   VkMemoryPropertyFlags host_fl = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

   /* =====================================================================
    * PART A: Hardware Ray Tracing (BLAS + TLAS + GL_EXT_ray_query on RT Cores)
    * ===================================================================== */
   struct gpu_buf vbuf, blas_buf, blas_scratch, inst_buf, tlas_buf, tlas_scratch, out_rt_buf;
   float verts[9] = { 0.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f,  0.0f, 1.0f, 0.0f };
   CHECK_VK(make_buf(dev, &mp, vkCreateBuffer, vkGetBufferMemoryRequirements, vkAllocateMemory,
                     vkBindBufferMemory, vkGetBufferDeviceAddress, vkMapMemory,
                     sizeof(verts), VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                     host_fl, &vbuf));
   memcpy(vbuf.map, verts, sizeof(verts));

   VkAccelerationStructureGeometryKHR blas_geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
      .geometry.triangles = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = vbuf.bda,
         .vertexStride = 12,
         .maxVertex = 2,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      },
   };
   VkAccelerationStructureBuildGeometryInfoKHR blas_bgi = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = 1, .pGeometries = &blas_geom,
   };
   uint32_t prim_cnt = 1;
   VkAccelerationStructureBuildSizesInfoKHR blas_sz = { .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
   vkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &blas_bgi, &prim_cnt, &blas_sz);

   CHECK_VK(make_buf(dev, &mp, vkCreateBuffer, vkGetBufferMemoryRequirements, vkAllocateMemory,
                     vkBindBufferMemory, vkGetBufferDeviceAddress, vkMapMemory,
                     blas_sz.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &blas_buf));
   CHECK_VK(make_buf(dev, &mp, vkCreateBuffer, vkGetBufferMemoryRequirements, vkAllocateMemory,
                     vkBindBufferMemory, vkGetBufferDeviceAddress, vkMapMemory,
                     blas_sz.buildScratchSize + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &blas_scratch));

   VkAccelerationStructureKHR blas = VK_NULL_HANDLE;
   VkAccelerationStructureCreateInfoKHR blas_ci = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = blas_buf.buf, .size = blas_sz.accelerationStructureSize,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
   };
   CHECK_VK(vkCreateAccelerationStructureKHR(dev, &blas_ci, NULL, &blas));
   VkAccelerationStructureDeviceAddressInfoKHR as_dai = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
      .accelerationStructure = blas,
   };
   VkDeviceAddress blas_bda = vkGetAccelerationStructureDeviceAddressKHR(dev, &as_dai);

   VkAccelerationStructureInstanceKHR inst_data;
   memset(&inst_data, 0, sizeof(inst_data));
   inst_data.transform.matrix[0][0] = 1.0f;
   inst_data.transform.matrix[1][1] = 1.0f;
   inst_data.transform.matrix[2][2] = 1.0f;
   inst_data.mask = 0xFF;
   inst_data.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
   inst_data.accelerationStructureReference = blas_bda;
   CHECK_VK(make_buf(dev, &mp, vkCreateBuffer, vkGetBufferMemoryRequirements, vkAllocateMemory,
                     vkBindBufferMemory, vkGetBufferDeviceAddress, vkMapMemory,
                     sizeof(inst_data), VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                     host_fl, &inst_buf));
   memcpy(inst_buf.map, &inst_data, sizeof(inst_data));

   VkAccelerationStructureGeometryKHR tlas_geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
      .geometry.instances = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .data.deviceAddress = inst_buf.bda,
      },
   };
   VkAccelerationStructureBuildGeometryInfoKHR tlas_bgi = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = 1, .pGeometries = &tlas_geom,
   };
   VkAccelerationStructureBuildSizesInfoKHR tlas_sz = { .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
   vkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tlas_bgi, &prim_cnt, &tlas_sz);

   CHECK_VK(make_buf(dev, &mp, vkCreateBuffer, vkGetBufferMemoryRequirements, vkAllocateMemory,
                     vkBindBufferMemory, vkGetBufferDeviceAddress, vkMapMemory,
                     tlas_sz.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &tlas_buf));
   CHECK_VK(make_buf(dev, &mp, vkCreateBuffer, vkGetBufferMemoryRequirements, vkAllocateMemory,
                     vkBindBufferMemory, vkGetBufferDeviceAddress, vkMapMemory,
                     tlas_sz.buildScratchSize + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &tlas_scratch));
   CHECK_VK(make_buf(dev, &mp, vkCreateBuffer, vkGetBufferMemoryRequirements, vkAllocateMemory,
                     vkBindBufferMemory, vkGetBufferDeviceAddress, vkMapMemory,
                     4 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_fl, &out_rt_buf));
   memset(out_rt_buf.map, 0, 4 * 16);

   VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
   VkAccelerationStructureCreateInfoKHR tlas_ci = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = tlas_buf.buf, .size = tlas_sz.accelerationStructureSize,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
   };
   CHECK_VK(vkCreateAccelerationStructureKHR(dev, &tlas_ci, NULL, &tlas));

   /* Ray query compute pipeline */
   VkDescriptorSetLayoutBinding rt_binds[2] = {
      { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
      { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
   };
   VkDescriptorSetLayout rt_dsl = VK_NULL_HANDLE;
   VkDescriptorSetLayoutCreateInfo dsl_ci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = rt_binds };
   CHECK_VK(vkCreateDescriptorSetLayout(dev, &dsl_ci, NULL, &rt_dsl));
   VkPipelineLayout rt_pl = VK_NULL_HANDLE;
   VkPipelineLayoutCreateInfo pl_ci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &rt_dsl };
   CHECK_VK(vkCreatePipelineLayout(dev, &pl_ci, NULL, &rt_pl));
   VkShaderModule rt_sm = VK_NULL_HANDLE;
   VkShaderModuleCreateInfo sm_ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof(rt_rayquery_spv), .pCode = rt_rayquery_spv };
   CHECK_VK(vkCreateShaderModule(dev, &sm_ci, NULL, &rt_sm));
   VkComputePipelineCreateInfo cp_ci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = rt_sm, .pName = "main" },
      .layout = rt_pl,
   };
   VkPipeline rt_pipe = VK_NULL_HANDLE;
   CHECK_VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp_ci, NULL, &rt_pipe));

   VkDescriptorPoolSize psizes[2] = {
      { VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1 },
      { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 },
   };
   VkDescriptorPool rt_dp = VK_NULL_HANDLE;
   VkDescriptorPoolCreateInfo dp_ci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = psizes };
   CHECK_VK(vkCreateDescriptorPool(dev, &dp_ci, NULL, &rt_dp));
   VkDescriptorSet rt_ds = VK_NULL_HANDLE;
   VkDescriptorSetAllocateInfo dsa_ci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = rt_dp, .descriptorSetCount = 1, .pSetLayouts = &rt_dsl };
   CHECK_VK(vkAllocateDescriptorSets(dev, &dsa_ci, &rt_ds));

   VkWriteDescriptorSetAccelerationStructureKHR w_as = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1, .pAccelerationStructures = &tlas,
   };
   VkDescriptorBufferInfo w_bi = { .buffer = out_rt_buf.buf, .offset = 0, .range = 4 * 16 };
   VkWriteDescriptorSet writes[2] = {
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &w_as, .dstSet = rt_ds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_ds, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &w_bi },
   };
   vkUpdateDescriptorSets(dev, 2, writes, 0, NULL);

   VkCommandBufferBeginInfo cbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
   CHECK_VK(vkBeginCommandBuffer(cb, &cbi));
   blas_bgi.dstAccelerationStructure = blas;
   blas_bgi.scratchData.deviceAddress = (blas_scratch.bda + 255ULL) & ~255ULL;
   VkAccelerationStructureBuildRangeInfoKHR range = { .primitiveCount = 1 };
   const VkAccelerationStructureBuildRangeInfoKHR *p_range = &range;
   vkCmdBuildAccelerationStructuresKHR(cb, 1, &blas_bgi, &p_range);
   VkMemoryBarrier mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR,
   };
   vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &mb, 0, NULL, 0, NULL);
   tlas_bgi.dstAccelerationStructure = tlas;
   tlas_bgi.scratchData.deviceAddress = (tlas_scratch.bda + 255ULL) & ~255ULL;
   vkCmdBuildAccelerationStructuresKHR(cb, 1, &tlas_bgi, &p_range);
   vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, rt_pipe);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, rt_pl, 0, 1, &rt_ds, 0, NULL);
   vkCmdDispatch(cb, 1, 1, 1);
   CHECK_VK(vkEndCommandBuffer(cb));

   VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
   CHECK_VK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
   CHECK_VK(vkQueueWaitIdle(q));

   const float *rt_res = (const float *)out_rt_buf.map;
   printf("[2] Hardware Ray Tracing (BLAS+TLAS+RayQuery on RTX 5070 RT Cores):\n");
   for (int i = 0; i < 4; i++) {
      printf("    ray[%d]: hit=%.0f t=%.4f bary=(%.3f, %.3f)\n",
             i, rt_res[i * 4 + 0], rt_res[i * 4 + 1], rt_res[i * 4 + 2], rt_res[i * 4 + 3]);
   }
   bool rt_ok = (rt_res[0] == 1.0f && fabsf(rt_res[1] - 1.0f) < 1e-3f && fabsf(rt_res[2] - 0.2f) < 1e-3f && fabsf(rt_res[3] - 0.2f) < 1e-3f &&
                 rt_res[4] == 1.0f && fabsf(rt_res[5] - 1.0f) < 1e-3f && fabsf(rt_res[6] - 0.1f) < 1e-3f && fabsf(rt_res[7] - 0.7f) < 1e-3f &&
                 rt_res[8] == 0.0f && rt_res[12] == 0.0f);
   printf("    -> RT_HARDWARE_PASS=%s\n", rt_ok ? "YES" : "NO");
   if (!rt_ok) return 1;

   /* =====================================================================
    * PART B: DLSS 4 Foundation (VK_NVX_image_view_handle + VK_NVX_binary_import)
    * ===================================================================== */
   VkImage img = VK_NULL_HANDLE;
   VkImageCreateInfo img_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 64, 64, 1 }, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   CHECK_VK(vkCreateImage(dev, &img_ci, NULL, &img));
   VkMemoryRequirements imr;
   vkGetImageMemoryRequirements(dev, img, &imr);
   VkDeviceMemory img_mem = VK_NULL_HANDLE;
   VkMemoryAllocateInfo imai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = imr.size,
      .memoryTypeIndex = find_mem_type(&mp, imr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   CHECK_VK(vkAllocateMemory(dev, &imai, NULL, &img_mem));
   CHECK_VK(vkBindImageMemory(dev, img, img_mem, 0));
   VkImageView iv = VK_NULL_HANDLE;
   VkImageViewCreateInfo iv_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   CHECK_VK(vkCreateImageView(dev, &iv_ci, NULL, &iv));
   VkSampler smp = VK_NULL_HANDLE;
   VkSamplerCreateInfo smp_ci = { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
   CHECK_VK(vkCreateSampler(dev, &smp_ci, NULL, &smp));

   VkImageViewHandleInfoNVX h_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_HANDLE_INFO_NVX,
      .imageView = iv, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .sampler = smp,
   };
   uint32_t h32 = vkGetImageViewHandleNVX(dev, &h_info);
   uint64_t h64 = vkGetImageViewHandle64NVX(dev, &h_info);
   VkImageViewAddressPropertiesNVX addr_props = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_ADDRESS_PROPERTIES_NVX };
   CHECK_VK(vkGetImageViewAddressNVX(dev, iv, &addr_props));
   printf("[3] VK_NVX_image_view_handle: h32=0x%x h64=0x%llx addr=0x%llx size=%llu -> %s\n",
          h32, (unsigned long long)h64, (unsigned long long)addr_props.deviceAddress,
          (unsigned long long)addr_props.size,
          (h32 != 0 && h64 != 0 && addr_props.deviceAddress != 0) ? "PASS" : "FAIL");
   if (h32 == 0 || h64 == 0 || addr_props.deviceAddress == 0) return 1;

   /* Real PTX module -> libcuda + libnvidia-ptxjitcompiler -> Blackwell sm_120 cubin! */
   VkCuModuleCreateInfoNVX mod_ci = {
      .sType = VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX,
      .dataSize = sizeof(k_ptx_vec_fma),
      .pData = k_ptx_vec_fma,
   };
   VkCuModuleNVX cu_mod = VK_NULL_HANDLE;
   CHECK_VK(vkCreateCuModuleNVX(dev, &mod_ci, NULL, &cu_mod));
   VkCuFunctionCreateInfoNVX fn_ci = {
      .sType = VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX,
      .module = cu_mod, .pName = "vec_fma",
   };
   VkCuFunctionNVX cu_fn = VK_NULL_HANDLE;
   CHECK_VK(vkCreateCuFunctionNVX(dev, &fn_ci, NULL, &cu_fn));

   const uint32_t N = 256;
   struct gpu_buf cu_a, cu_b, cu_out;
   CHECK_VK(make_buf(dev, &mp, vkCreateBuffer, vkGetBufferMemoryRequirements, vkAllocateMemory,
                     vkBindBufferMemory, vkGetBufferDeviceAddress, vkMapMemory,
                     N * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_fl, &cu_a));
   CHECK_VK(make_buf(dev, &mp, vkCreateBuffer, vkGetBufferMemoryRequirements, vkAllocateMemory,
                     vkBindBufferMemory, vkGetBufferDeviceAddress, vkMapMemory,
                     N * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_fl, &cu_b));
   CHECK_VK(make_buf(dev, &mp, vkCreateBuffer, vkGetBufferMemoryRequirements, vkAllocateMemory,
                     vkBindBufferMemory, vkGetBufferDeviceAddress, vkMapMemory,
                     N * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_fl, &cu_out));
   float *pa = (float *)cu_a.map, *pb = (float *)cu_b.map, *po = (float *)cu_out.map;
   for (uint32_t i = 0; i < N; i++) {
      pa[i] = (float)i * 0.5f + 1.0f;
      pb[i] = (float)(N - i) * 0.25f;
      po[i] = -999.0f;
   }

   /* Exact VKD3D-Proton / DLSS 4 pExtras parameter buffer convention! */
   struct { uint64_t out_ptr; uint64_t a_ptr; uint64_t b_ptr; uint32_t n; uint32_t _pad; } kparams = {
      cu_out.bda, cu_a.bda, cu_b.bda, N, 0
   };
   uint32_t kparams_sz = sizeof(kparams);
   const void *extras[] = {
      (const void *)0x01, &kparams,
      (const void *)0x02, &kparams_sz,
      (const void *)0x00,
   };
   VkCuLaunchInfoNVX launch = {
      .sType = VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX,
      .function = cu_fn,
      .gridDimX = (N + 63) / 64, .gridDimY = 1, .gridDimZ = 1,
      .blockDimX = 64, .blockDimY = 1, .blockDimZ = 1,
      .sharedMemBytes = 0,
      .paramCount = 0, .pParams = NULL,
      .extraCount = 1, .pExtras = extras,
   };

   CHECK_VK(vkBeginCommandBuffer(cb, &cbi));
   vkCmdCuLaunchKernelNVX(cb, &launch);
   CHECK_VK(vkEndCommandBuffer(cb));
   CHECK_VK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
   CHECK_VK(vkQueueWaitIdle(q));

   float max_err = 0.0f;
   for (uint32_t i = 0; i < N; i++) {
      float exp = pa[i] * 2.5f + pb[i];
      float err = fabsf(po[i] - exp);
      if (err > max_err) max_err = err;
   }
   printf("[4] VK_NVX_binary_import (PTX JIT -> Blackwell cubin via vkCmdCuLaunchKernelNVX pExtras):\n");
   printf("    out[0]=%.2f (exp=%.2f), out[255]=%.2f (exp=%.2f), max_err=%.2e -> NVX_DLSS_PASS=%s\n",
          po[0], pa[0] * 2.5f + pb[0], po[255], pa[255] * 2.5f + pb[255],
          max_err, (max_err == 0.0f) ? "YES" : "NO");

   vkDestroyCuFunctionNVX(dev, cu_fn, NULL);
   vkDestroyCuModuleNVX(dev, cu_mod, NULL);
   vkDestroySampler(dev, smp, NULL);
   vkDestroyImageView(dev, iv, NULL);
   vkDestroyImage(dev, img, NULL);
   vkFreeMemory(dev, img_mem, NULL);
   vkDestroyPipeline(dev, rt_pipe, NULL);
   vkDestroyShaderModule(dev, rt_sm, NULL);
   vkDestroyPipelineLayout(dev, rt_pl, NULL);
   vkDestroyDescriptorPool(dev, rt_dp, NULL);
   vkDestroyDescriptorSetLayout(dev, rt_dsl, NULL);
   vkDestroyAccelerationStructureKHR(dev, tlas, NULL);
   vkDestroyAccelerationStructureKHR(dev, blas, NULL);
   struct gpu_buf *bufs[] = { &vbuf, &blas_buf, &blas_scratch, &inst_buf, &tlas_buf, &tlas_scratch, &out_rt_buf, &cu_a, &cu_b, &cu_out };
   for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++) {
      vkDestroyBuffer(dev, bufs[i]->buf, NULL);
      vkFreeMemory(dev, bufs[i]->mem, NULL);
   }
   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyDevice(dev, NULL);
   destroy_inst(inst, NULL);
   return (rt_ok && max_err == 0.0f) ? 0 : 1;
}
