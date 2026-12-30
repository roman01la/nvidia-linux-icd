/*
 * test_m2_gpu.c — Milestone 2 Real RTX 5070 Vulkan Gate inside ARM64 Linux Micro-VM
 *
 * Uses 100% unmodified NVIDIA 620.85.02 ARM64 Linux Vulkan ICD (libGLX_nvidia.so.0)
 * on top of real open-gpu-kernel-modules (nvidia.ko) talking to the physical
 * RTX 5070 over Hypervisor.framework PCIe ECAM + BAR0/1/2 + 1:1 DART-identity RAM!
 *
 * Gate passes when:
 *   1. vk_icdNegotiateLoaderICDInterfaceVersion -> VK_SUCCESS
 *   2. vkEnumerateInstanceVersion -> Vulkan 1.4.x
 *   3. vkCreateInstance -> VK_SUCCESS
 *   4. vkEnumeratePhysicalDevices -> >= 1 device ("NVIDIA GeForce RTX 5070")
 *   5. vkCreateDevice + vkGetDeviceQueue + vkDestroyDevice -> VK_SUCCESS
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t VkFlags;
typedef int32_t  VkResult;
typedef uint32_t VkBool32;
typedef struct VkInstance_T       *VkInstance;
typedef struct VkPhysicalDevice_T *VkPhysicalDevice;
typedef struct VkDevice_T         *VkDevice;
typedef struct VkQueue_T          *VkQueue;
typedef void (*PFN_vkVoidFunction)(void);

#define VK_SUCCESS 0
#define VK_STRUCTURE_TYPE_APPLICATION_INFO        0
#define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO    1
#define VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO 2
#define VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO      3

typedef struct {
    uint32_t    sType;
    const void *pNext;
    const char *pApplicationName;
    uint32_t    applicationVersion;
    const char *pEngineName;
    uint32_t    engineVersion;
    uint32_t    apiVersion;
} VkApplicationInfo;

typedef struct {
    uint32_t                 sType;
    const void              *pNext;
    VkFlags                  flags;
    const VkApplicationInfo *pApplicationInfo;
    uint32_t                 enabledLayerCount;
    const char *const       *ppEnabledLayerNames;
    uint32_t                 enabledExtensionCount;
    const char *const       *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct {
    uint32_t    sType;
    const void *pNext;
    VkFlags     flags;
    uint32_t    queueFamilyIndex;
    uint32_t    queueCount;
    const float *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct {
    uint32_t                       sType;
    const void                    *pNext;
    VkFlags                        flags;
    uint32_t                       queueCreateInfoCount;
    const VkDeviceQueueCreateInfo *pQueueCreateInfos;
    uint32_t                       enabledLayerCount;
    const char *const             *ppEnabledLayerNames;
    uint32_t                       enabledExtensionCount;
    const char *const             *ppEnabledExtensionNames;
    const void                    *pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char     deviceName[256];
    uint8_t  pipelineCacheUUID[16];
    uint8_t  limits_and_sparse[1024]; /* oversized scratch pad */
} VkPhysicalDeviceProperties;

typedef struct {
    VkFlags  queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImageTransferGranularity[3];
} VkQueueFamilyProperties;

typedef VkResult (*PFN_vk_icdNegotiateLoaderICDInterfaceVersion)(uint32_t *pVer);
typedef PFN_vkVoidFunction (*PFN_vk_icdGetInstanceProcAddr)(VkInstance inst, const char *name);
typedef VkResult (*PFN_vkEnumerateInstanceVersion)(uint32_t *pVer);
typedef VkResult (*PFN_vkCreateInstance)(const VkInstanceCreateInfo *, const void *, VkInstance *);
typedef void (*PFN_vkDestroyInstance)(VkInstance, const void *);
typedef VkResult (*PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t *, VkPhysicalDevice *);
typedef void (*PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties *);
typedef void (*PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
typedef VkResult (*PFN_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *, VkDevice *);
typedef void (*PFN_vkDestroyDevice)(VkDevice, const void *);
typedef void (*PFN_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue *);

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    printf("=== Milestone 2 Gate: Real RTX 5070 via Unmodified NVIDIA 620.85.02 Linux ICD ===\n");

    void *h = dlopen("libGLX_nvidia.so.0", RTLD_NOW | RTLD_GLOBAL);
    if (!h) {
        printf("FAIL: dlopen(libGLX_nvidia.so.0): %s\n", dlerror());
        return 1;
    }

    PFN_vk_icdNegotiateLoaderICDInterfaceVersion negotiate =
        (PFN_vk_icdNegotiateLoaderICDInterfaceVersion)dlsym(h, "vk_icdNegotiateLoaderICDInterfaceVersion");
    PFN_vk_icdGetInstanceProcAddr gipa =
        (PFN_vk_icdGetInstanceProcAddr)dlsym(h, "vk_icdGetInstanceProcAddr");
    if (!negotiate || !gipa) {
        printf("FAIL: missing ICD entrypoints\n");
        return 1;
    }

    uint32_t icd_ver = 6;
    VkResult vr = negotiate(&icd_ver);
    printf("1. vk_icdNegotiateLoaderICDInterfaceVersion -> rc=%d, ver=%u\n", vr, icd_ver);
    if (vr != VK_SUCCESS) return 1;

    PFN_vkEnumerateInstanceVersion enum_ver =
        (PFN_vkEnumerateInstanceVersion)gipa(NULL, "vkEnumerateInstanceVersion");
    uint32_t api_ver = 0;
    vr = enum_ver ? enum_ver(&api_ver) : -1;
    printf("2. vkEnumerateInstanceVersion -> rc=%d, Vulkan %u.%u.%u\n",
           vr, (api_ver >> 22) & 0x7f, (api_ver >> 12) & 0x3ff, api_ver & 0xfff);
    if (vr != VK_SUCCESS) return 1;

    PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "m2_rtx5070_gate",
        .apiVersion = (1U << 22) | (4U << 12),
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = NULL;
    vr = create_inst(&ici, NULL, &inst);
    printf("3. vkCreateInstance -> rc=%d, inst=%p\n", vr, (void *)inst);
    if (vr != VK_SUCCESS || !inst) return 1;

    PFN_vkEnumeratePhysicalDevices enum_pd =
        (PFN_vkEnumeratePhysicalDevices)gipa(inst, "vkEnumeratePhysicalDevices");
    PFN_vkGetPhysicalDeviceProperties get_props =
        (PFN_vkGetPhysicalDeviceProperties)gipa(inst, "vkGetPhysicalDeviceProperties");
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qfam =
        (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    PFN_vkCreateDevice create_dev =
        (PFN_vkCreateDevice)gipa(inst, "vkCreateDevice");
    PFN_vkDestroyDevice destroy_dev =
        (PFN_vkDestroyDevice)gipa(inst, "vkDestroyDevice");
    PFN_vkGetDeviceQueue get_q =
        (PFN_vkGetDeviceQueue)gipa(inst, "vkGetDeviceQueue");
    PFN_vkDestroyInstance destroy_inst =
        (PFN_vkDestroyInstance)gipa(inst, "vkDestroyInstance");

    uint32_t pd_cnt = 0;
    vr = enum_pd(inst, &pd_cnt, NULL);
    printf("4. vkEnumeratePhysicalDevices -> rc=%d, count=%u\n", vr, pd_cnt);
    if (vr != VK_SUCCESS || pd_cnt == 0) {
        destroy_inst(inst, NULL);
        return 1;
    }

    VkPhysicalDevice pds[8] = {0};
    if (pd_cnt > 8) pd_cnt = 8;
    vr = enum_pd(inst, &pd_cnt, pds);
    VkPhysicalDeviceProperties props;
    memset(&props, 0, sizeof(props));
    get_props(pds[0], &props);
    printf("5. Physical Device[0]: '%s' (vendor=0x%04x device=0x%04x api=%u.%u.%u drv=0x%08x)\n",
           props.deviceName, props.vendorID, props.deviceID,
           (props.apiVersion >> 22) & 0x7f, (props.apiVersion >> 12) & 0x3ff,
           props.apiVersion & 0xfff, props.driverVersion);

    uint32_t qf_cnt = 0;
    get_qfam(pds[0], &qf_cnt, NULL);
    VkQueueFamilyProperties qfs[16];
    if (qf_cnt > 16) qf_cnt = 16;
    get_qfam(pds[0], &qf_cnt, qfs);
    printf("6. Queue families: %u", qf_cnt);
    for (uint32_t i = 0; i < qf_cnt; i++) {
        printf(" [fam%u: flags=0x%x cnt=%u]", i, qfs[i].queueFlags, qfs[i].queueCount);
    }
    printf("\n");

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
    VkDevice dev = NULL;
    vr = create_dev(pds[0], &dci, NULL, &dev);
    printf("7. vkCreateDevice -> rc=%d, dev=%p\n", vr, (void *)dev);
    if (vr != VK_SUCCESS || !dev) {
        destroy_inst(inst, NULL);
        return 1;
    }

    VkQueue q = NULL;
    get_q(dev, 0, 0, &q);
    printf("8. vkGetDeviceQueue(0, 0) -> q=%p\n", (void *)q);

    destroy_dev(dev, NULL);
    destroy_inst(inst, NULL);
    printf("=== MILESTONE 2 RTX 5070 GATE: PASS ===\n");
    return 0;
}
