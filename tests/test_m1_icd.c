#include "../src/elf_loader.h"
#include "../src/linux_shim.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Minimal Vulkan types so this test has zero external header dependencies */
typedef uint32_t VkFlags;
typedef uint32_t VkResult;
typedef struct VkInstance_T *VkInstance;
typedef struct VkPhysicalDevice_T *VkPhysicalDevice;
typedef void (*PFN_vkVoidFunction)(void);

#define VK_SUCCESS 0
#define VK_STRUCTURE_TYPE_APPLICATION_INFO 0
#define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO 1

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
    char     extensionName[256];
    uint32_t specVersion;
} VkExtensionProperties;

typedef VkResult (*PFN_vk_icdNegotiateLoaderICDInterfaceVersion)(uint32_t *pSupportedVersion);
typedef PFN_vkVoidFunction (*PFN_vk_icdGetInstanceProcAddr)(VkInstance instance, const char *pName);
typedef VkResult (*PFN_vkEnumerateInstanceVersion)(uint32_t *pApiVersion);
typedef VkResult (*PFN_vkEnumerateInstanceExtensionProperties)(const char *pLayerName, uint32_t *pPropertyCount, VkExtensionProperties *pProperties);
typedef VkResult (*PFN_vkCreateInstance)(const VkInstanceCreateInfo *pCreateInfo, const void *pAllocator, VkInstance *pInstance);
typedef void (*PFN_vkDestroyInstance)(VkInstance instance, const void *pAllocator);
typedef VkResult (*PFN_vkEnumeratePhysicalDevices)(VkInstance instance, uint32_t *pPhysicalDeviceCount, VkPhysicalDevice *pPhysicalDevices);

int main(int argc, char **argv) {
    const char *lib_dir = (argc > 1) ? argv[1]
        : "/Users/romanliutikov/.gemini/antigravity/scratch/nvidia-linux-icd/vendor/nv620";

    printf("=== Milestone 1 Gate: Native ARM64 macOS Load of NVIDIA 620.85.02 Linux Vulkan ICD ===\n");
    nv_linux_shim_init();
    if (nv_elf_loader_init(lib_dir, nv_linux_shim_resolve) != 0) {
        fprintf(stderr, "FAIL: nv_elf_loader_init\n");
        return 1;
    }

    nv_elf_module_t *icd = nv_elf_load("libGLX_nvidia.so.620.85.02");
    if (!icd) {
        fprintf(stderr, "FAIL: nv_elf_load(libGLX_nvidia.so.620.85.02)\n");
        return 1;
    }
    nv_elf_dump_stats();

    PFN_vk_icdNegotiateLoaderICDInterfaceVersion negotiate =
        (PFN_vk_icdNegotiateLoaderICDInterfaceVersion)nv_elf_dlsym(icd, "vk_icdNegotiateLoaderICDInterfaceVersion");
    PFN_vk_icdGetInstanceProcAddr gipa =
        (PFN_vk_icdGetInstanceProcAddr)nv_elf_dlsym(icd, "vk_icdGetInstanceProcAddr");
    if (!negotiate || !gipa) {
        fprintf(stderr, "FAIL: missing ICD entrypoints (negotiate=%p, gipa=%p)\n",
                (void *)negotiate, (void *)gipa);
        return 1;
    }

    uint32_t icd_ver = 7;
    VkResult vr = negotiate(&icd_ver);
    printf("1. vk_icdNegotiateLoaderICDInterfaceVersion -> rc=%d, negotiated_ver=%u\n", (int)vr, icd_ver);
    if (vr != VK_SUCCESS) return 1;

    PFN_vkEnumerateInstanceVersion enum_ver =
        (PFN_vkEnumerateInstanceVersion)gipa(NULL, "vkEnumerateInstanceVersion");
    if (!enum_ver) {
        fprintf(stderr, "FAIL: gipa(NULL, vkEnumerateInstanceVersion) returned NULL\n");
        return 1;
    }
    uint32_t api_ver = 0;
    vr = enum_ver(&api_ver);
    uint32_t maj = (api_ver >> 22) & 0x7f;
    uint32_t min = (api_ver >> 12) & 0x3ff;
    uint32_t pat = api_ver & 0xfff;
    printf("2. vkEnumerateInstanceVersion -> rc=%d, Vulkan %u.%u.%u (0x%x)\n",
           (int)vr, maj, min, pat, api_ver);
    if (vr != VK_SUCCESS || maj != 1 || min != 4) {
        fprintf(stderr, "FAIL: unexpected Vulkan version\n");
        return 1;
    }

    PFN_vkEnumerateInstanceExtensionProperties enum_ext =
        (PFN_vkEnumerateInstanceExtensionProperties)gipa(NULL, "vkEnumerateInstanceExtensionProperties");
    if (enum_ext) {
        uint32_t ext_cnt = 0;
        vr = enum_ext(NULL, &ext_cnt, NULL);
        printf("3. vkEnumerateInstanceExtensionProperties -> rc=%d, count=%u\n", (int)vr, ext_cnt);
        if (vr == VK_SUCCESS && ext_cnt > 0) {
            VkExtensionProperties *exts = (VkExtensionProperties *)calloc(ext_cnt, sizeof(*exts));
            vr = enum_ext(NULL, &ext_cnt, exts);
            for (uint32_t i = 0; i < ext_cnt && i < 12; i++) {
                printf("     ext[%2u]: %s (v%u)\n", i, exts[i].extensionName, exts[i].specVersion);
            }
            if (ext_cnt > 12) printf("     ... (%u more)\n", ext_cnt - 12);
            free(exts);
        }
    }

    PFN_vkCreateInstance create_inst =
        (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
    if (!create_inst) {
        fprintf(stderr, "FAIL: gipa(NULL, vkCreateInstance) returned NULL\n");
        return 1;
    }
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "m1_gate",
        .apiVersion = (1U << 22) | (3U << 12),
    };
    VkInstanceCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = NULL;
    vr = create_inst(&ci, NULL, &inst);
    printf("4. vkCreateInstance -> rc=%d, inst=%p\n", (int)vr, (void *)inst);

    if (vr == VK_SUCCESS && inst) {
        PFN_vkEnumeratePhysicalDevices enum_pd =
            (PFN_vkEnumeratePhysicalDevices)gipa(inst, "vkEnumeratePhysicalDevices");
        PFN_vkDestroyInstance destroy_inst =
            (PFN_vkDestroyInstance)gipa(inst, "vkDestroyInstance");
        if (enum_pd) {
            uint32_t pd_cnt = 0;
            vr = enum_pd(inst, &pd_cnt, NULL);
            printf("5. vkEnumeratePhysicalDevices -> rc=%d, count=%u\n", (int)vr, pd_cnt);
        }
        if (destroy_inst) destroy_inst(inst, NULL);
    }

    nv_shim_stats_t st;
    nv_linux_shim_get_stats(&st);
    printf("6. Shim VFS stats: dev_opens=%llu dev_ioctls=%llu dev_mmaps=%llu proc_opens=%llu\n",
           (unsigned long long)st.dev_opens, (unsigned long long)st.dev_ioctls,
           (unsigned long long)st.dev_mmaps, (unsigned long long)st.proc_opens);

    if (st.dev_opens == 0 || st.dev_ioctls == 0) {
        fprintf(stderr, "FAIL: expected /dev/nvidia* opens & ioctls during vkEnumeratePhysicalDevices\n");
        return 1;
    }
    printf("=== MILESTONE 1 GATE: PASS ===\n");
    return 0;
}
