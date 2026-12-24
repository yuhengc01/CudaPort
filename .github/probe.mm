#import <Metal/Metal.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <sys/mman.h>
#include <cstdio>
#include <initializer_list>
static void region(const char* name, mach_vm_address_t at) {
    mach_vm_address_t a = at; mach_vm_size_t size = 0; vm_region_basic_info_data_64_t info; mach_msg_type_number_t n = VM_REGION_BASIC_INFO_COUNT_64; mach_port_t o;
    kern_return_t r = mach_vm_region(mach_task_self(), &a, &size, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &n, &o);
    printf("%s 0x%llx: next region %d 0x%llx size 0x%llx prot %d max %d shared %d\n", name, at, r, a, size, info.protection, info.max_protection, info.shared);
}
static void remap(const char* name, mach_vm_address_t to, void* from, size_t size, int flags, bool copy) {
    vm_prot_t now = 0, most = 0; mach_vm_address_t a = to;
    kern_return_t r = mach_vm_remap(mach_task_self(), &a, size, 0, flags, mach_task_self(), (mach_vm_address_t)from, copy, &now, &most, VM_INHERIT_NONE);
    printf("%s: %d %s -> 0x%llx prot %d max %d\n", name, r, mach_error_string(r), a, now, most);
    if (!r) mach_vm_deallocate(mach_task_self(), a, size);
}
int main() { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); size_t size = 1 << 16;
    id<MTLBuffer> b = [d newBufferWithLength:size options:MTLResourceStorageModeShared], b2 = [d newBufferWithLength:size options:MTLResourceStorageModeShared];
    printf("gpu 0x%llx 0x%llx cpu %p %p page %lu\n", b.gpuAddress, b2.gpuAddress, b.contents, b2.contents, vm_page_size);
    region("cpu side", (mach_vm_address_t)b.contents); region("gpu side", b.gpuAddress);
    remap("fixed", b.gpuAddress, b.contents, size, VM_FLAGS_FIXED, false);
    remap("anywhere", 0, b.contents, size, VM_FLAGS_ANYWHERE, false);
    void* own = nullptr; posix_memalign(&own, vm_page_size, size);
    remap("own memory, fixed", b.gpuAddress, own, size, VM_FLAGS_FIXED, false);
    void* m = mmap((void*)b.gpuAddress, size, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0); printf("mmap there: %p\n", m); if (m == MAP_FAILED) perror("mmap");
    void* pages = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_ANON | MAP_SHARED, -1, 0);
    id<MTLBuffer> n = [d newBufferWithBytesNoCopy:pages length:size options:MTLResourceStorageModeShared deallocator:nil];
    printf("no copy: gpu 0x%llx cpu %p\n", n.gpuAddress, n.contents);
    if (n) remap("no copy, fixed", n.gpuAddress, pages, size, VM_FLAGS_FIXED, false);
    for (mach_vm_address_t a : {0x800000000ull, 0xf00000000ull, 0x1000000000ull, 0x1500000000ull, 0x6f00000000ull, 0x7000000000ull, 0x10000000000ull, 0x300000000000ull}) { char t[40]; snprintf(t, 40, "own at 0x%llx", a); remap(t, a, own, size, VM_FLAGS_FIXED, false); }
} }
