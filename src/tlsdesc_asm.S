/*
 * AArch64 TLSDESC resolver for Apple Silicon macOS.
 *
 * AArch64 TLSDESC ABI:
 *   Input:  x0 = pointer to GOT descriptor { void *fn; struct nv_tlsdesc_arg *arg; }
 *   Output: x0 = signed byte offset from TPIDRRO_EL0 (patched from TPIDR_EL0)
 *                such that (TPIDRRO_EL0 + x0) == &tls_variable
 *   Preserved: ALL registers except x0 and NZCV (x1..x30, sp, v0..v31).
 *
 * struct nv_tlsdesc_arg {
 *     uint32_t mod_id;   // offset 0
 *     uint32_t sym_off;  // offset 4
 * };
 */

.text
.align 4
.globl _nv_tlsdesc_resolver
_nv_tlsdesc_resolver:
    /* Save scratch registers for fast path */
    stp     x1, x2, [sp, #-32]!
    stp     x3, x4, [sp, #16]

    /* x1 = TPIDRRO_EL0 (macOS pthread TSD base, 8-byte aligned) */
    mrs     x1, tpidrro_el0

    /* x2 = byte offset of g_tlsdesc_tsd_key inside TSD */
    adrp    x2, _g_tlsdesc_tsd_off@PAGE
    ldr     x2, [x2, _g_tlsdesc_tsd_off@PAGEOFF]

    /* x3 = per-thread void **tls_table = *(void ***)(tpidrro_el0 + g_tlsdesc_tsd_off) */
    ldr     x3, [x1, x2]
    cbz     x3, Ltlsdesc_slow

    /* x2 = arg pointer from GOT[1] */
    ldr     x2, [x0, #8]
    ldr     w4, [x2, #0]        /* w4 = mod_id */
    ldr     x3, [x3, x4, lsl #3] /* x3 = tls_table[mod_id] */
    cbz     x3, Ltlsdesc_slow

    /* x0 = (tls_table[mod_id] + sym_off) - tpidrro_el0 */
    ldr     w4, [x2, #4]        /* w4 = sym_off */
    add     x3, x3, x4
    sub     x0, x3, x1

    ldp     x3, x4, [sp, #16]
    ldp     x1, x2, [sp], #32
    ret

Ltlsdesc_slow:
    /* Restore fast-path regs first, then save full caller-saved frame */
    ldp     x3, x4, [sp, #16]
    ldp     x1, x2, [sp], #32

    /* Save x1..x18, x29, x30 (20 regs = 160 bytes) + q0..q31 (512 bytes) = 672 bytes */
    sub     sp, sp, #672
    stp     x1,  x2,  [sp, #0]
    stp     x3,  x4,  [sp, #16]
    stp     x5,  x6,  [sp, #32]
    stp     x7,  x8,  [sp, #48]
    stp     x9,  x10, [sp, #64]
    stp     x11, x12, [sp, #80]
    stp     x13, x14, [sp, #96]
    stp     x15, x16, [sp, #112]
    stp     x17, x18, [sp, #128]
    stp     x29, x30, [sp, #144]

    stp     q0,  q1,  [sp, #160]
    stp     q2,  q3,  [sp, #192]
    stp     q4,  q5,  [sp, #224]
    stp     q6,  q7,  [sp, #256]
    stp     q8,  q9,  [sp, #288]
    stp     q10, q11, [sp, #320]
    stp     q12, q13, [sp, #352]
    stp     q14, q15, [sp, #384]
    stp     q16, q17, [sp, #416]
    stp     q18, q19, [sp, #448]
    stp     q20, q21, [sp, #480]
    stp     q22, q23, [sp, #512]
    stp     q24, q25, [sp, #544]
    stp     q26, q27, [sp, #576]
    stp     q28, q29, [sp, #608]
    stp     q30, q31, [sp, #640]

    /* x0 still holds desc pointer -> pass arg = desc[1] to C slow path */
    ldr     x0, [x0, #8]
    bl      _nv_tlsdesc_alloc_slow

    ldp     q30, q31, [sp, #640]
    ldp     q28, q29, [sp, #608]
    ldp     q26, q27, [sp, #576]
    ldp     q24, q25, [sp, #544]
    ldp     q22, q23, [sp, #512]
    ldp     q20, q21, [sp, #480]
    ldp     q18, q19, [sp, #448]
    ldp     q16, q17, [sp, #416]
    ldp     q14, q15, [sp, #384]
    ldp     q12, q13, [sp, #352]
    ldp     q10, q11, [sp, #320]
    ldp     q8,  q9,  [sp, #288]
    ldp     q6,  q7,  [sp, #256]
    ldp     q4,  q5,  [sp, #224]
    ldp     q2,  q3,  [sp, #192]
    ldp     q0,  q1,  [sp, #160]

    ldp     x29, x30, [sp, #144]
    ldp     x17, x18, [sp, #128]
    ldp     x15, x16, [sp, #112]
    ldp     x13, x14, [sp, #96]
    ldp     x11, x12, [sp, #80]
    ldp     x9,  x10, [sp, #64]
    ldp     x7,  x8,  [sp, #48]
    ldp     x5,  x6,  [sp, #32]
    ldp     x3,  x4,  [sp, #16]
    ldp     x1,  x2,  [sp, #0]
    add     sp, sp, #672
    ret
