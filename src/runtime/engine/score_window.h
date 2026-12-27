	x2, x7, x16, ror #39
        bic	x7, x9, x20, ror #42
        bic	v31.16b, v15.16b, v14.16b
        bic	x30, x15, x9, ror #16
        eor	x7, x7, x22, ror #25
        eor	v13.16b, v31.16b, v13.16b
        eor	x12, x30, x20, ror #58
        bic	x20, x22, x16, ror #56
        bic	v31.16b, v16.16b, v15.16b
        eor	x30, x27, x6, ror #43
        eor	x22, x20, x15, ror #23
        eor	v14.16b, v31.16b, v14.16b
        bic	x6, x19, x13, ror #42
        eor	x6, x6, x17, ror #41
        bcax	v15.16b, v20.16b, v17.16b, v21.16b
        bic	x5, x13, x17, ror #63
        eor	x5, x21, x5, ror #21
        bic	v31.16b, v18.16b, v17.16b
        bic	x17, x17, x21, ror #44
        eor	x27, x27, x10, ror #23
        eor	v16.16b, v31.16b, v21.16b
        bic	x21, x21, x25, ror #50
        bic	x20, x27, x4, ror #25
        bcax	v17.16b, v17.16b, v19.16b, v18.16b
        bic	x10, x16, x15, ror #31
        eor	x16, x21, x19, ror #43
        bic	v31.16b, v20.16b, v19.16b
        eor	x21, x17, x25, ror #30
        bic	x19, x25, x19, ror #57
        eor	v18.16b, v31.16b, v18.16b
        ldr	x25, [sp, #0x18]
        bcax	v19.16b, v19.16b, v21.16b, v20.16b
        eor	x17, x10, x9, ror #47
        ldr	x9, [sp, #0x8]
        bic	v31.16b, v22.16b, v1.16b
        eor	x15, x20, x28, ror #27
        bic	x20, x4, x28, ror #2
        eor	v20.16b, v31.16b, v0.16b
        eor	x10, x20, x1, ror #50
        bic	x20, x11, x27, ror #60
        bcax	v21.16b, v1.16b, v23.16b, v22.16b
        eor	x20, x20, x4, ror #21
        bic	x4, x28, x1, ror #48
        bic	v31.16b, v24.16b, v23.16b
        bic	x1, x1, x11, ror #57
        ldr	x28, [x9, x25, lsl #3]
        eor	v22.16b, v31.16b, v22.16b
        ldr	x9, [sp, #0xd0]
        add	x25, x25, #0x1
        bcax	v23.16b, v23.16b, v0.16b, v24.16b
        str	x25, [sp, #0x18]
        cmp	x25, #0x17
        bic	v31.16b, v1.16b, v0.16b
        eor	x25, x1, x27, ror #53
        bic	x27, x30, x26, ror #47
        eor	v24.16b, v31.16b, v24.16b
        eor	x1, x5, x28
        eor	x5, x4, x11, ror #41
        bcax	v0.16b, v30.16b, v2.16b, v27.16b
        eor	x11, x19, x13, ror #35
        bic	v31.16b, v3.16b, v2.16b
        bic	x13, x26, x24, ror #10
        eor	x28, x27, x24, ror #57
        eor	v1.16b, v31.16b, v27.16b
        bic	x27, x24, x9, ror #47
        bic	x19, x23, x3, ror #9
        bcax	v2.16b, v2.16b, v4.16b, v3.16b
        bic	x4, x29, x14, r