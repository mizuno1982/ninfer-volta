, #0x3a
        eor	x16, x30, x16
        eor3	v27.16b, v3.16b, v8.16b, v13.16b
        eor	x28, x30, x28, ror #63
        str	x28, [sp, #0xd0]
        eor	v27.16b, v27.16b, v18.16b
        eor	x29, x29, x17, ror #36
        eor	x28, x1, x2, ror #61
        eor	v27.16b, v27.16b, v23.16b
        eor	x19, x30, x19, ror #37
        eor	x29, x29, x20, ror #2
        eor3	v26.16b, v4.16b, v9.16b, v14.16b
        eor	x28, x28, x4, ror #54
        eor	x26, x26, x0, ror #55
        eor	v26.16b, v26.16b, v19.16b
        eor	x28, x28, x3, ror #39
        eor	x28, x28, x5, ror #25
        eor	v26.16b, v26.16b, v24.16b
        ror	x0, x0, #0x38
        eor	x0, x0, x29, ror #63
        rax1	v25.2d, v30.2d, v28.2d
        eor	x27, x28, x27, ror #61
        eor	x13, x0, x13, ror #46
        add	v31.2d, v26.2d, v26.2d
        eor	x28, x29, x28, ror #63
        eor	x29, x30, x20, ror #2
        sri	v31.2d, v26.2d, #0x3f
        eor	x20, x26, x3, ror #39
        eor	x11, x0, x11, ror #50
        eor	v28.16b, v31.16b, v28.16b
        eor	x25, x28, x25, ror #9
        eor	x3, x28, x21, ror #20
        rax1	v26.2d, v26.2d, v29.2d
        eor	x21, x26, x1
        add	v31.2d, v27.2d, v27.2d
        eor	x9, x27, x9, ror #49
        eor	x24, x28, x24, ror #28
        sri	v31.2d, v27.2d, #0x3f
        eor	x1, x30, x17, ror #36
        eor	x14, x0, x14, ror #8
        eor	v29.16b, v31.16b, v29.16b
        eor	x22, x28, x22, ror #44
        eor	x8, x27, x8, ror #56
        rax1	v27.2d, v27.2d, v30.2d
        eor	x17, x27, x7, ror #19
        eor	x15, x0, x15, ror #62
        eor	v30.16b, v0.16b, v26.16b
        bic	x7, x20, x22, ror #47
        eor	x4, x26, x4, ror #54
        eor	v31.16b, v2.16b, v29.16b
        eor	x0, x0, x12, ror #3
        eor	x28, x28, x23, ror #58
        shl	v0.2d, v31.2d, #0x3e
        eor	x23, x26, x2, ror #61
        eor	x26, x26, x5, ror #25
        sri	v0.2d, v31.2d, #0x2
        eor	x2, x7, x16, ror #39
        bic	x7, x9, x20, ror #42
        xar	v2.2d, v12.2d, v29.2d, #0x15
        bic	x30, x15, x9, ror #16
        eor	x7, x7, x22, ror #25
        eor	v31.16b, v13.16b, v28.16b
        eor	x12, x30, x20, ror #58
        bic	x20, x22, x16, ror #56
        shl	v12.2d, v31.2d, #0x19
        eor	x30, x27, x6, ror #43
        eor	x22, x20, x15, ror #23
        sri	v12.2d, v31.2d, #0x27
        bic	x6, x19, x13, ror #42
        eor	x6, x6, x17, ror #41
        xar	v13.2d, v19.2d, v27.2d, #0x38
        bic	x5, x13, x17, ror #63
        eor	x5, x21, x5, ror #21
        eor	v31.16b, v23.16b, v28.16b
        bic	x17, x17, x21, ror #44
        eor	x27, x27, x10, ror #23
        shl	v19.2d, v31.2d, #0x38
        bic	x21, x21, x25, ror #50
        bic	x20, x27, x4, ror #25
        sri	v19.2d, v31.2d, #0x8
        bic	x10, x16, x15, ror #31
        eor	x16, x21, x19, ror #43
        xar	v23.2d, v15.2d, v26.2d, #0x17
        eor	x21, x17, x25, ror #30
        bic	x19, x25, x19, ror #57
        eor	v31.16b, v1.16b, v25.16b
        ldr	x25, [sp, #0x18]
        eor	x17, x10, x9, ror #47
        shl	v15.2d, v31.2d, #0x1
        ldr	x9, [sp, #0x8]
        sri	v15.2d, v31.2d, #0x3f
        eor	x15, x20, x28, ror #27
        bic	x20, x4, x28, ror #2
        xar	v1.2d, v8.2d, v28.2d, #0x9
        eor	x10, x20, x1, ror #50
        bic	x20, x11, x27, ror #60
        eor	v31.16b, v16.16b, v25.16b
        eor	x20, x20, x4, ror #21
        bic	x4, x28, x1, ror #48
        shl	v8.2d, v31.2d, #0x2d
        bic	x1, x1, x11, ror #57
        ldr	x28, [x9, x25, lsl #3]
        sri	v8.2d, v31.2d, #0x13
        ldr	x9, [sp, #0xd0]
        add	x25, x25, #0x1
        xar	v16.2d, v7.2d, v29.2d, #0x3a
        str	x25, [sp, #0x18]
        cmp	x25, #0x17
        eor	v31.16b, v10.16b, v26.16b
        eor	x25, x1, x27, ror #53
        bic	x27, x30, x26, ror #47
        shl	v7.2d, v31.2d, #0x3
        eor	x1, x5, x28
        eor	x5, x4, x11, ror #41
        sri	v7.2d, v31.2d, #0x3d
        eor	x11, x19, x13, ror #35
        bic	x13, x26, x24, ror #10
        xar	v10.2d, v3.2d, v28.2d, #0x24
        eor	x28, x27, x24, ror #57
        bic	x27, x24, x9, ror #47
        eor	v31.16b, v18.16b, v28.16b
        bic	x19, x23, x3, ror #9
        bic	x4, x29, x14, ror #41
        shl	v3.2d, v31.2d, #0x15
        eor	x24, x19, x29, ror #44
        bic	x29, x3, x29, ror #35
        sri	v3.2d, v31.2d, #0x2b
        eor	x13, x13, x9, ror #57
        eor	x19, x29, x14, ror #12
        xar	v18.2d, v17.2d, v29.2d, #0x31
        bic	x29, x9, x0, ror #19
        bic	