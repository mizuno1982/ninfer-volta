19, x13, ror #42
        bcax	v15.16b, v20.16b, v17.16b, v21.16b
        eor	x6, x6, x17, ror #41
        bic	x5, x13, x17, ror #63
        bic	v31.16b, v18.16b, v17.16b
        eor	x5, x21, x5, ror #21
        bic	x17, x17, x21, ror #44
        eor	v16.16b, v31.16b, v21.16b
        eor	x27, x27, x10, ror #23
        bic	x21, x21, x25, ror #50
        bcax	v17.16b, v17.16b, v19.16b, v18.16b
        bic	x20, x27, x4, ror #25
    