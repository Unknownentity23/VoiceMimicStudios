package com.voicemimic.studio.dsp

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/**
 * Fast FFT supporting both power-of-2 sizes (e.g. 2048, 4096) and 3 * 2^k sizes
 * (e.g. 6144, used by UVR-MDX-NET-Voc_FT.onnx) with zero external native dependencies.
 */
object MixedRadixFft {

    fun fft(real: FloatArray, imag: FloatArray, inverse: Boolean = false) {
        val n = real.size
        require(imag.size == n)
        if (n <= 1) return

        when {
            isPowerOfTwo(n) -> radix2Fft(real, imag, inverse)
            n % 3 == 0 && isPowerOfTwo(n / 3) -> radix3SplitFft(real, imag, inverse)
            else -> bluesteinFft(real, imag, inverse)
        }

        if (inverse) {
            val invN = 1.0f / n.toFloat()
            for (i in 0 until n) {
                real[i] *= invN
                imag[i] *= invN
            }
        }
    }

    private fun isPowerOfTwo(n: Int): Boolean = n > 0 && (n and (n - 1)) == 0

    private fun radix2Fft(real: FloatArray, imag: FloatArray, inverse: Boolean) {
        val n = real.size
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while ((j and bit) != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = real[i]; real[i] = real[j]; real[j] = tr
                val ti = imag[i]; imag[i] = imag[j]; imag[j] = ti
            }
        }

        val sign = if (inverse) 1.0 else -1.0
        var len = 2
        while (len <= n) {
            val half = len shr 1
            val ang = sign * 2.0 * PI / len
            val wLenR = cos(ang).toFloat()
            val wLenI = sin(ang).toFloat()

            var i = 0
            while (i < n) {
                var wR = 1.0f
                var wI = 0.0f
                for (k in 0 until half) {
                    val uR = real[i + k]
                    val uI = imag[i + k]
                    val vR = real[i + k + half] * wR - imag[i + k + half] * wI
                    val vI = real[i + k + half] * wI + imag[i + k + half] * wR

                    real[i + k] = uR + vR
                    imag[i + k] = uI + vI
                    real[i + k + half] = uR - vR
                    imag[i + k + half] = uI - vI

                    val nextWR = wR * wLenR - wI * wLenI
                    val nextWI = wR * wLenI + wI * wLenR
                    wR = nextWR
                    wI = nextWI
                }
                i += len
            }
            len = len shl 1
        }
    }

    /**
     * Exact Cooley-Tukey decimation-in-time radix-3 outer pass for N = 3 * M (M = 2^k).
     * Specifically makes N = 6144 (3 * 2048) super fast on Android CPUs.
     */
    private fun radix3SplitFft(real: FloatArray, imag: FloatArray, inverse: Boolean) {
        val n = real.size
        val m = n / 3

        val r0 = FloatArray(m); val i0 = FloatArray(m)
        val r1 = FloatArray(m); val i1 = FloatArray(m)
        val r2 = FloatArray(m); val i2 = FloatArray(m)

        for (k in 0 until m) {
            val idx = 3 * k
            r0[k] = real[idx];     i0[k] = imag[idx]
            r1[k] = real[idx + 1]; i1[k] = imag[idx + 1]
            r2[k] = real[idx + 2]; i2[k] = imag[idx + 2]
        }

        radix2Fft(r0, i0, inverse)
        radix2Fft(r1, i1, inverse)
        radix2Fft(r2, i2, inverse)

        val sign = if (inverse) 1.0 else -1.0
        val w3R = cos(sign * 2.0 * PI / 3.0).toFloat()   // -0.5
        val w3I = sin(sign * 2.0 * PI / 3.0).toFloat()   // +/- 0.8660254

        for (k in 0 until m) {
            val ang1 = sign * 2.0 * PI * k / n
            val tw1R = cos(ang1).toFloat()
            val tw1I = sin(ang1).toFloat()
            val tw2R = tw1R * tw1R - tw1I * tw1I
            val tw2I = 2.0f * tw1R * tw1I

            val t0R = r0[k]; val t0I = i0[k]
            val t1R = r1[k] * tw1R - i1[k] * tw1I
            val t1I = r1[k] * tw1I + i1[k] * tw1R
            val t2R = r2[k] * tw2R - i2[k] * tw2I
            val t2I = r2[k] * tw2I + i2[k] * tw2R

            // k
            real[k] = t0R + t1R + t2R
            imag[k] = t0I + t1I + t2I

            // k + m (t1 * W3 + t2 * W3^2)
            val a1R = t1R * w3R - t1I * w3I
            val a1I = t1R * w3I + t1I * w3R
            val a2R = t2R * w3R + t2I * w3I // W3^2 = conj(W3)
            val a2I = -t2R * w3I + t2I * w3R

            real[k + m] = t0R + a1R + a2R
            imag[k + m] = t0I + a1I + a2I

            // k + 2m (t1 * W3^2 + t2 * W3)
            val b1R = t1R * w3R + t1I * w3I
            val b1I = -t1R * w3I + t1I * w3R
            val b2R = t2R * w3R - t2I * w3I
            val b2I = t2R * w3I + t2I * w3R

            real[k + 2 * m] = t0R + b1R + b2R
            imag[k + 2 * m] = t0I + b1I + b2I
        }
    }

    private fun bluesteinFft(real: FloatArray, imag: FloatArray, inverse: Boolean) {
        val n = real.size
        var m = 1
        while (m < 2 * n - 1) m = m shl 1

        val sign = if (inverse) 1.0 else -1.0
        val cosTable = FloatArray(n)
        val sinTable = FloatArray(n)
        for (i in 0 until n) {
            val j = ((i.toLong() * i.toLong()) % (2L * n)).toInt()
            val ang = sign * PI * j / n
            cosTable[i] = cos(ang).toFloat()
            sinTable[i] = sin(ang).toFloat()
        }

        val aR = FloatArray(m); val aI = FloatArray(m)
        val bR = FloatArray(m); val bI = FloatArray(m)
        for (i in 0 until n) {
            aR[i] = real[i] * cosTable[i] - imag[i] * sinTable[i]
            aI[i] = real[i] * sinTable[i] + imag[i] * cosTable[i]
        }
        bR[0] = cosTable[0]
        bI[0] = -sinTable[0]
        for (i in 1 until n) {
            bR[i] = cosTable[i]; bI[i] = -sinTable[i]
            bR[m - i] = cosTable[i]; bI[m - i] = -sinTable[i]
        }

        radix2Fft(aR, aI, false)
        radix2Fft(bR, bI, false)
        for (i in 0 until m) {
            val tr = aR[i] * bR[i] - aI[i] * bI[i]
            val ti = aR[i] * bI[i] + aI[i] * bR[i]
            aR[i] = tr; aI[i] = ti
        }
        radix2Fft(aR, aI, true)
        val invM = 1.0f / m
        for (i in 0 until n) {
            val cr = aR[i] * invM
            val ci = aI[i] * invM
            real[i] = cr * cosTable[i] - ci * sinTable[i]
            imag[i] = cr * sinTable[i] + ci * cosTable[i]
        }
    }
}
