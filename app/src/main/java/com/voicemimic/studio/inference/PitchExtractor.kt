package com.voicemimic.studio.inference

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt

data class PitchResult(
    val pitchCoarse: LongArray, // [T] values 1..255
    val pitchFine: FloatArray   // [T] values in Hz (0 = unvoiced)
)

/**
 * Extracts 100fps F0 pitch contours from 16kHz audio using either:
 * 1) RMVPE ONNX model (studio-grade singing pitch tracking), or
 * 2) Built-in pure Kotlin YIN pitch detector (zero-model fallback).
 */
class PitchExtractor(
    private val env: OrtEnvironment,
    rmvpeModelPath: String?
) : AutoCloseable {

    private val rmvpeSession: OrtSession? = if (!rmvpeModelPath.isNullOrBlank()) {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        env.createSession(rmvpeModelPath, opts)
    } else null

    fun extract(
        audio16k: FloatArray,
        f0UpKey: Int,
        targetFrames: Int,
        threshold: Float = 0.03f
    ): PitchResult {
        val rawF0 = if (rmvpeSession != null) {
            runRmvpeOnnx(rmvpeSession, audio16k, threshold)
        } else {
            extractYinF0(audio16k, sampleRate = 16000, hopSize = 160)
        }

        val alignedF0 = alignLength(rawF0, targetFrames)
        return shiftAndQuantize(alignedF0, f0UpKey)
    }

    private fun runRmvpeOnnx(session: OrtSession, audio16k: FloatArray, threshold: Float): FloatArray {
        val inputNames = session.inputNames.toList()
        val inputs = mutableMapOf<String, OnnxTensor>()

        val waveName = inputNames.firstOrNull {
            it.contains("wave", ignoreCase = true) ||
                it.contains("audio", ignoreCase = true) ||
                it.contains("input", ignoreCase = true)
        } ?: inputNames.first()

        val waveTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(audio16k),
            longArrayOf(1L, audio16k.size.toLong())
        )
        inputs[waveName] = waveTensor

        val thName = inputNames.firstOrNull { it.contains("thresh", ignoreCase = true) }
        if (thName != null) {
            inputs[thName] = OnnxTensor.createTensor(
                env,
                FloatBuffer.wrap(floatArrayOf(threshold)),
                longArrayOf(1L)
            )
        }

        return try {
            val result = session.run(inputs)
            val outTensor = result[0] as OnnxTensor
            val shape = outTensor.info.shape
            val buf = outTensor.floatBuffer
            val flat = FloatArray(buf.remaining())
            buf.get(flat)
            result.close()

            // Handle either direct F0 output [1, T] / [T] or raw 360-bin RMVPE salience [1, T, 360]
            if (shape.size == 3 && shape[2] == 360L) {
                decodeRmvpeSalience(flat, shape[1].toInt(), threshold)
            } else {
                flat
            }
        } finally {
            inputs.values.forEach { it.close() }
        }
    }

    private fun decodeRmvpeSalience(hidden: FloatArray, frames: Int, threshold: Float): FloatArray {
        val f0 = FloatArray(frames)
        val nClass = 360
        for (t in 0 until frames) {
            val offset = t * nClass
            var maxIdx = 0
            var maxVal = -1f
            for (c in 0 until nClass) {
                val v = hidden[offset + c]
                if (v > maxVal) {
                    maxVal = v
                    maxIdx = c
                }
            }
            if (maxVal < threshold) {
                f0[t] = 0f
                continue
            }
            val start = max(0, maxIdx - 4)
            val end = min(nClass - 1, maxIdx + 4)
            var num = 0.0
            var den = 0.0
            for (c in start..end) {
                val w = hidden[offset + c].toDouble()
                val cent = 1997.3794084376191 + 20.0 * c
                num += w * cent
                den += w
            }
            val avgCent = if (den > 1e-8) num / den else (1997.3794084376191 + 20.0 * maxIdx)
            f0[t] = (10.0 * 2.0.pow(avgCent / 1200.0)).toFloat()
        }
        return f0
    }

    /**
     * Built-in YIN pitch tracker (50Hz - 1100Hz at 100fps) so the app works even without rmvpe.onnx.
     */
    private fun extractYinF0(
        audio: FloatArray,
        sampleRate: Int,
        hopSize: Int,
        minFreq: Float = 55f,
        maxFreq: Float = 1050f,
        yinThreshold: Float = 0.16f
    ): FloatArray {
        val windowSize = 1024
        val halfWin = windowSize / 2
        val minTau = max(2, (sampleRate / maxFreq).toInt())
        val maxTau = min(halfWin - 1, (sampleRate / minFreq).toInt())
        val numFrames = max(1, audio.size / hopSize)
        val f0 = FloatArray(numFrames)
        val diff = FloatArray(maxTau + 1)
        val cmnd = FloatArray(maxTau + 1)

        for (frame in 0 until numFrames) {
            val start = frame * hopSize
            // Energy gate
            var energy = 0f
            for (i in 0 until halfWin) {
                val idx = start + i
                if (idx < audio.size) {
                    val s = audio[idx]
                    energy += s * s
                }
            }
            if (energy / halfWin < 1e-5f) {
                f0[frame] = 0f
                continue
            }

            diff[0] = 0f
            cmnd[0] = 1f
            var runningSum = 0f

            for (tau in 1..maxTau) {
                var sum = 0f
                for (j in 0 until halfWin) {
                    val idx1 = start + j
                    val idx2 = start + j + tau
                    val s1 = if (idx1 < audio.size) audio[idx1] else 0f
                    val s2 = if (idx2 < audio.size) audio[idx2] else 0f
                    val d = s1 - s2
                    sum += d * d
                }
                diff[tau] = sum
                runningSum += sum
                cmnd[tau] = if (runningSum > 1e-9f) sum * tau / runningSum else 1f
            }

            var tauEstimate = -1
            var tau = minTau
            while (tau <= maxTau) {
                if (cmnd[tau] < yinThreshold) {
                    while (tau + 1 <= maxTau && cmnd[tau + 1] < cmnd[tau]) {
                        tau++
                    }
                    tauEstimate = tau
                    break
                }
                tau++
            }

            if (tauEstimate in minTau until maxTau) {
                val s0 = cmnd[tauEstimate - 1]
                val s1 = cmnd[tauEstimate]
                val s2 = cmnd[tauEstimate + 1]
                val denom = 2f * (2f * s1 - s2 - s0)
                val betterTau = if (denom != 0f) {
                    tauEstimate + (s2 - s0) / denom
                } else {
                    tauEstimate.toFloat()
                }
                f0[frame] = if (betterTau > 0f) sampleRate / betterTau else 0f
            } else {
                f0[frame] = 0f
            }
        }

        // 3-point median filter to remove single-frame pitch spikes
        val smoothed = f0.copyOf()
        for (i in 1 until numFrames - 1) {
            val a = f0[i - 1]
            val b = f0[i]
            val c = f0[i + 1]
            smoothed[i] = max(min(a, b), min(max(a, b), c))
        }
        return smoothed
    }

    private fun alignLength(src: FloatArray, targetLen: Int): FloatArray {
        if (src.size == targetLen) return src
        val out = FloatArray(targetLen)
        if (src.isEmpty()) return out
        for (i in 0 until targetLen) {
            val idx = min(src.size - 1, (i.toLong() * src.size / targetLen).toInt())
            out[i] = src[idx]
        }
        return out
    }

    /**
     * Applies semitone shift (f0UpKey) and computes exact RVC mel-scale coarse pitch (1..255).
     */
    private fun shiftAndQuantize(f0: FloatArray, f0UpKey: Int): PitchResult {
        val factor = 2.0.pow(f0UpKey / 12.0).toFloat()
        val f0Min = 50.0
        val f0Max = 1100.0
        val f0MelMin = 1127.0 * ln(1.0 + f0Min / 700.0)
        val f0MelMax = 1127.0 * ln(1.0 + f0Max / 700.0)

        val fine = FloatArray(f0.size)
        val coarse = LongArray(f0.size)

        for (i in f0.indices) {
            val shifted = if (f0[i] > 0f) f0[i] * factor else 0f
            fine[i] = shifted
            if (shifted > 0f) {
                val f0Mel = 1127.0 * ln(1.0 + shifted / 700.0)
                val q = ((f0Mel - f0MelMin) * 254.0 / (f0MelMax - f0MelMin) + 1.0)
                    .roundToInt()
                    .coerceIn(1, 255)
                coarse[i] = q.toLong()
            } else {
                coarse[i] = 1L
            }
        }
        return PitchResult(coarse, fine)
    }

    override fun close() {
        rmvpeSession?.close()
    }
}
