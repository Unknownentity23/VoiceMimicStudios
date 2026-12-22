package com.voicemimic.studio.inference

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import com.voicemimic.studio.audio.StereoAudio
import com.voicemimic.studio.dsp.MixedRadixFft
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min

/**
 * Runs UVR-MDX-NET vocal separation models (e.g. UVR-MDX-NET-Voc_FT.onnx, Kim_Vocal_1.onnx)
 * completely offline on Android via ONNX Runtime.
 * Automatically inspects model input tensor shape [1, 4, dim_f, dim_t].
 */
class MdxVocalSeparator(
    private val env: OrtEnvironment,
    modelPath: String,
    private val nFft: Int = 6144,
    private val hopLength: Int = 1024,
    private val compensate: Float = 1.035f
) : AutoCloseable {

    private val session: OrtSession
    private val inputName: String
    private val dimF: Int
    private val dimT: Int
    private val nBins: Int = nFft / 2 + 1
    private val chunkSize: Int
    private val window: FloatArray

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(modelPath, opts)
        inputName = session.inputNames.first()
        val info = session.inputInfo[inputName]?.info as? TensorInfo
        val shape = info?.shape
        dimF = if (shape != null && shape.size >= 4 && shape[2] > 0) shape[2].toInt() else 3072
        dimT = if (shape != null && shape.size >= 4 && shape[3] > 0) shape[3].toInt() else 256
        chunkSize = hopLength * (dimT - 1)
        window = FloatArray(nFft) { i ->
            (0.5 * (1.0 - cos(2.0 * PI * i / nFft))).toFloat()
        }
    }

    /**
     * Separates stereo 44.1kHz audio into (vocals, instrumental).
     */
    fun separate(
        mix: StereoAudio,
        onProgress: (Float) -> Unit
    ): Pair<StereoAudio, StereoAudio> {
        val totalSamples = mix.left.size
        val trim = nFft / 2
        val genSize = max(hopLength, chunkSize - 2 * trim)
        val pad = genSize - (totalSamples % genSize)

        val paddedLen = trim + totalSamples + pad + trim
        val padL = FloatArray(paddedLen)
        val padR = FloatArray(paddedLen)
        System.arraycopy(mix.left, 0, padL, trim, totalSamples)
        System.arraycopy(mix.right, 0, padR, trim, totalSamples)

        val outVocL = FloatArray(totalSamples)
        val outVocR = FloatArray(totalSamples)

        val numChunks = (totalSamples + pad) / genSize
        val inputArray = FloatArray(4 * dimF * dimT)
        val inputShape = longArrayOf(1L, 4L, dimF.toLong(), dimT.toLong())

        for (c in 0 until numChunks) {
            val start = c * genSize
            val segL = padL.copyOfRange(start, start + chunkSize)
            val segR = padR.copyOfRange(start, start + chunkSize)

            // Forward STFT into [4, dimF, dimT]: L_re, L_im, R_re, R_im
            stftIntoMdxTensor(segL, segR, inputArray)

            val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(inputArray), inputShape)
            val result = session.run(mapOf(inputName to tensor))
            tensor.close()

            val outTensor = result[0] as OnnxTensor
            val outFlat = FloatArray(4 * dimF * dimT)
            outTensor.floatBuffer.get(outFlat)
            result.close()

            // Inverse STFT back to stereo waveform
            val (recL, recR) = istftFromMdxTensor(outFlat)

            val writeStart = c * genSize
            val copyLen = min(genSize, totalSamples - writeStart)
            for (i in 0 until copyLen) {
                outVocL[writeStart + i] = (recL[trim + i] * compensate).coerceIn(-1f, 1f)
                outVocR[writeStart + i] = (recR[trim + i] * compensate).coerceIn(-1f, 1f)
            }

            onProgress((c + 1).toFloat() / numChunks.toFloat())
        }

        val instL = FloatArray(totalSamples) { i -> (mix.left[i] - outVocL[i]).coerceIn(-1f, 1f) }
        val instR = FloatArray(totalSamples) { i -> (mix.right[i] - outVocR[i]).coerceIn(-1f, 1f) }

        return Pair(
            StereoAudio(outVocL, outVocR, mix.sampleRate),
            StereoAudio(instL, instR, mix.sampleRate)
        )
    }

    private fun stftIntoMdxTensor(segL: FloatArray, segR: FloatArray, out: FloatArray) {
        val half = nFft / 2
        val planeSize = dimF * dimT
        val re = FloatArray(nFft)
        val im = FloatArray(nFft)

        for (ch in 0..1) {
            val src = if (ch == 0) segL else segR
            val chReOffset = (ch * 2) * planeSize
            val chImOffset = (ch * 2 + 1) * planeSize

            for (t in 0 until dimT) {
                val center = t * hopLength
                for (i in 0 until nFft) {
                    val idx = reflectIndex(center - half + i, src.size)
                    re[i] = src[idx] * window[i]
                    im[i] = 0f
                }
                MixedRadixFft.fft(re, im, inverse = false)
                for (f in 0 until dimF) {
                    val idx = f * dimT + t
                    out[chReOffset + idx] = re[f]
                    out[chImOffset + idx] = im[f]
                }
            }
        }
    }

    private fun istftFromMdxTensor(spec: FloatArray): Pair<FloatArray, FloatArray> {
        val half = nFft / 2
        val planeSize = dimF * dimT
        val outLen = chunkSize + nFft
        val outL = FloatArray(outLen)
        val outR = FloatArray(outLen)
        val winSum = FloatArray(outLen)
        val re = FloatArray(nFft)
        val im = FloatArray(nFft)

        for (t in 0 until dimT) {
            val pos = t * hopLength
            for (i in 0 until nFft) {
                winSum[pos + i] += window[i] * window[i]
            }
        }

        for (ch in 0..1) {
            val dst = if (ch == 0) outL else outR
            val chReOffset = (ch * 2) * planeSize
            val chImOffset = (ch * 2 + 1) * planeSize

            for (t in 0 until dimT) {
                re.fill(0f)
                im.fill(0f)
                for (f in 0 until dimF) {
                    val idx = f * dimT + t
                    re[f] = spec[chReOffset + idx]
                    im[f] = spec[chImOffset + idx]
                    if (f in 1 until (nBins - 1)) {
                        re[nFft - f] = re[f]
                        im[nFft - f] = -im[f]
                    }
                }
                MixedRadixFft.fft(re, im, inverse = true)
                val pos = t * hopLength
                for (i in 0 until nFft) {
                    dst[pos + i] += re[i] * window[i]
                }
            }
        }

        val finalL = FloatArray(chunkSize)
        val finalR = FloatArray(chunkSize)
        for (i in 0 until chunkSize) {
            val denom = max(winSum[half + i], 1e-6f)
            finalL[i] = outL[half + i] / denom
            finalR[i] = outR[half + i] / denom
        }
        return Pair(finalL, finalR)
    }

    private fun reflectIndex(idx: Int, len: Int): Int {
        var i = idx
        if (len <= 1) return 0
        while (i < 0 || i >= len) {
            if (i < 0) i = -i
            if (i >= len) i = 2 * len - 2 - i
        }
        return i
    }

    override fun close() {
        session.close()
    }
}
