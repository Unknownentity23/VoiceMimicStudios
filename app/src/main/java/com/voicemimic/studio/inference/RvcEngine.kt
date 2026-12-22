package com.voicemimic.studio.inference

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import org.json.JSONObject
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.Random
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min

data class RvcModelMeta(
    val samplingRate: Int = 40000,
    val hasF0: Boolean = true,
    val embChannels: Int = 768,
    val formatLabel: String = "Auto-detected"
)

/**
 * Full-song chunked RVC Voice Conversion engine using ONNX Runtime Android.
 * Auto-detects both w-okada/voice-changer ONNX exports (feats/p_len/pitch/pitchf/sid)
 * and standard RVC WebUI ONNX exports (phone/phone_lengths/pitch/pitchf/ds/rnd).
 */
class RvcEngine(
    private val env: OrtEnvironment,
    hubertModelPath: String,
    synthModelPath: String,
    rmvpeModelPath: String?,
    overrideSampleRate: Int? = null
) : AutoCloseable {

    private val hubertSession: OrtSession
    private val synthSession: OrtSession
    private val pitchExtractor: PitchExtractor
    val meta: RvcModelMeta

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        hubertSession = env.createSession(hubertModelPath, opts)
        synthSession = env.createSession(synthModelPath, opts)
        pitchExtractor = PitchExtractor(env, rmvpeModelPath)
        meta = inspectSynthMetadata(synthSession, overrideSampleRate)
    }

    /**
     * Converts an arbitrarily long 16kHz mono vocal track using overlapping chunks
     * with smooth raised-cosine crossfades to prevent mobile OOM and boundary clicks.
     */
    fun convertFullTrack(
        vocals16k: FloatArray,
        f0UpKey: Int,
        speakerId: Long,
        chunkSeconds: Int = 18,
        overlapSeconds: Float = 1.5f,
        onChunkProgress: (chunkIndex: Int, totalChunks: Int) -> Unit
    ): Pair<FloatArray, Int> {
        val outSr = meta.samplingRate
        val srRatio = outSr.toDouble() / 16000.0

        val chunkSamples16k = max(32000, chunkSeconds * 16000)
        val overlapSamples16k = min(chunkSamples16k / 4, (overlapSeconds * 16000).toInt())
        val step16k = chunkSamples16k - overlapSamples16k

        if (vocals16k.size <= chunkSamples16k) {
            onChunkProgress(1, 1)
            val converted = convertSingleChunk(vocals16k, f0UpKey, speakerId)
            return Pair(converted, outSr)
        }

        val totalOutSamples = (vocals16k.size * srRatio).toInt() + outSr
        val outAudio = FloatArray(totalOutSamples)
        val outWeight = FloatArray(totalOutSamples)

        val starts = mutableListOf<Int>()
        var pos = 0
        while (pos < vocals16k.size) {
            starts.add(pos)
            if (pos + chunkSamples16k >= vocals16k.size) break
            pos += step16k
        }

        val fadeOutSamples = (overlapSamples16k * srRatio).toInt()

        for ((idx, start16k) in starts.withIndex()) {
            onChunkProgress(idx + 1, starts.size)
            val end16k = min(vocals16k.size, start16k + chunkSamples16k)
            val slice = vocals16k.copyOfRange(start16k, end16k)

            val synthChunk = convertSingleChunk(slice, f0UpKey, speakerId)
            val outStart = (start16k * srRatio).toInt()
            val isFirst = idx == 0
            val isLast = idx == starts.lastIndex

            for (i in synthChunk.indices) {
                val dstIdx = outStart + i
                if (dstIdx >= totalOutSamples) break

                var w = 1.0f
                if (!isFirst && i < fadeOutSamples) {
                    val t = i.toFloat() / max(1, fadeOutSamples).toFloat()
                    w = (0.5 * (1.0 - cos(PI * t))).toFloat()
                }
                if (!isLast && i >= synthChunk.size - fadeOutSamples) {
                    val rem = synthChunk.size - 1 - i
                    val t = rem.toFloat() / max(1, fadeOutSamples).toFloat()
                    w = min(w, (0.5 * (1.0 - cos(PI * t))).toFloat())
                }

                outAudio[dstIdx] += synthChunk[i] * w
                outWeight[dstIdx] += w
            }
        }

        val finalLen = min(totalOutSamples, (vocals16k.size * srRatio).toInt())
        val finalAudio = FloatArray(finalLen) { i ->
            val w = outWeight[i]
            val sample = if (w > 1e-5f) outAudio[i] / w else outAudio[i]
            sample.coerceIn(-1f, 1f)
        }
        return Pair(finalAudio, outSr)
    }

    private fun convertSingleChunk(
        chunk16k: FloatArray,
        f0UpKey: Int,
        speakerId: Long
    ): FloatArray {
        // 1. Run ContentVec / HuBERT embedder -> [1, T_50, C]
        val (feats50, t50, channels) = runHubert(chunk16k)

        // 2. Upsample embeddings 2x (50 fps -> 100 fps) matching PyTorch F.interpolate(scale_factor=2)
        val t100 = t50 * 2
        val feats100 = FloatArray(t100 * channels)
        for (t in 0 until t50) {
            val srcOff = t * channels
            val dstOff1 = (t * 2) * channels
            val dstOff2 = (t * 2 + 1) * channels
            System.arraycopy(feats50, srcOff, feats100, dstOff1, channels)
            System.arraycopy(feats50, srcOff, feats100, dstOff2, channels)
        }

        // 3. Extract 100fps pitch (RMVPE ONNX or YIN fallback) aligned to t100
        val pitchResult = pitchExtractor.extract(
            audio16k = chunk16k,
            f0UpKey = f0UpKey,
            targetFrames = t100
        )

        // 4. Build dynamic ONNX input map for RVC Synthesizer
        val inputNames = synthSession.inputNames
        val inputs = mutableMapOf<String, OnnxTensor>()

        try {
            val featName = inputNames.firstOrNull { it == "feats" || it == "phone" }
                ?: inputNames.first()
            inputs[featName] = OnnxTensor.createTensor(
                env,
                FloatBuffer.wrap(feats100),
                longArrayOf(1L, t100.toLong(), channels.toLong())
            )

            val lenName = inputNames.firstOrNull { it == "p_len" || it == "phone_lengths" }
            if (lenName != null) {
                inputs[lenName] = OnnxTensor.createTensor(
                    env,
                    LongBuffer.wrap(longArrayOf(t100.toLong())),
                    longArrayOf(1L)
                )
            }

            if (meta.hasF0) {
                if (inputNames.contains("pitch")) {
                    inputs["pitch"] = OnnxTensor.createTensor(
                        env,
                        LongBuffer.wrap(pitchResult.pitchCoarse),
                        longArrayOf(1L, t100.toLong())
                    )
                }
                if (inputNames.contains("pitchf")) {
                    inputs["pitchf"] = OnnxTensor.createTensor(
                        env,
                        FloatBuffer.wrap(pitchResult.pitchFine),
                        longArrayOf(1L, t100.toLong())
                    )
                }
            }

            val sidName = inputNames.firstOrNull { it == "sid" || it == "ds" }
            if (sidName != null) {
                inputs[sidName] = OnnxTensor.createTensor(
                    env,
                    LongBuffer.wrap(longArrayOf(speakerId)),
                    longArrayOf(1L)
                )
            }

            // Standard RVC WebUI ONNX models include a Gaussian noise input "rnd" [1, 192, T]
            if (inputNames.contains("rnd")) {
                val rndInfo = synthSession.inputInfo["rnd"]?.info as? TensorInfo
                val rndChannels = if (rndInfo != null && rndInfo.shape.size >= 2 && rndInfo.shape[1] > 0) {
                    rndInfo.shape[1].toInt()
                } else 192
                val rng = Random(42L)
                val rndData = FloatArray(rndChannels * t100) { rng.nextGaussian().toFloat() }
                inputs["rnd"] = OnnxTensor.createTensor(
                    env,
                    FloatBuffer.wrap(rndData),
                    longArrayOf(1L, rndChannels.toLong(), t100.toLong())
                )
            }

            val result = synthSession.run(inputs)
            val outTensor = result[0] as OnnxTensor
            val buf = outTensor.floatBuffer
            val audio = FloatArray(buf.remaining())
            buf.get(audio)
            result.close()

            for (i in audio.indices) {
                audio[i] = audio[i].coerceIn(-1.0f, 1.0f)
            }
            return audio
        } finally {
            inputs.values.forEach { it.close() }
        }
    }

    private fun runHubert(audio16k: FloatArray): Triple<FloatArray, Int, Int> {
        val inName = hubertSession.inputNames.first()
        val inInfo = hubertSession.inputInfo[inName]?.info as? TensorInfo
        val inShape = if (inInfo != null && inInfo.shape.size == 3) {
            longArrayOf(1L, 1L, audio16k.size.toLong())
        } else {
            longArrayOf(1L, audio16k.size.toLong())
        }

        val inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(audio16k), inShape)
        return try {
            val outNames = hubertSession.outputNames
            val chosenOut = when {
                meta.embChannels == 768 && outNames.contains("unit12") -> "unit12"
                meta.embChannels == 256 && outNames.contains("units9") -> "units9"
                outNames.contains("unit12") -> "unit12"
                outNames.contains("embed") -> "embed"
                else -> outNames.first()
            }

            val result = hubertSession.run(mapOf(inName to inputTensor), setOf(chosenOut))
            val outTensor = result[0] as OnnxTensor
            val shape = outTensor.info.shape
            val tFrames = if (shape.size >= 2) shape[1].toInt() else 1
            val channels = if (shape.size >= 3) shape[2].toInt() else meta.embChannels

            val buf = outTensor.floatBuffer
            val flat = FloatArray(buf.remaining())
            buf.get(flat)
            result.close()
            Triple(flat, tFrames, channels)
        } finally {
            inputTensor.close()
        }
    }

    companion object {
        fun inspectSynthMetadata(session: OrtSession, overrideSr: Int? = null): RvcModelMeta {
            var sr = 40000
            var hasF0 = session.inputNames.contains("pitch") || session.inputNames.contains("pitchf")
            var embChannels = 768
            var label = if (session.inputNames.contains("rnd")) "RVC WebUI ONNX" else "Voice-Changer ONNX"

            // Inspect feat tensor dimension directly if fixed in ONNX graph
            val featKey = session.inputNames.firstOrNull { it == "feats" || it == "phone" }
            val featInfo = featKey?.let { session.inputInfo[it]?.info as? TensorInfo }
            if (featInfo != null && featInfo.shape.size == 3 && featInfo.shape[2] > 0) {
                embChannels = featInfo.shape[2].toInt()
            }

            // Parse voice-changer export2onnx JSON metadata if embedded
            try {
                val rawJson = session.metadata.customMetadata["metadata"]
                if (!rawJson.isNullOrBlank()) {
                    val obj = JSONObject(rawJson)
                    if (obj.has("samplingRate")) sr = obj.getInt("samplingRate")
                    if (obj.has("f0")) hasF0 = obj.getBoolean("f0")
                    if (obj.has("embChannels")) embChannels = obj.getInt("embChannels")
                    val ver = if (embChannels >= 768) "RVC v2" else "RVC v1"
                    label = "$ver (${sr / 1000}kHz)"
                } else {
                    val ver = if (embChannels >= 768) "RVC v2" else "RVC v1"
                    label = "$ver • $label"
                }
            } catch (_: Exception) {
            }

            if (overrideSr != null && overrideSr > 0) {
                sr = overrideSr
            }
            return RvcModelMeta(sr, hasF0, embChannels, label)
        }
    }

    override fun close() {
        hubertSession.close()
        synthSession.close()
        pitchExtractor.close()
    }
}
