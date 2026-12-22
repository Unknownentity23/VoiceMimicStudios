package com.voicemimic.studio.audio

import com.arthenica.ffmpegkit.FFmpegKit
import com.arthenica.ffmpegkit.ReturnCode
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class StereoAudio(
    val left: FloatArray,
    val right: FloatArray,
    val sampleRate: Int
)

object AudioEngine {

    /**
     * Decodes any audio/video file supported by FFmpeg to 16-bit PCM WAV.
     */
    fun decodeToWav(
        inputPath: String,
        outputWavPath: String,
        sampleRate: Int,
        channels: Int
    ): Boolean {
        val cmd = listOf(
            "-y",
            "-i", quote(inputPath),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", sampleRate.toString(),
            "-ac", channels.toString(),
            quote(outputWavPath)
        ).joinToString(" ")

        val session = FFmpegKit.execute(cmd)
        return ReturnCode.isSuccess(session.returnCode)
    }

    /**
     * Mixes converted vocals with an optional instrumental track and exports to MP3, M4A, or WAV.
     */
    fun mixAndExport(
        vocalsWavPath: String,
        instrumentalWavPath: String?,
        outputPath: String,
        vocalGain: Float,
        instrumentalGain: Float,
        addReverb: Boolean,
        format: String // "mp3", "m4a", "wav"
    ): Boolean {
        val reverbFilter = if (addReverb) ",aecho=0.8:0.88:42:0.22" else ""
        val codecArgs = when (format.lowercase()) {
            "mp3" -> "-c:a libmp3lame -b:a 320k"
            "m4a" -> "-c:a aac -b:a 256k"
            else -> "-c:a pcm_s16le"
        }

        val cmd = if (instrumentalWavPath != null && File(instrumentalWavPath).exists()) {
            val filter = "[0:a]volume=${"%.2f".format(vocalGain)}$reverbFilter,aresample=44100,aformat=channel_layouts=stereo[v];" +
                "[1:a]volume=${"%.2f".format(instrumentalGain)},aresample=44100,aformat=channel_layouts=stereo[i];" +
                "[v][i]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.95[out]"
            "-y -i ${quote(vocalsWavPath)} -i ${quote(instrumentalWavPath)} -filter_complex \"$filter\" -map \"[out]\" $codecArgs ${quote(outputPath)}"
        } else {
            val filter = "volume=${"%.2f".format(vocalGain)}$reverbFilter,alimiter=limit=0.95"
            "-y -i ${quote(vocalsWavPath)} -af \"$filter\" $codecArgs ${quote(outputPath)}"
        }

        val session = FFmpegKit.execute(cmd)
        return ReturnCode.isSuccess(session.returnCode)
    }

    /**
     * Reads a 16-bit PCM WAV file into a normalized mono FloatArray [-1, 1].
     */
    fun readWavMono(file: File): Pair<FloatArray, Int> {
        val (pcmBytes, sampleRate, numChannels, bitsPerSample) = parseWavChunks(file)
        require(bitsPerSample == 16) { "Expected 16-bit PCM WAV, got $bitsPerSample-bit" }

        val shortBuf = ByteBuffer.wrap(pcmBytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        val totalShorts = shortBuf.remaining()
        val frameCount = totalShorts / numChannels
        val out = FloatArray(frameCount)

        if (numChannels == 1) {
            for (i in 0 until frameCount) {
                out[i] = shortBuf.get(i) / 32768.0f
            }
        } else {
            for (i in 0 until frameCount) {
                var sum = 0f
                val base = i * numChannels
                for (c in 0 until numChannels) {
                    sum += shortBuf.get(base + c) / 32768.0f
                }
                out[i] = sum / numChannels
            }
        }
        return Pair(out, sampleRate)
    }

    /**
     * Reads a 16-bit PCM WAV file into StereoAudio (duplicates mono if 1 channel).
     */
    fun readWavStereo(file: File): StereoAudio {
        val (pcmBytes, sampleRate, numChannels, bitsPerSample) = parseWavChunks(file)
        require(bitsPerSample == 16) { "Expected 16-bit PCM WAV, got $bitsPerSample-bit" }

        val shortBuf = ByteBuffer.wrap(pcmBytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        val totalShorts = shortBuf.remaining()
        val frameCount = totalShorts / numChannels
        val left = FloatArray(frameCount)
        val right = FloatArray(frameCount)

        if (numChannels == 1) {
            for (i in 0 until frameCount) {
                val v = shortBuf.get(i) / 32768.0f
                left[i] = v
                right[i] = v
            }
        } else {
            for (i in 0 until frameCount) {
                val base = i * numChannels
                left[i] = shortBuf.get(base) / 32768.0f
                right[i] = shortBuf.get(base + 1) / 32768.0f
            }
        }
        return StereoAudio(left, right, sampleRate)
    }

    fun writeWavMono(file: File, samples: FloatArray, sampleRate: Int) {
        val dataSize = samples.size * 2
        DataOutputStream(BufferedOutputStream(FileOutputStream(file))).use { out ->
            writeWavHeader(out, sampleRate, 1, 16, dataSize)
            val buf = ByteBuffer.allocate(8192).order(ByteOrder.LITTLE_ENDIAN)
            for (s in samples) {
                val clamped = max(-1.0f, min(1.0f, s))
                val pcm = (clamped * 32767.0f).toInt().toShort()
                buf.putShort(pcm)
                if (buf.remaining() < 2) {
                    out.write(buf.array(), 0, buf.position())
                    buf.clear()
                }
            }
            if (buf.position() > 0) {
                out.write(buf.array(), 0, buf.position())
            }
        }
    }

    fun writeWavStereo(file: File, left: FloatArray, right: FloatArray, sampleRate: Int) {
        val n = min(left.size, right.size)
        val dataSize = n * 4
        DataOutputStream(BufferedOutputStream(FileOutputStream(file))).use { out ->
            writeWavHeader(out, sampleRate, 2, 16, dataSize)
            val buf = ByteBuffer.allocate(8192).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until n) {
                val l = (max(-1.0f, min(1.0f, left[i])) * 32767.0f).toInt().toShort()
                val r = (max(-1.0f, min(1.0f, right[i])) * 32767.0f).toInt().toShort()
                buf.putShort(l)
                buf.putShort(r)
                if (buf.remaining() < 4) {
                    out.write(buf.array(), 0, buf.position())
                    buf.clear()
                }
            }
            if (buf.position() > 0) {
                out.write(buf.array(), 0, buf.position())
            }
        }
    }

    fun resampleLinear(input: FloatArray, fromRate: Int, toRate: Int): FloatArray {
        if (fromRate == toRate || input.isEmpty()) return input.copyOf()
        val ratio = fromRate.toDouble() / toRate.toDouble()
        val outLen = max(1, (input.size / ratio).toInt())
        val out = FloatArray(outLen)
        for (i in 0 until outLen) {
            val pos = i * ratio
            val idx = pos.toInt()
            val frac = (pos - idx).toFloat()
            val s0 = input[min(idx, input.size - 1)]
            val s1 = input[min(idx + 1, input.size - 1)]
            out[i] = s0 + (s1 - s0) * frac
        }
        return out
    }

    fun peakNormalize(samples: FloatArray, targetPeak: Float = 0.92f): FloatArray {
        var peak = 0f
        for (s in samples) {
            val a = abs(s)
            if (a > peak) peak = a
        }
        if (peak < 1e-5f) return samples
        val scale = targetPeak / peak
        for (i in samples.indices) {
            samples[i] = max(-1f, min(1f, samples[i] * scale))
        }
        return samples
    }

    private data class WavData(
        val pcmBytes: ByteArray,
        val sampleRate: Int,
        val channels: Int,
        val bitsPerSample: Int
    )

    private fun parseWavChunks(file: File): WavData {
        DataInputStream(BufferedInputStream(FileInputStream(file))).use { dis ->
            val header = ByteArray(12)
            dis.readFully(header)
            val riff = String(header, 0, 4)
            val wave = String(header, 8, 4)
            require(riff == "RIFF" && wave == "WAVE") { "Invalid WAV file" }

            var sampleRate = 16000
            var channels = 1
            var bitsPerSample = 16
            var pcmData: ByteArray? = null

            val chunkHeader = ByteArray(8)
            while (dis.available() >= 8) {
                val read = dis.read(chunkHeader)
                if (read < 8) break
                val chunkId = String(chunkHeader, 0, 4)
                val chunkSize = ByteBuffer.wrap(chunkHeader, 4, 4)
                    .order(ByteOrder.LITTLE_ENDIAN).int

                if (chunkSize < 0) break

                when (chunkId) {
                    "fmt " -> {
                        val fmt = ByteArray(chunkSize)
                        dis.readFully(fmt)
                        val bb = ByteBuffer.wrap(fmt).order(ByteOrder.LITTLE_ENDIAN)
                        bb.short // audioFormat
                        channels = bb.short.toInt()
                        sampleRate = bb.int
                        bb.int // byteRate
                        bb.short // blockAlign
                        bitsPerSample = bb.short.toInt()
                    }
                    "data" -> {
                        pcmData = ByteArray(chunkSize)
                        dis.readFully(pcmData)
                        break
                    }
                    else -> {
                        var toSkip = chunkSize.toLong()
                        while (toSkip > 0) {
                            val skipped = dis.skip(toSkip)
                            if (skipped <= 0) break
                            toSkip -= skipped
                        }
                    }
                }
                if (chunkSize % 2 == 1 && dis.available() > 0) {
                    dis.skip(1)
                }
            }

            return WavData(
                pcmBytes = pcmData ?: ByteArray(0),
                sampleRate = sampleRate,
                channels = channels,
                bitsPerSample = bitsPerSample
            )
        }
    }

    private fun writeWavHeader(
        out: DataOutputStream,
        sampleRate: Int,
        channels: Int,
        bitsPerSample: Int,
        dataSize: Int
    ) {
        val byteRate = sampleRate * channels * bitsPerSample / 8
        val blockAlign = channels * bitsPerSample / 8
        val bb = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        bb.put("RIFF".toByteArray())
        bb.putInt(36 + dataSize)
        bb.put("WAVE".toByteArray())
        bb.put("fmt ".toByteArray())
        bb.putInt(16)
        bb.putShort(1) // PCM
        bb.putShort(channels.toShort())
        bb.putInt(sampleRate)
        bb.putInt(byteRate)
        bb.putShort(blockAlign.toShort())
        bb.putShort(bitsPerSample.toShort())
        bb.put("data".toByteArray())
        bb.putInt(dataSize)
        out.write(bb.array())
    }

    private fun quote(path: String): String = "\"${path.replace("\"", "\\\"")}\""
}
