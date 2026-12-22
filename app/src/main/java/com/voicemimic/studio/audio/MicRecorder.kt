package com.voicemimic.studio.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

class MicRecorder {
    private val isRecordingFlag = AtomicBoolean(false)
    private var audioRecord: AudioRecord? = null

    val isRecording: Boolean
        get() = isRecordingFlag.get()

    @SuppressLint("MissingPermission")
    suspend fun recordToWav(
        outputFile: File,
        sampleRate: Int = 44100,
        onLevelUpdate: (rms: Float, seconds: Float) -> Unit
    ): Boolean = withContext(Dispatchers.IO) {
        val minBuf = AudioRecord.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        val bufferSize = maxOf(minBuf * 2, 4096)

        val recorder = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            bufferSize
        )
        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            recorder.release()
            return@withContext false
        }

        audioRecord = recorder
        isRecordingFlag.set(true)
        val pcmStream = ByteArrayOutputStream()
        val readBuf = ShortArray(bufferSize / 2)
        var totalSamples = 0L

        try {
            recorder.startRecording()
            val byteBuf = ByteBuffer.allocate(readBuf.size * 2).order(ByteOrder.LITTLE_ENDIAN)

            while (isRecordingFlag.get()) {
                val read = recorder.read(readBuf, 0, readBuf.size)
                if (read > 0) {
                    byteBuf.clear()
                    var sumSq = 0.0
                    for (i in 0 until read) {
                        val s = readBuf[i]
                        byteBuf.putShort(s)
                        val f = s / 32768.0
                        sumSq += f * f
                    }
                    pcmStream.write(byteBuf.array(), 0, read * 2)
                    totalSamples += read
                    val rms = sqrt(sumSq / read).toFloat().coerceIn(0f, 1f)
                    val sec = totalSamples.toFloat() / sampleRate.toFloat()
                    onLevelUpdate(rms, sec)
                }
            }
        } finally {
            try {
                recorder.stop()
            } catch (_: Exception) {
            }
            recorder.release()
            audioRecord = null
            isRecordingFlag.set(false)
        }

        val rawBytes = pcmStream.toByteArray()
        if (rawBytes.isEmpty()) return@withContext false

        val shortBuf = ByteBuffer.wrap(rawBytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        val floats = FloatArray(shortBuf.remaining()) { shortBuf.get(it) / 32768.0f }
        AudioEngine.writeWavMono(outputFile, floats, sampleRate)
        true
    }

    fun stop() {
        isRecordingFlag.set(false)
    }
}
