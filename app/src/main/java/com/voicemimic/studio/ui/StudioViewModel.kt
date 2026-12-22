package com.voicemimic.studio.ui

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.Application
import android.media.MediaPlayer
import android.net.Uri
import android.provider.OpenableColumns
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.voicemimic.studio.audio.AudioEngine
import com.voicemimic.studio.audio.MicRecorder
import com.voicemimic.studio.inference.MdxVocalSeparator
import com.voicemimic.studio.inference.RvcEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

enum class PreviewTrack { FINAL_MIX, CONVERTED_VOCALS, ORIGINAL }

data class StudioUiState(
    val inputAudioPath: String? = null,
    val inputAudioName: String = "No song or vocal selected",
    val backingTrackPath: String? = null,
    val backingTrackName: String = "None (optional karaoke track)",

    val voiceModelPath: String? = null,
    val voiceModelName: String = "Select RVC Voice (.onnx)",
    val voiceModelMetaText: String = "",

    val hubertModelPath: String? = null,
    val hubertModelName: String = "Select ContentVec / HuBERT (.onnx)",

    val rmvpeModelPath: String? = null,
    val rmvpeModelName: String = "Optional: RMVPE (.onnx) — uses built-in YIN if empty",

    val mdxModelPath: String? = null,
    val mdxModelName: String = "Optional: UVR-MDX-NET Vocal Splitter (.onnx)",

    val separateVocals: Boolean = false,
    val pitchShift: Int = 0,
    val speakerId: Int = 0,
    val sampleRateOverride: Int = 0, // 0 = Auto, else 32000/40000/48000
    val chunkSeconds: Int = 18,
    val vocalGain: Float = 1.0f,
    val instrumentalGain: Float = 0.85f,
    val addStudioReverb: Boolean = true,
    val exportFormat: String = "mp3",

    val isRecording: Boolean = false,
    val recordSeconds: Float = 0f,
    val recordRms: Float = 0f,

    val isProcessing: Boolean = false,
    val progress: Float = 0f,
    val statusText: String = "Ready — load your voice models & pick a song or record singing.",
    val logs: List<String> = emptyList(),

    val convertedVocalsPath: String? = null,
    val finalMixPath: String? = null,
    val activePreview: PreviewTrack = PreviewTrack.FINAL_MIX,
    val isPlaying: Boolean = false
)

class StudioViewModel(application: Application) : AndroidViewModel(application) {

    private val _uiState = MutableStateFlow(StudioUiState())
    val uiState: StateFlow<StudioUiState> = _uiState.asStateFlow()

    private val recorder = MicRecorder()
    private var mediaPlayer: MediaPlayer? = null
    private val workDir = File(application.cacheDir, "voicemimic_work").apply { mkdirs() }
    private val modelsDir = File(application.filesDir, "models").apply { mkdirs() }

    init {
        restoreCachedModels()
    }

    private fun restoreCachedModels() {
        val voice = File(modelsDir, "voice_model.onnx")
        val hubert = File(modelsDir, "hubert_model.onnx")
        val rmvpe = File(modelsDir, "rmvpe_model.onnx")
        val mdx = File(modelsDir, "mdx_model.onnx")

        _uiState.update { s ->
            s.copy(
                voiceModelPath = if (voice.exists()) voice.absolutePath else null,
                voiceModelName = if (voice.exists()) "Loaded: voice_model.onnx" else s.voiceModelName,
                hubertModelPath = if (hubert.exists()) hubert.absolutePath else null,
                hubertModelName = if (hubert.exists()) "Loaded: hubert_model.onnx" else s.hubertModelName,
                rmvpeModelPath = if (rmvpe.exists()) rmvpe.absolutePath else null,
                rmvpeModelName = if (rmvpe.exists()) "Loaded: rmvpe_model.onnx" else s.rmvpeModelName,
                mdxModelPath = if (mdx.exists()) mdx.absolutePath else null,
                mdxModelName = if (mdx.exists()) "Loaded: mdx_model.onnx" else s.mdxModelName,
                separateVocals = mdx.exists()
            )
        }
    }

    fun importInputAudio(uri: Uri) = viewModelScope.launch {
        val (file, name) = copyUriToFile(uri, File(workDir, "input_source_audio"))
        if (file != null) {
            _uiState.update { it.copy(inputAudioPath = file.absolutePath, inputAudioName = name) }
            addLog("Loaded source audio: $name")
        }
    }

    fun importBackingTrack(uri: Uri) = viewModelScope.launch {
        val (file, name) = copyUriToFile(uri, File(workDir, "backing_track_audio"))
        if (file != null) {
            _uiState.update { it.copy(backingTrackPath = file.absolutePath, backingTrackName = name) }
            addLog("Loaded backing instrumental: $name")
        }
    }

    fun clearBackingTrack() {
        _uiState.update {
            it.copy(backingTrackPath = null, backingTrackName = "None (optional karaoke track)")
        }
    }

    fun importModel(slot: String, uri: Uri) = viewModelScope.launch {
        val targetName = when (slot) {
            "voice" -> "voice_model.onnx"
            "hubert" -> "hubert_model.onnx"
            "rmvpe" -> "rmvpe_model.onnx"
            else -> "mdx_model.onnx"
        }
        _uiState.update { it.copy(statusText = "Copying $slot model to local storage...") }
        val (file, displayName) = copyUriToFile(uri, File(modelsDir, targetName))
        if (file == null) {
            _uiState.update { it.copy(statusText = "Failed to copy $slot model.") }
            return@launch
        }

        var metaInfo = ""
        if (slot == "voice") {
            metaInfo = withContext(Dispatchers.IO) {
                try {
                    val env = OrtEnvironment.getEnvironment()
                    val sess = env.createSession(file.absolutePath, OrtSession.SessionOptions())
                    val meta = RvcEngine.inspectSynthMetadata(sess)
                    sess.close()
                    meta.formatLabel
                } catch (e: Exception) {
                    "Could not inspect ONNX: ${e.message}"
                }
            }
        }

        _uiState.update { s ->
            when (slot) {
                "voice" -> s.copy(
                    voiceModelPath = file.absolutePath,
                    voiceModelName = displayName,
                    voiceModelMetaText = metaInfo,
                    statusText = "Voice model ready: $displayName"
                )
                "hubert" -> s.copy(
                    hubertModelPath = file.absolutePath,
                    hubertModelName = displayName,
                    statusText = "ContentVec/HuBERT model ready."
                )
                "rmvpe" -> s.copy(
                    rmvpeModelPath = file.absolutePath,
                    rmvpeModelName = displayName,
                    statusText = "RMVPE pitch model ready."
                )
                else -> s.copy(
                    mdxModelPath = file.absolutePath,
                    mdxModelName = displayName,
                    separateVocals = true,
                    statusText = "MDX-Net vocal separator ready."
                )
            }
        }
        addLog("Imported $slot model: $displayName ${if (metaInfo.isNotEmpty()) "[$metaInfo]" else ""}")
    }

    fun toggleRecording() {
        if (recorder.isRecording) {
            recorder.stop()
            _uiState.update { it.copy(isRecording = false) }
            return
        }

        val recFile = File(workDir, "mic_recording.wav")
        _uiState.update { it.copy(isRecording = true, recordSeconds = 0f, recordRms = 0f) }
        addLog("Started microphone recording...")

        viewModelScope.launch {
            val ok = recorder.recordToWav(recFile) { rms, sec ->
                _uiState.update { it.copy(recordRms = rms, recordSeconds = sec) }
            }
            if (ok) {
                _uiState.update {
                    it.copy(
                        isRecording = false,
                        inputAudioPath = recFile.absolutePath,
                        inputAudioName = "Mic Recording (${"%.1f".format(it.recordSeconds)}s)",
                        statusText = "Recorded vocals ready for conversion!"
                    )
                }
                addLog("Saved mic recording (${"%.1f".format(_uiState.value.recordSeconds)}s)")
            } else {
                _uiState.update {
                    it.copy(isRecording = false, statusText = "Mic recording failed or empty.")
                }
            }
        }
    }

    fun setPitchShift(semitones: Int) = _uiState.update { it.copy(pitchShift = semitones.coerceIn(-12, 12)) }
    fun setSpeakerId(id: Int) = _uiState.update { it.copy(speakerId = id.coerceIn(0, 10)) }
    fun setSampleRateOverride(sr: Int) = _uiState.update { it.copy(sampleRateOverride = sr) }
    fun setChunkSeconds(sec: Int) = _uiState.update { it.copy(chunkSeconds = sec) }
    fun setSeparateVocals(enabled: Boolean) = _uiState.update { it.copy(separateVocals = enabled) }
    fun setVocalGain(gain: Float) = _uiState.update { it.copy(vocalGain = gain) }
    fun setInstrumentalGain(gain: Float) = _uiState.update { it.copy(instrumentalGain = gain) }
    fun setAddReverb(enabled: Boolean) = _uiState.update { it.copy(addStudioReverb = enabled) }
    fun setExportFormat(fmt: String) = _uiState.update { it.copy(exportFormat = fmt) }

    fun runConversionPipeline() {
        val state = _uiState.value
        if (state.isProcessing) return
        if (state.inputAudioPath == null) {
            _uiState.update { it.copy(statusText = "Pick a song/audio file or record your singing first.") }
            return
        }
        if (state.voiceModelPath == null || state.hubertModelPath == null) {
            _uiState.update { it.copy(statusText = "Please load both a Voice (.onnx) and ContentVec/HuBERT (.onnx) model.") }
            return
        }

        stopPlayback()
        _uiState.update {
            it.copy(
                isProcessing = true,
                progress = 0.02f,
                statusText = "Step 1/4: Decoding audio...",
                logs = emptyList()
            )
        }

        viewModelScope.launch(Dispatchers.IO) {
            try {
                val env = OrtEnvironment.getEnvironment()
                var vocalSource16kWav = File(workDir, "vocals_16k.wav")
                var instrumentalWavPath: String? = null

                // Step 1: Optional Vocal Separation (MDX-Net)
                if (state.separateVocals && state.mdxModelPath != null) {
                    updateProgress(0.06f, "Step 1/4: Decoding full song (44.1kHz stereo)...")
                    val mix44k = File(workDir, "mix_44k.wav")
                    require(AudioEngine.decodeToWav(state.inputAudioPath, mix44k.absolutePath, 44100, 2)) {
                        "FFmpeg failed to decode input song."
                    }
                    val stereoMix = AudioEngine.readWavStereo(mix44k)

                    updateProgress(0.10f, "Step 1/4: Separating vocals & music via MDX-Net...")
                    addLog("Running MDX-Net vocal separator on ${stereoMix.left.size / 44100}s song...")

                    val (vocalsStereo, instStereo) = MdxVocalSeparator(env, state.mdxModelPath).use { sep ->
                        sep.separate(stereoMix) { p ->
                            updateProgress(0.10f + p * 0.25f, "Separating vocals: ${(p * 100).toInt()}%")
                        }
                    }

                    val sepVocWav = File(workDir, "sep_vocals_44k.wav")
                    val sepInstWav = File(workDir, "sep_inst_44k.wav")
                    AudioEngine.writeWavStereo(sepVocWav, vocalsStereo.left, vocalsStereo.right, 44100)
                    AudioEngine.writeWavStereo(sepInstWav, instStereo.left, instStereo.right, 44100)
                    instrumentalWavPath = sepInstWav.absolutePath

                    require(AudioEngine.decodeToWav(sepVocWav.absolutePath, vocalSource16kWav.absolutePath, 16000, 1)) {
                        "Failed to downsample separated vocals to 16kHz."
                    }
                    addLog("Vocal separation complete.")
                } else {
                    updateProgress(0.12f, "Step 1/4: Converting input vocals to 16kHz mono...")
                    require(AudioEngine.decodeToWav(state.inputAudioPath, vocalSource16kWav.absolutePath, 16000, 1)) {
                        "FFmpeg failed to decode input audio."
                    }
                    if (state.backingTrackPath != null) {
                        val backWav = File(workDir, "backing_44k.wav")
                        if (AudioEngine.decodeToWav(state.backingTrackPath, backWav.absolutePath, 44100, 2)) {
                            instrumentalWavPath = backWav.absolutePath
                        }
                    }
                }

                // Step 2: Load 16kHz mono vocal samples
                val (vocals16k, _) = AudioEngine.readWavMono(vocalSource16kWav)
                val durationSec = vocals16k.size / 16000f
                addLog("Vocal duration: ${"%.1f".format(durationSec)}s. Loading RVC ONNX sessions...")

                // Step 3: Run chunked RVC Voice Conversion
                updateProgress(0.38f, "Step 2/4: Loading ONNX voice models...")
                val overrideSr = if (state.sampleRateOverride > 0) state.sampleRateOverride else null

                val (convertedAudio, outSr) = RvcEngine(
                    env = env,
                    hubertModelPath = state.hubertModelPath,
                    synthModelPath = state.voiceModelPath,
                    rmvpeModelPath = state.rmvpeModelPath,
                    overrideSampleRate = overrideSr
                ).use { engine ->
                    addLog("Synth format: ${engine.meta.formatLabel}, Pitch: ${if (state.rmvpeModelPath != null) "RMVPE" else "Built-in YIN"}")
                    engine.convertFullTrack(
                        vocals16k = vocals16k,
                        f0UpKey = state.pitchShift,
                        speakerId = state.speakerId.toLong(),
                        chunkSeconds = state.chunkSeconds
                    ) { chunkIdx, totalChunks ->
                        val frac = chunkIdx.toFloat() / totalChunks.toFloat()
                        updateProgress(
                            0.40f + frac * 0.48f,
                            "Step 3/4: Mimicking voice (chunk $chunkIdx / $totalChunks)..."
                        )
                    }
                }

                AudioEngine.peakNormalize(convertedAudio, 0.90f)
                val convertedVocalsFile = File(workDir, "converted_vocals.wav")
                AudioEngine.writeWavMono(convertedVocalsFile, convertedAudio, outSr)
                addLog("Voice synthesis finished (${outSr}Hz).")

                // Step 4: Remix vocals + instrumental & encode
                updateProgress(0.92f, "Step 4/4: Mixing & mastering final song...")
                val finalOutFile = File(workDir, "final_cover.${state.exportFormat}")
                val mixOk = AudioEngine.mixAndExport(
                    vocalsWavPath = convertedVocalsFile.absolutePath,
                    instrumentalWavPath = instrumentalWavPath,
                    outputPath = finalOutFile.absolutePath,
                    vocalGain = state.vocalGain,
                    instrumentalGain = state.instrumentalGain,
                    addReverb = state.addStudioReverb,
                    format = state.exportFormat
                )
                require(mixOk) { "FFmpeg remix/export failed." }

                addLog("Final song ready: ${finalOutFile.name}")
                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        progress = 1.0f,
                        statusText = "Done! Preview your AI song cover below or save it.",
                        convertedVocalsPath = convertedVocalsFile.absolutePath,
                        finalMixPath = finalOutFile.absolutePath,
                        activePreview = PreviewTrack.FINAL_MIX
                    )
                }
            } catch (e: Throwable) {
                addLog("ERROR: ${e.message}")
                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        statusText = "Error: ${e.message ?: "Conversion failed"}"
                    )
                }
            }
        }
    }

    fun selectPreviewTrack(track: PreviewTrack) {
        stopPlayback()
        _uiState.update { it.copy(activePreview = track) }
    }

    fun togglePlayback() {
        val mp = mediaPlayer
        if (mp != null && mp.isPlaying) {
            stopPlayback()
            return
        }
        val state = _uiState.value
        val path = when (state.activePreview) {
            PreviewTrack.FINAL_MIX -> state.finalMixPath
            PreviewTrack.CONVERTED_VOCALS -> state.convertedVocalsPath
            PreviewTrack.ORIGINAL -> state.inputAudioPath
        } ?: return

        try {
            stopPlayback()
            val player = MediaPlayer().apply {
                setDataSource(path)
                prepare()
                setOnCompletionListener {
                    _uiState.update { it.copy(isPlaying = false) }
                }
                start()
            }
            mediaPlayer = player
            _uiState.update { it.copy(isPlaying = true) }
        } catch (e: Exception) {
            _uiState.update { it.copy(statusText = "Playback error: ${e.message}", isPlaying = false) }
        }
    }

    fun stopPlayback() {
        try {
            mediaPlayer?.stop()
            mediaPlayer?.release()
        } catch (_: Exception) {
        }
        mediaPlayer = null
        _uiState.update { it.copy(isPlaying = false) }
    }

    fun exportToUri(destUri: Uri) = viewModelScope.launch(Dispatchers.IO) {
        val srcPath = _uiState.value.finalMixPath ?: return@launch
        val srcFile = File(srcPath)
        if (!srcFile.exists()) return@launch
        try {
            getApplication<Application>().contentResolver.openOutputStream(destUri)?.use { out ->
                srcFile.inputStream().use { inp -> inp.copyTo(out) }
            }
            _uiState.update { it.copy(statusText = "Exported successfully!") }
            addLog("Saved output to user storage.")
        } catch (e: Exception) {
            _uiState.update { it.copy(statusText = "Export failed: ${e.message}") }
        }
    }

    private fun updateProgress(p: Float, status: String) {
        _uiState.update { it.copy(progress = p.coerceIn(0f, 1f), statusText = status) }
    }

    private fun addLog(msg: String) {
        _uiState.update { it.copy(logs = (it.logs + msg).takeLast(12)) }
    }

    private suspend fun copyUriToFile(uri: Uri, dest: File): Pair<File?, String> =
        withContext(Dispatchers.IO) {
            val cr = getApplication<Application>().contentResolver
            val name = queryDisplayName(uri) ?: dest.name
            try {
                cr.openInputStream(uri)?.use { inp ->
                    FileOutputStream(dest).use { out ->
                        inp.copyTo(out, bufferSize = 64 * 1024)
                    }
                }
                Pair(dest, name)
            } catch (e: Exception) {
                addLog("File import error: ${e.message}")
                Pair(null, name)
            }
        }

    private fun queryDisplayName(uri: Uri): String? {
        val cr = getApplication<Application>().contentResolver
        return cr.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }
    }

    override fun onCleared() {
        super.onCleared()
        recorder.stop()
        stopPlayback()
    }
}
