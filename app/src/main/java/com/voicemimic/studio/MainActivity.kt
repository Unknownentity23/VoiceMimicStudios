package com.voicemimic.studio

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AudioFile
import androidx.compose.material.icons.filled.GraphicEq
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.MusicNote
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Save
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.lifecycle.viewmodel.compose.viewModel
import com.voicemimic.studio.ui.PreviewTrack
import com.voicemimic.studio.ui.StudioUiState
import com.voicemimic.studio.ui.StudioViewModel

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            val colors = darkColorScheme(
                primary = Color(0xFF7C4DFF),
                secondary = Color(0xFF00E5FF),
                background = Color(0xFF0D0F14),
                surface = Color(0xFF161922),
                surfaceVariant = Color(0xFF202533),
                onPrimary = Color.White,
                onBackground = Color(0xFFECEFF4),
                onSurface = Color(0xFFECEFF4)
            )
            MaterialTheme(colorScheme = colors) {
                VoiceMimicStudioScreen()
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun VoiceMimicStudioScreen(vm: StudioViewModel = viewModel()) {
    val state by vm.uiState.collectAsState()
    val context = LocalContext.current

    val pickSourceAudio = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        uri?.let { vm.importInputAudio(it) }
    }
    val pickBackingAudio = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        uri?.let { vm.importBackingTrack(it) }
    }
    val pickVoiceModel = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        uri?.let { vm.importModel("voice", it) }
    }
    val pickHubertModel = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        uri?.let { vm.importModel("hubert", it) }
    }
    val pickRmvpeModel = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        uri?.let { vm.importModel("rmvpe", it) }
    }
    val pickMdxModel = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        uri?.let { vm.importModel("mdx", it) }
    }
    val exportLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("audio/*")
    ) { uri ->
        uri?.let { vm.exportToUri(it) }
    }
    val micPermissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) vm.toggleRecording()
    }

    fun handleRecordClick() {
        val granted = ContextCompat.checkSelfPermission(
            context, Manifest.permission.RECORD_AUDIO
        ) == PackageManager.PERMISSION_GRANTED
        if (granted) vm.toggleRecording() else micPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Default.GraphicEq, contentDescription = null, tint = Color(0xFF00E5FF))
                        Spacer(Modifier.width(10.dp))
                        Column {
                            Text("VoiceMimic Studio", fontWeight = FontWeight.Bold, fontSize = 19.sp)
                            Text("Offline RVC Song & Voice Converter", fontSize = 12.sp, color = Color(0xFF9AA3B2))
                        }
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = Color(0xFF12151D))
            )
        },
        containerColor = Color(0xFF0D0F14)
    ) { padding ->
        BoxWithConstraints(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(16.dp)
        ) {
            val isTabletWide = maxWidth >= 820.dp

            if (isTabletWide) {
                Row(
                    modifier = Modifier.fillMaxSize(),
                    horizontalArrangement = Arrangement.spacedBy(16.dp)
                ) {
                    Column(
                        modifier = Modifier
                            .weight(1f)
                            .verticalScroll(rememberScrollState()),
                        verticalArrangement = Arrangement.spacedBy(14.dp)
                    ) {
                        SourceAndRecorderCard(
                            state = state,
                            onPickSong = { pickSourceAudio.launch(arrayOf("audio/*", "video/*")) },
                            onRecordClick = ::handleRecordClick,
                            onPickBacking = { pickBackingAudio.launch(arrayOf("audio/*")) },
                            onClearBacking = { vm.clearBackingTrack() }
                        )
                        ModelsCard(
                            state = state,
                            onPickVoice = { pickVoiceModel.launch(arrayOf("*/*")) },
                            onPickHubert = { pickHubertModel.launch(arrayOf("*/*")) },
                            onPickRmvpe = { pickRmvpeModel.launch(arrayOf("*/*")) },
                            onPickMdx = { pickMdxModel.launch(arrayOf("*/*")) }
                        )
                    }
                    Column(
                        modifier = Modifier
                            .weight(1f)
                            .verticalScroll(rememberScrollState()),
                        verticalArrangement = Arrangement.spacedBy(14.dp)
                    ) {
                        ControlsAndMixCard(state = state, vm = vm)
                        RenderAndPreviewCard(
                            state = state,
                            vm = vm,
                            onExport = { exportLauncher.launch("VoiceMimic_Cover.${state.exportFormat}") }
                        )
                    }
                }
            } else {
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    SourceAndRecorderCard(
                        state = state,
                        onPickSong = { pickSourceAudio.launch(arrayOf("audio/*", "video/*")) },
                        onRecordClick = ::handleRecordClick,
                        onPickBacking = { pickBackingAudio.launch(arrayOf("audio/*")) },
                        onClearBacking = { vm.clearBackingTrack() }
                    )
                    ModelsCard(
                        state = state,
                        onPickVoice = { pickVoiceModel.launch(arrayOf("*/*")) },
                        onPickHubert = { pickHubertModel.launch(arrayOf("*/*")) },
                        onPickRmvpe = { pickRmvpeModel.launch(arrayOf("*/*")) },
                        onPickMdx = { pickMdxModel.launch(arrayOf("*/*")) }
                    )
                    ControlsAndMixCard(state = state, vm = vm)
                    RenderAndPreviewCard(
                        state = state,
                        vm = vm,
                        onExport = { exportLauncher.launch("VoiceMimic_Cover.${state.exportFormat}") }
                    )
                }
            }
        }
    }
}

@Composable
private fun SourceAndRecorderCard(
    state: StudioUiState,
    onPickSong: () -> Unit,
    onRecordClick: () -> Unit,
    onPickBacking: () -> Unit,
    onClearBacking: () -> Unit
) {
    StudioCard(title = "1. Song or Your Singing", icon = Icons.Default.MusicNote) {
        Text(
            text = state.inputAudioName,
            color = if (state.inputAudioPath != null) Color(0xFF00E5FF) else Color(0xFF9AA3B2),
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            fontSize = 14.sp
        )
        Spacer(Modifier.height(10.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Button(
                onClick = onPickSong,
                enabled = !state.isProcessing && !state.isRecording,
                modifier = Modifier.weight(1f)
            ) {
                Icon(Icons.Default.AudioFile, contentDescription = null)
                Spacer(Modifier.width(6.dp))
                Text("Pick Song / Vocal")
            }
            Button(
                onClick = onRecordClick,
                enabled = !state.isProcessing,
                colors = ButtonDefaults.buttonColors(
                    containerColor = if (state.isRecording) Color(0xFFE53935) else Color(0xFF283044)
                ),
                modifier = Modifier.weight(1f)
            ) {
                Icon(if (state.isRecording) Icons.Default.Stop else Icons.Default.Mic, contentDescription = null)
                Spacer(Modifier.width(6.dp))
                Text(if (state.isRecording) "Stop (${"%.1f".format(state.recordSeconds)}s)" else "Record Singing")
            }
        }
        if (state.isRecording) {
            Spacer(Modifier.height(8.dp))
            LinearProgressIndicator(
                progress = { (state.recordRms * 3.5f).coerceIn(0f, 1f) },
                modifier = Modifier.fillMaxWidth().height(6.dp),
                color = Color(0xFFFF5252)
            )
        }
        Spacer(Modifier.height(12.dp))
        Text("Optional Karaoke / Backing Music:", fontSize = 12.sp, color = Color(0xFF9AA3B2))
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            modifier = Modifier.padding(top = 4.dp)
        ) {
            OutlinedButton(
                onClick = onPickBacking,
                enabled = !state.isProcessing,
                modifier = Modifier.weight(1f)
            ) {
                Text(state.backingTrackName, maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
            if (state.backingTrackPath != null) {
                OutlinedButton(onClick = onClearBacking, enabled = !state.isProcessing) {
                    Text("Clear")
                }
            }
        }
    }
}

@Composable
private fun ModelsCard(
    state: StudioUiState,
    onPickVoice: () -> Unit,
    onPickHubert: () -> Unit,
    onPickRmvpe: () -> Unit,
    onPickMdx: () -> Unit
) {
    StudioCard(title = "2. Offline ONNX Models", icon = Icons.Default.Tune) {
        ModelSlotRow(
            label = "Target Singer Voice (.onnx) *",
            value = state.voiceModelName,
            subtext = state.voiceModelMetaText,
            loaded = state.voiceModelPath != null,
            enabled = !state.isProcessing,
            onClick = onPickVoice
        )
        ModelSlotRow(
            label = "ContentVec / HuBERT (.onnx) *",
            value = state.hubertModelName,
            subtext = "",
            loaded = state.hubertModelPath != null,
            enabled = !state.isProcessing,
            onClick = onPickHubert
        )
        ModelSlotRow(
            label = "RMVPE Pitch Extractor (.onnx)",
            value = state.rmvpeModelName,
            subtext = "",
            loaded = state.rmvpeModelPath != null,
            enabled = !state.isProcessing,
            onClick = onPickRmvpe
        )
        ModelSlotRow(
            label = "UVR-MDX-NET Vocal Splitter (.onnx)",
            value = state.mdxModelName,
            subtext = "",
            loaded = state.mdxModelPath != null,
            enabled = !state.isProcessing,
            onClick = onPickMdx
        )
    }
}

@Composable
private fun ModelSlotRow(
    label: String,
    value: String,
    subtext: String,
    loaded: Boolean,
    enabled: Boolean,
    onClick: () -> Unit
) {
    Column(modifier = Modifier.padding(vertical = 5.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f).padding(end = 8.dp)) {
                Text(label, fontSize = 12.sp, color = Color(0xFFB4BDCB), fontWeight = FontWeight.Medium)
                Text(
                    value,
                    fontSize = 13.sp,
                    color = if (loaded) Color(0xFF69F0AE) else Color(0xFF8C96A8),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                if (subtext.isNotEmpty()) {
                    Text(subtext, fontSize = 11.sp, color = Color(0xFF00E5FF))
                }
            }
            OutlinedButton(onClick = onClick, enabled = enabled) {
                Text(if (loaded) "Change" else "Load")
            }
        }
    }
}

@Composable
private fun ControlsAndMixCard(state: StudioUiState, vm: StudioViewModel) {
    StudioCard(title = "3. Singing & Mix Controls", icon = Icons.Default.Tune) {
        Text(
            "Pitch Shift (Semitones): ${if (state.pitchShift > 0) "+${state.pitchShift}" else state.pitchShift}",
            fontWeight = FontWeight.SemiBold,
            fontSize = 14.sp
        )
        Slider(
            value = state.pitchShift.toFloat(),
            onValueChange = { vm.setPitchShift(it.toInt()) },
            valueRange = -12f..12f,
            steps = 23,
            enabled = !state.isProcessing
        )
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf(-12 to "F → M (-12)", 0 to "Same (0)", 12 to "M → F (+12)").forEach { (semi, txt) ->
                FilterChip(
                    selected = state.pitchShift == semi,
                    onClick = { vm.setPitchShift(semi) },
                    label = { Text(txt, fontSize = 12.sp) }
                )
            }
        }

        Spacer(Modifier.height(10.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text("Separate Vocals from Full Song", fontSize = 14.sp, fontWeight = FontWeight.Medium)
                Text(
                    if (state.mdxModelPath != null) "Uses loaded MDX-Net ONNX splitter"
                    else "Load MDX-Net model first to enable",
                    fontSize = 11.sp,
                    color = Color(0xFF9AA3B2)
                )
            }
            Switch(
                checked = state.separateVocals && state.mdxModelPath != null,
                onCheckedChange = { vm.setSeparateVocals(it) },
                enabled = state.mdxModelPath != null && !state.isProcessing
            )
        }

        Spacer(Modifier.height(8.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text("Studio Vocal Reverb (Blends with music)", fontSize = 14.sp)
            Switch(
                checked = state.addStudioReverb,
                onCheckedChange = { vm.setAddReverb(it) },
                enabled = !state.isProcessing
            )
        }

        Spacer(Modifier.height(8.dp))
        Text("Converted Vocal Volume: ${(state.vocalGain * 100).toInt()}%", fontSize = 13.sp)
        Slider(
            value = state.vocalGain,
            onValueChange = { vm.setVocalGain(it) },
            valueRange = 0.2f..2.0f,
            enabled = !state.isProcessing
        )

        Text("Instrumental Volume: ${(state.instrumentalGain * 100).toInt()}%", fontSize = 13.sp)
        Slider(
            value = state.instrumentalGain,
            onValueChange = { vm.setInstrumentalGain(it) },
            valueRange = 0.0f..1.5f,
            enabled = !state.isProcessing
        )

        Spacer(Modifier.height(6.dp))
        Text("Model Sample Rate & Export Format", fontSize = 12.sp, color = Color(0xFF9AA3B2))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 4.dp)) {
            listOf(0 to "Auto SR", 40000 to "40k", 48000 to "48k").forEach { (sr, txt) ->
                FilterChip(
                    selected = state.sampleRateOverride == sr,
                    onClick = { vm.setSampleRateOverride(sr) },
                    label = { Text(txt, fontSize = 12.sp) }
                )
            }
            Spacer(Modifier.width(8.dp))
            listOf("mp3", "m4a", "wav").forEach { fmt ->
                FilterChip(
                    selected = state.exportFormat == fmt,
                    onClick = { vm.setExportFormat(fmt) },
                    label = { Text(fmt.uppercase(), fontSize = 12.sp) }
                )
            }
        }
    }
}

@Composable
private fun RenderAndPreviewCard(
    state: StudioUiState,
    vm: StudioViewModel,
    onExport: () -> Unit
) {
    StudioCard(title = "4. Generate & Preview", icon = Icons.Default.GraphicEq) {
        Button(
            onClick = { vm.runConversionPipeline() },
            enabled = !state.isProcessing,
            modifier = Modifier.fillMaxWidth().height(52.dp),
            colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF7C4DFF))
        ) {
            Text(
                if (state.isProcessing) "Converting Song Offline..." else "Generate AI Voice Cover",
                fontWeight = FontWeight.Bold,
                fontSize = 16.sp
            )
        }

        Spacer(Modifier.height(10.dp))
        Text(state.statusText, fontSize = 13.sp, color = Color(0xFFECEFF4))
        if (state.isProcessing || state.progress > 0f) {
            Spacer(Modifier.height(6.dp))
            LinearProgressIndicator(
                progress = { state.progress },
                modifier = Modifier.fillMaxWidth().height(7.dp),
                color = Color(0xFF00E5FF)
            )
        }

        if (state.finalMixPath != null) {
            Spacer(Modifier.height(14.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilterChip(
                    selected = state.activePreview == PreviewTrack.FINAL_MIX,
                    onClick = { vm.selectPreviewTrack(PreviewTrack.FINAL_MIX) },
                    label = { Text("Final Song") }
                )
                FilterChip(
                    selected = state.activePreview == PreviewTrack.CONVERTED_VOCALS,
                    onClick = { vm.selectPreviewTrack(PreviewTrack.CONVERTED_VOCALS) },
                    label = { Text("AI Vocals") }
                )
                FilterChip(
                    selected = state.activePreview == PreviewTrack.ORIGINAL,
                    onClick = { vm.selectPreviewTrack(PreviewTrack.ORIGINAL) },
                    label = { Text("Original") }
                )
            }
            Spacer(Modifier.height(8.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                Button(
                    onClick = { vm.togglePlayback() },
                    modifier = Modifier.weight(1f),
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF00BFA5))
                ) {
                    Icon(if (state.isPlaying) Icons.Default.Stop else Icons.Default.PlayArrow, null)
                    Spacer(Modifier.width(6.dp))
                    Text(if (state.isPlaying) "Stop" else "Play Preview")
                }
                OutlinedButton(
                    onClick = onExport,
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Default.Save, null)
                    Spacer(Modifier.width(6.dp))
                    Text("Save ${state.exportFormat.uppercase()}")
                }
            }
        }

        if (state.logs.isNotEmpty()) {
            Spacer(Modifier.height(12.dp))
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(Color(0xFF090B10), RoundedCornerShape(8.dp))
                    .padding(10.dp)
            ) {
                Column {
                    state.logs.forEach { line ->
                        Text(
                            text = "> $line",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp,
                            color = Color(0xFF8BE9FD)
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun StudioCard(
    title: String,
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    content: @Composable () -> Unit
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(16.dp),
        colors = CardDefaults.cardColors(containerColor = Color(0xFF161922))
    ) {
        Column(modifier = Modifier.padding(16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(icon, contentDescription = null, tint = Color(0xFF7C4DFF))
                Spacer(Modifier.width(8.dp))
                Text(title, fontWeight = FontWeight.Bold, fontSize = 16.sp)
            }
            Spacer(Modifier.height(12.dp))
            content()
        }
    }
}
