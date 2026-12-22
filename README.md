# VoiceMimic Studio (Offline Android AI Singing & Voice Converter)

A native, tablet-first Android app (Kotlin + Jetpack Compose + ONNX Runtime + FFmpegKit) that converts your recorded singing or full songs into another person's voice **100% offline on-device**.

## Features
- **Full-Song Support (No 60-Second Cap):** Processes arbitrarily long songs in overlapping chunks with smooth raised-cosine crossfades.
- **Built-In Singing Recorder:** Record vocals directly on your tablet with a live volume meter, or pick any MP3/WAV/M4A/FLAC file.
- **Optional On-Device Vocal Separation:** Load `UVR-MDX-NET-Voc_FT.onnx` to automatically split full songs into vocals + instrumental and remix the converted voice back over the original music.
- **Dual Pitch Tracking:** Supports studio-grade `rmvpe.onnx`, plus a built-in pure-Kotlin **YIN pitch detector** fallback if you don't load RMVPE.
- **Universal RVC ONNX Support:** Auto-detects both `w-okada/voice-changer` ONNX exports (`feats/p_len/pitch/pitchf/sid`) and standard RVC WebUI ONNX exports (`phone/phone_lengths/pitch/pitchf/ds/rnd`).
- **Studio Mixer & Export:** Adjust pitch shift (`-12` to `+12` semitones), vocal/music volume balance, subtle studio reverb, and export as 320kbps MP3, M4A, or WAV.

---

## Build the APK Without a PC (Using GitHub Actions on Your Tablet)
1. Create a new (public or private) repository on GitHub from your tablet browser.
2. Unzip `VoiceMimicStudio_Android.zip` and upload all files (including the `.github/workflows/build-apk.yml` folder) to your repository.
3. Open the **Actions** tab in your GitHub repository -> click **Build VoiceMimic Studio APK** -> **Run workflow**.
4. Wait ~3-4 minutes for the green checkmark.
5. Scroll to **Artifacts** at the bottom of the run and download `VoiceMimicStudio-debug-apk` -> unzip -> install `app-debug.apk` on your tablet!

---

## Required ONNX Models (Download Once, Run Offline Forever)
Inside the app, tap **Load** to point to these `.onnx` files stored on your tablet:
1. **Target Singer Voice (`.onnx`)** *(Required)*: Any RVC v1/v2 voice model exported to `.onnx` (from Hugging Face RVC-ONNX packs or exported from `.pth` via w-okada voice-changer / RVC WebUI).
2. **ContentVec / HuBERT (`content_vec_500.onnx`)** *(Required)*: Standard RVC audio feature extractor from Hugging Face (`w-okada/voice-changer` / `lj1995/VoiceConversionWebUI`).
3. **RMVPE (`rmvpe.onnx`)** *(Optional)*: Best pitch accuracy for singing. If left empty, the app automatically uses its built-in YIN pitch tracker.
4. **UVR-MDX-NET (`UVR-MDX-NET-Voc_FT.onnx`)** *(Optional)*: Only needed if you want to split vocals out of a song that already has background music.
