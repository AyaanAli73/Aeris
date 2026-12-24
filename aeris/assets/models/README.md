# AERIS Hand Landmarker Model Asset

This directory stores the local MediaPipe Tasks model bundle used in Phase 3+.
AERIS never downloads this file silently at startup; it must be placed here as
an explicit setup step.

## Recorded Asset Metadata

- **Model name:** MediaPipe Hand Landmarker (`float16`, v1)
- **File path:** `aeris/assets/models/hand_landmarker.task`
- **Source URL:** `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`
- **License / Attribution:** Apache License 2.0 (Google AI Edge / MediaPipe)
- **Size (bytes):** `7819105`
- **SHA-256:** `FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1`

## Explicit Setup Command (Windows PowerShell)

```powershell
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" `
  -OutFile ".\aeris\assets\models\hand_landmarker.task" `
  -UseBasicParsing
Get-FileHash -LiteralPath ".\aeris\assets\models\hand_landmarker.task" -Algorithm SHA256
```
