# SignBridge AI

**Two-way communication between American Sign Language and English, using a camera, a microphone and a signing avatar.**

![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch 1.12.1](https://img.shields.io/badge/PyTorch-1.12.1-EE4C2C?logo=pytorch&logoColor=white)
![MediaPipe 1.2.3](https://img.shields.io/badge/MediaPipe-1.2.3-0097A7)
![FastAPI 0.162.5](https://img.shields.io/badge/FastAPI-0.162.5-009688?logo=fastapi&logoColor=white)
![Status: research prototype](https://img.shields.io/badge/status-research%20prototype-lightgrey)

Many deaf and hard-of-hearing people use a sign language that most people around them do not understand. SignBridge AI is a local web app for short exchanges across that gap. It recognises signs from a webcam and speaks them as English, and it turns typed or spoken English into a sequence of signs.

It is intended for ASL users and the hearing people they talk to, and for researchers and students working on sign recognition. The vocabulary is 49 signs for everyday and medical situations.

> [!IMPORTANT]
> This is a research prototype, not an interpreter. It recognises **isolated signs** from a fixed vocabulary, not continuous signing, and its ASL phrases have **not yet been validated by a qualified signer**. Do not rely on it for medical, legal or emergency communication.

<p align="center">
  <img src="documentation/phase7/avatar_screens/HELLO.png" alt="The 3D avatar signing HELLO" width="420">
</p>

## Contents

- [Overview](#overview)
- [Feature status](#feature-status)
- [System architecture](#system-architecture)
- [Computer vision and data pipeline](#computer-vision-and-data-pipeline)
- [Deep learning models](#deep-learning-models)
- [Training strategy](#training-strategy)
- [Evaluation and results](#evaluation-and-results)
- [Confidence calibration](#confidence-calibration)
- [Technologies](#technologies)
- [Project structure](#project-structure)
- [Installation and setup](#installation-and-setup)
- [How to use](#how-to-use)
- [Testing](#testing)
- [Challenges and solutions](#challenges-and-solutions)
- [Future improvements](#future-improvements)
- [Team and credits](#team-and-credits)
- [License and dataset attribution](#license-and-dataset-attribution)

## Overview

| Direction | Input | Processing | Output |
|---|---|---|---|
| **ASL → English** | Webcam | Landmarks → sign segmentation → CNN1D → confidence check → sentence composition | English text and speech |
| **English → ASL** | Keyboard or microphone | Whisper (speech only) → phrase matching or word-by-word translation | Dictionary video or 3D avatar |

Learned models handle perception: MediaPipe finds body landmarks, a CNN1D classifies signs, and Whisper transcribes speech. A deterministic agent connects them. It applies confidence thresholds, asks for confirmation, and uses only signs that exist in the dictionary. An optional LLM can suggest one of the known phrases when the rules find no match. It cannot create signs, and the user must confirm its suggestion.

## Feature status

| Feature | Status |
|---|---|
| Recognition of 49 isolated ASL signs from a webcam | Implemented |
| Multi-sign sentences, with a pause of about 1 s between signs | Implemented |
| Spoken English output and speech input | Implemented |
| 32 phrases plus a word-by-word fallback | Implemented; ASL not validated |
| 3D avatar playback of all 49 signs | Implemented; experimental |
| Pepper's-ghost hologram page (pyramid or single sheet) | Software implemented; physical display not tested |
| Use from a phone on the same network | Implemented; tested over the PC's own network address, not on a phone |
| Facial expressions and other non-manual markers | Not implemented |
| Continuous sign language recognition | Not implemented |

## System architecture

```mermaid
flowchart TB
    subgraph UI["Browser UI"]
        CAM["Camera"]
        INP["Text or microphone"]
        CONF["Yes / No confirmation"]
        SPK["English text and speech"]
        PLAY["Dictionary video, 3D avatar or hologram"]
    end

    subgraph REC["Sign recognition"]
        LM["MediaPipe Holistic<br/>pose, hands, face"]
        SEG["Sign segmenter<br/>rest-based boundaries"]
        FEAT["Features<br/>normalise, fill gaps, 48 x 226"]
        CNN["CNN1D classifier<br/>49 signs"]
        CAL["Temperature scaling<br/>and thresholds"]
    end

    subgraph AGENT["Language and dialogue"]
        STT["Whisper base.en"]
        AG["Agent state machine"]
        MATCH["Phrase matcher and<br/>word-by-word fallback"]
        LLM["Optional LLM<br/>chooses a known phrase"]
        DB[("SQLite dictionary<br/>49 signs, 32 phrases")]
    end

    CAM -->|"JPEG frames, WebSocket"| LM --> SEG --> FEAT --> CNN --> CAL --> AG
    INP -->|"audio"| STT --> AG
    INP -->|"text"| AG
    AG <--> MATCH
    MATCH <--> DB
    AG <-.-> LLM
    AG <--> CONF
    AG -->|"sentence"| SPK
    AG -->|"sign sequence"| PLAY
```

| Component | Implementation |
|---|---|
| Transport | FastAPI serves the page and a WebSocket (`/ws`) for frames, audio and JSON messages. |
| Landmark detection | The server crops each frame to a 256 × 256 square and runs MediaPipe Holistic Landmarker. |
| Segmentation | A sign ends after 1 s without hand activity above a rest line, which is set relative to the shoulders. |
| Recognition | The live app calls the same feature functions that built the training set. |
| Dialogue | A state machine accepts, confirms or rejects each sign, then composes a sentence by longest phrase match. |
| Sign output | The agent emits a validated `sign_sequence` message, which the video player, avatar and hologram all use. |
| Speech output | The web app uses the browser's Web Speech API. The command-line tools use `pyttsx3`. |

Models run in a single worker thread, because MediaPipe, PyTorch and Whisper are not safe to share across threads here. By default the server listens on `127.0.0.1` only.

## Computer vision and data pipeline

### Datasets

The recogniser is trained on 49 isolated signs from two public datasets.

| Source | Clips | Signers | Signs covered | Train / Val / Test clips |
|---|---:|---:|---:|---:|
| [WLASL](https://dxli94.github.io/WLASL/) | 764 | 78 | 49 | 487 / 158 / 119 |
| [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) | 1,724 | 50 | 47 | 817 / 210 / 697 |
| **Total** | **2,488** | **128** | **49** | **1,304 / 368 / 816** |

Signer counts are summed per dataset, because the two datasets share no signer identifiers. `repeat` and `emergency` exist only in WLASL. Clips per sign range from 7 to 96, with a mean of 50.8.

<details>
<summary>Vocabulary (49 signs)</summary>

- **Everyday:** hello, thank you, help, hungry, thirsty, bathroom, name, meet, nice, good, morning, night, fine, understand, repeat, please, where, what, how, you, sorry, yes, no, again, your, need, want, not, water, eat, drink, bad, welcome
- **Medical:** hospital, doctor, nurse, medicine, sick, cough, headache, hurt, emergency, accident, vomit, stomach, breathe, dizzy, blood, heart

</details>

### Landmark extraction

[MediaPipe Holistic Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/holistic_landmarker) returns these landmarks for each frame:

| Part | Detected | Used by the classifier |
|---|---:|---|
| Pose | 33 | 7: nose, shoulders, elbows, wrists |
| Left and right hand | 21 each | All |
| Face | 478 | None |

Face landmarks are extracted and stored but not used. In an ablation on the earlier 24-sign vocabulary, removing them raised validation macro-F1 from 0.647 to 0.743.

Undetected parts are stored as `NaN`, so a missing hand is never confused with a real position.

### Feature engineering

1. **Body-relative position.** Coordinates are centred on the midpoint of the shoulders.
2. **Scale.** Coordinates are divided by the clip's median shoulder width. Hand shape is scaled separately, by the wrist-to-middle-knuckle distance.
3. **Rotation.** The clip is rotated by its median shoulder angle, which removes camera tilt.
4. **Missing landmarks.** Gaps are filled by linear interpolation. A hand detected in fewer than two frames is set to zero.
5. **Temporal resampling.** Each clip is resampled to 48 frames, whatever its length.

Each frame becomes a vector of **226 features**, so the model input is `(48, 226)`:

| Group | Pose | Hand location (L + R) | Hand shape (L + R) | Detection masks | Total |
|---|---:|---:|---:|---:|---:|
| Features | 14 | 42 + 42 | 63 + 63 | 2 | **226** |

The masks tell the model which hand positions were measured and which were filled in.

### Data augmentation

Six random variants of each training clip are generated from the raw landmarks, before normalisation. This gives 9,128 training sequences.

| Augmentation | Setting | Simulates |
|---|---|---|
| Mirroring | Probability 0.5; swaps left and right landmarks | Left-handed signers |
| Affine transform | Scale 0.90–1.12, rotation ±8°, shift ±0.04 | Camera distance, tilt and framing |
| Idle padding | Probability 0.5; up to 12 frames on each side | Late starts and stops |
| Hand dropout | Probability 0.5; hides 5–30% of hand frames | Hand-tracking failures |

Only training clips are augmented. Validation and test data must represent real recordings: altered copies there would measure performance on synthetic data and distort model selection.

### Signer-disjoint splitting

Every signer belongs to exactly one split. Otherwise, a model could score well by recognising a person's body and signing style instead of the sign.

- **ASL Citizen** keeps its official signer-disjoint split.
- **WLASL** uses a custom signer-grouped split, because its official split shares signers between partitions.
- The training notebook asserts that no signer ID appears in two splits.

One limit remains: nobody can check whether the same person appears in both datasets.

## Deep learning models

Three architectures were trained on identical data, features, augmentation, seeds and settings. All of them classify the pooled mean and maximum of their outputs over time.

| Model | Architecture | How it processes time | Main advantage | Role | Parameters | CPU time per clip |
|---|---|---|---|---|---:|---:|
| **CNN1D** | 3 Conv1D blocks; 128 channels, kernel 5, dilation 1, 2, 4 | Local motion patterns over a 29-frame receptive field | Built-in bias towards local movement; suits small datasets | **Production** | 322,225 | 1.2 ms |
| **BiGRU** | Linear projection to 128; one bidirectional GRU with 64 units per direction | Step by step, forwards and backwards | Models order with the fewest parameters | Recurrent comparison | 116,401 | 3.2 ms |
| **Transformer** | Width 96; 2 encoder layers, 4 heads, learned positions | Self-attention between all 48 frames | Direct long-range connections | Attention comparison | 185,617 | 1.0 ms |

CPU times cover the classifier only, not landmark detection.

**Why CNN1D is the production model:** it has the highest validation macro-F1, 0.856 against 0.810 for BiGRU and 0.805 for the Transformer. That gap is several times larger than the variation between seeds. It is the largest of the three, but at 1.2 ms per clip its cost is negligible. The choice used validation results only, and the test results show the same ranking.

## Training strategy

| Element | Setting |
|---|---|
| Standardisation | Mean and standard deviation from training data only; detection masks stay 0 or 1 |
| Optimiser | AdamW, learning rate 2e-3, weight decay 1e-3, batch size 32 |
| Learning rate schedule | Cosine annealing over 60 epochs |
| Regularisation | Label smoothing 0.1, dropout 0.4, input dropout 0.1, gradient clipping at 1.0 |
| Temporal augmentation | Random time stretch of ±20% per batch, plus Gaussian noise (σ = 0.05) |
| Early stopping | Patience of 15 epochs on validation macro-F1 |
| Repetition | Five random seeds per model |
| Model selection | Best validation macro-F1, for both the epoch and the seed |

Training runs with oneDNN disabled. With it enabled on the development CPU, the same seed gave different weights, and some seeds collapsed to uniform predictions. After disabling it, collapsed seeds fell from 2 of 5 to 0 of 5.

## Evaluation and results

Mean ± standard deviation over five seeds:

| Model | Validation Macro-F1 | ASL Citizen Test Accuracy | WLASL Test Accuracy | Overall Test Accuracy | Top-3 Accuracy |
|---|---:|---:|---:|---:|---:|
| **CNN1D** | **0.856 ± 0.012** | **0.903 ± 0.009** | **0.818 ± 0.017** | **0.890 ± 0.010** | **0.965 ± 0.005** |
| BiGRU | 0.810 ± 0.007 | 0.865 ± 0.013 | 0.748 ± 0.017 | 0.848 ± 0.014 | 0.943 ± 0.004 |
| Transformer | 0.805 ± 0.008 | 0.849 ± 0.002 | 0.733 ± 0.014 | 0.832 ± 0.003 | 0.928 ± 0.006 |

The deployed checkpoint is the CNN1D seed with the best validation score:

| Test data | Clips | Accuracy | 95% confidence interval | Macro-F1 | Top-3 |
|---|---:|---:|---:|---:|---:|
| ASL Citizen | 697 | 0.908 | 0.887–0.928 | 0.907 | 0.976 |
| WLASL | 119 | 0.840 | 0.773–0.899 | 0.814 | 0.941 |
| Overall | 816 | 0.898 | 0.876–0.919 | 0.862 | 0.971 |

- **Robustness.** Mirroring, ±10° rotation, ±15% scaling and 30% hand-frame loss each changed overall test accuracy by less than half a percentage point.
- **Main confusions.** `good` and `thank you` are confused most often: 9 errors in 29 test clips.

### Performance on new webcam users

The model was also tested on 192 webcam clips from two people who were new to ASL. These clips were never used for training or tuning.

| Metric | Result |
|---|---:|
| Top-1 accuracy | 0.568 (95% CI 0.50–0.64) |
| Top-3 accuracy | 0.766 |
| Wrong signs among those accepted without confirmation | 54 of 131 |

**This is much lower than the dataset results.** Both signers were learners, and one could see predictions while recording, so the sample does not represent fluent ASL users. Even so, dataset accuracy should not be read as real-world accuracy.

### Limitations of the results

- The WLASL test set has only 119 clips from 9 signers, so small differences are noise.
- ASL Citizen makes up 85% of the test clips and dominates the overall figure. Read the results per source.
- Some signs have too few test clips to judge: `emergency` has 1 and `repeat` has 2, and the model got none of them right.

## Confidence calibration

A softmax score is not automatically a reliable probability. This model was **under-confident**: it was right more often than its scores suggested.

**Temperature scaling** divides the logits by one value, `T`, fitted on validation data. It changes the confidence but never the predicted sign. **Expected Calibration Error (ECE)** measures the average gap between confidence and accuracy, so lower is better.

| ECE | Before | After |
|---|---:|---:|
| Validation | 0.198 | 0.051 |
| Test | 0.187 | 0.026 |

The calibrated confidence `p` selects one of three zones:

| Zone | Condition | Behaviour | Share of test clips | Accuracy in zone |
|---|---|---|---:|---:|
| **Accept** | `p ≥ 0.34` | The sign is used directly | 97.1% | 0.917 |
| **Confirm** | `0.20 ≤ p < 0.34` | The user is asked "Did you sign X?" | 2.2% | 0.278 |
| **Repeat** | `p < 0.20` | The user is asked to sign again | 0.7% | 0.333 |

Configuration: `temperature = 0.5985`, `high threshold = 0.34`, `low threshold = 0.20`. The high threshold is the lowest value that gives at least 95% accuracy among accepted signs on the ASL Citizen validation clips.

Uncertain predictions therefore trigger a question instead of silently entering the sentence. The 16 medical signs **always** require confirmation, whatever their confidence. As the webcam test shows, the high threshold does not transfer well to new signers, so users should still check the sentence.

## Technologies

| Category | Tools |
|---|---|
| Programming languages | Python 3.10, JavaScript, HTML, CSS, SQL |
| Computer vision | [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/guide) 1.2.3, [OpenCV](https://opencv.org/) 4.11 |
| Deep learning | [PyTorch](https://pytorch.org/) 1.12.1 |
| Data processing | NumPy, pandas, SciPy, scikit-learn, Matplotlib |
| Frontend | Single-page HTML/CSS/JavaScript, WebSocket, Web Speech API |
| Backend | [FastAPI](https://fastapi.tiangolo.com/), Uvicorn, SQLite, RapidFuzz |
| Speech processing | [OpenAI Whisper](https://github.com/openai/whisper) `base.en`, pyttsx3, sounddevice |
| Avatar and 3D | [three.js](https://threejs.org/) 0.187.0, [three-vrm](https://github.com/pixiv/three-vrm) 3.6.1, generated VRM 1.0 model |
| Optional LLM | Gemini, OpenAI or Anthropic API |
| Development tools | Git, Jupyter, headless Chrome for browser tests |

## Project structure

```text
SignBridge_AI/
├── backend/
│   ├── config.py            # Paths, vocabulary, active model selection
│   ├── agent/               # Dialogue state machine, phrase matcher, optional LLM
│   ├── avatar/              # Landmark-to-animation retargeting, avatar generator
│   ├── database/            # SQLite sign and phrase dictionary
│   ├── models/              # Checkpoints, calibration files, MediaPipe model
│   ├── recognition/         # Landmarks, features, augmentation, training,
│   │                        #   calibration, segmentation, inference
│   ├── server/              # FastAPI app and WebSocket sessions
│   │   ├── clip_cache/      # Dictionary clips (WebM)
│   │   └── static/          # Web UI, avatar player, hologram page, animations
│   ├── speech/              # Audio capture, speech-to-text, text-to-speech
│   └── translation/         # Word-by-word translation, signer review workflow
├── documentation/           # Saved metrics, figures and test reports by phase
├── scripts/                 # Tests, evaluation, demos and recording tools
├── PROJECT_STATUS.md        # Detailed development log
├── requirements.txt         # Dependencies to install
└── README.md
```

| File | Responsibility |
|---|---|
| `backend/recognition/preprocessing.py` | Builds the 226 features; shared by training and live inference |
| `backend/recognition/train.py` | Defines the three models and the training protocol |
| `backend/recognition/calibration.py` | Fits the temperature and thresholds |
| `backend/recognition/segmenter.py` | Splits the camera stream into isolated signs |
| `backend/agent/agent.py` | Manages both conversation directions |
| `backend/server/session.py` | Connects the models to each browser session |

## Installation and setup

### Requirements

- Windows 10 or 11. The app has been run only on the developer's Windows PC.
- Python 3.10. The pinned PyTorch version does not support newer Python releases.
- Google Chrome, a webcam and a microphone.
- Internet access for installation and the first start. No GPU is needed.

### 1. Clone the repository

```powershell
git clone https://github.com/toqamohamed72/SignBridge_AI.git
cd SignBridge_AI
```

### 2. Create the environment and install dependencies

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Use the `requirements.txt` in the project root. `backend/requirements.txt` is an older snapshot and is incomplete.

### 3. Check the model files

| File in `backend/models/` | Purpose | In the repository |
|---|---|---|
| `holistic_landmarker.task` | MediaPipe landmark model | Yes |
| `v5_cnn1d.pt` and `calibration_v5_cnn1d.json` | 49-sign CNN1D trained on WLASL only | Yes |
| `v6r_cnn1d.pt` and `calibration_v6r_cnn1d.json` | 49-sign CNN1D trained on both datasets | **No** |

> [!WARNING]
> **A fresh clone does not reproduce the results above.** They belong to `v6r_cnn1d`, which is not distributed because of the ASL Citizen license. Without it, the app automatically uses `v5_cnn1d`, which scores **0.706** on the WLASL test set and **0.627** on ASL Citizen, with its own calibration (`T = 0.643`, thresholds 0.68 and 0.20).

### 4. Configure the optional LLM

The app works without this step. To enable phrase suggestions, create a `.env` file in the project root:

```dotenv
GEMINI_API_KEY=your-key
GEMINI_MODEL=your-model-name
```

You can use `OPENAI_API_KEY` with `LLM_MODEL`, or `ANTHROPIC_API_KEY` with an optional `LLM_MODEL`. Sentences the rules cannot resolve are then sent to that provider. Never commit `.env`.

### 5. Run the application

```powershell
.venv\Scripts\python.exe -m backend.server
```

The browser opens `http://127.0.0.1:8000`. The first start downloads the Whisper model.

| Option | Effect |
|---|---|
| `--port 8080` | Use another port |
| `--no-browser` | Do not open the browser |
| `--lan` | Let a phone on the same network open the hologram page only |
| `--lan-chat` | Let phones use the whole app over HTTPS on port 8443; needs OpenSSL, included with Git for Windows |

The app has no login. Use the network options only on a network you trust.

### Datasets for training

**The datasets are not needed to run the app.** To retrain, request each dataset from its owner, then set the paths in `backend/config.py`: `VIDEOS_DIR` and `WLASL_JSON` for WLASL, `ASLC_ZIP` and `ASLC_VIDEOS_DIR` for ASL Citizen.

<details>
<summary>Build features, train and calibrate</summary>

These commands assume that landmarks have been extracted and `datasets/processed/splits_v4.csv` exists. The scripts for those steps are `backend/recognition/pipeline.py`, `backend/recognition/aslcitizen.py` and `scripts/make_splits_v*.py`; each documents its usage at the top. The data preparation has not been re-run from a clean clone.

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"   # train on the CPU, as in the reported runs

.venv\Scripts\python.exe -m backend.recognition.preprocessing --splits datasets\processed\splits_v4.csv --out datasets\processed_v4\feat_rot --rot-norm --aug-variants 6 --trim-datasets aslcitizen

.venv\Scripts\python.exe -m backend.recognition.train --arch cnn1d --seeds 5 --aug --groups pose lh_loc rh_loc lh_shape rh_shape masks --data-dir datasets\processed_v4\feat_rot --tag my_cnn1d

.venv\Scripts\python.exe -m backend.recognition.calibration --ckpt my_cnn1d.pt --data-dir datasets\processed_v4\feat_rot --acc-hi 0.95 --hi-source aslcitizen
```

Use `--arch bigru` or `--arch transformer` for the comparison models.

</details>

## How to use

**ASL → English**

1. Select **ASL → English**, click the camera button and allow camera access.
2. Keep your upper body and both hands in view.
3. Sign one word, then lower your hands for about a second. The panel shows the predicted sign, its confidence and the alternatives.
4. If the app asks "Did you sign …?", click **Yes** or **No**, or sign YES or NO.
5. Repeat for each word. After about 2 seconds of rest, or when you click **Finish sentence**, the English sentence appears and can be spoken aloud.

**English → ASL**

1. Select **English → ASL**, then type a sentence or click the microphone and speak.
2. A known phrase is signed directly. For other sentences, the app proposes a word-by-word sequence and asks you to confirm it.
3. The signs play as dictionary videos. Click **Show 3D avatar** to see the avatar instead, or make it the default in **Settings**.

If a sentence contains a word with no sign, the app rejects it instead of signing only part of it, because a partial translation could change the meaning. Word-by-word output follows English word order and is not ASL grammar.

**Hologram view.** Open it from **Settings**, or go to `/hologram`. It repeats each sign sequence on a black background for a Pepper's-ghost display.

<p align="center">
  <img src="documentation/phase7/hologram_pyramid_hello.png" alt="Hologram page with four views of the avatar for a pyramid display" width="560">
</p>

## Testing

These tests need no dataset, camera or microphone:

```powershell
$env:PYTHONIOENCODING = "utf-8"
.venv\Scripts\python.exe scripts\test_agent.py
.venv\Scripts\python.exe scripts\test_translation.py
.venv\Scripts\python.exe scripts\test_validation.py
```

Other scripts in `scripts/` test the server, browser UI, avatar, hologram, speech and network access. Some of them need Chrome, Windows speech voices or the local datasets. The latest recorded results are in [`PROJECT_STATUS.md`](PROJECT_STATUS.md).

## Challenges and solutions

| Challenge | Evidence | Solution |
|---|---|---|
| **Missing hand landmarks** | A hand was detected in only 43% of ASL Citizen frames and 71% of WLASL frames, including idle time | Interpolation, detection masks, hand dropout in training, and trimming of idle frames |
| **Differences between signers** | Body size, camera angle and handedness vary | Body-relative normalisation, mirroring, and signer-disjoint evaluation |
| **Different signing speeds** | Clips vary in length | Resampling to 48 frames and random time stretching |
| **Class imbalance** | 7 to 96 clips per sign | Macro-F1 for model selection, and a second dataset |
| **Generalisation across datasets** | The WLASL-only model scored 0.627 on ASL Citizen | Training on both sources and reporting each one separately |
| **Unreliable confidence** | Test ECE was 0.187 before calibration | Temperature scaling, three decision zones, and mandatory confirmation of medical signs |
| **Finding signs in a live stream** | Hand tracking can drop out for up to 0.92 s within one sign | Rest-based segmentation with a 1 s gap, measured on training data only |
| **Unstable training** | 2 of 5 seeds collapsed | Disabling oneDNN during training |

## Future improvements

These are **proposals, not implemented features**:

- **ASL validation.** Have a qualified signer review all phrases and signs. The review workflow already exists in `backend/translation/validation.py`.
- **Webcam adaptation.** Collect clips from fluent signers, with separate validation signers, and choose thresholds that suit live use.
- **Non-manual markers.** Model facial expressions and head movement, for both recognition and the avatar.
- **Continuous recognition.** Remove the need to pause between signs.
- **Larger vocabulary.** Add signs with enough examples, and fingerspelling for names.
- **Portability.** Test on other computers, operating systems and browsers, then package the app.
- **Physical hologram.** Test the display with a real pyramid or glass sheet.

## Team and credits

**Author:** Toqa Mohamed Fathy, AI Engineering student, New Ismailia National University, Egypt. GitHub: [@toqamohamed72](https://github.com/toqamohamed72)

SignBridge AI builds on the WLASL and ASL Citizen datasets, and on MediaPipe, PyTorch, Whisper, FastAPI, three.js and three-vrm. Thanks to the signers whose recordings made these datasets possible.

## License and dataset attribution

**Project code.** No license file has been added yet, so no permission to reuse the code is granted by default. The bundled three.js and three-vrm files are under the MIT License; their license files are in `backend/server/static/vendor/`.

**Datasets.** This project does not own the datasets and grants no rights to them. Obtain them from their owners and follow their terms.

| Dataset | Terms | How this project handles it |
|---|---|---|
| [WLASL](https://dxli94.github.io/WLASL/) | Computational Use of Data Agreement (C-UDA); academic and computational use only, no commercial use | The full dataset is not included. The dictionary clips in `clip_cache/` and the avatar animations derive from WLASL and stay under its terms. |
| [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/) | Microsoft Research license; non-commercial research only, no redistribution of the data or modified versions | No videos, landmarks or features are included. The model trained on this dataset is withheld as a precaution. |

**References**

- D. Li, C. Rodriguez, X. Yu, H. Li. [Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset and Methods Comparison](https://arxiv.org/abs/1910.11006). WACV 2020.
- A. Desai et al. [ASL Citizen: A Community-Sourced Dataset for Advancing Isolated Sign Language Recognition](https://arxiv.org/abs/2304.05934). NeurIPS 2023, Datasets and Benchmarks Track.
