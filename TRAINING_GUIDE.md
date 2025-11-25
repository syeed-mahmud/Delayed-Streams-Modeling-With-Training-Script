# Kyutai TTS Fine-tuning Guide

This guide explains how to prepare your dataset and fine-tune the Kyutai TTS model using the provided scripts.

## How it Works (Fine-tuning)

The provided scripts are designed for **fine-tuning**, which means they start with the powerful, pre-trained Kyutai TTS model and adjust it to your new data. You are **not** training from scratch.

*   **Loads Pre-trained Weights:** The script downloads and loads the official Kyutai model from Hugging Face.
*   **Freezes the "Ears" (Mimi):** The audio codec (Mimi) is frozen so it retains its ability to understand and encode audio.
*   **Trains the "Brain" (LM):** Only the Language Model (LM) weights are updated. This allows the model to learn your new voice or language while keeping its general speech understanding.

## 1. Dataset Preparation

To train the model, you need a dataset consisting of paired audio and text files.

### Directory Structure
Create a main folder for your dataset (e.g., `my_dataset`), and inside it, create two subfolders: `audio` and `text`.

```text
my_dataset/
├── audio/
│   ├── sample_001.wav
│   ├── sample_002.wav
│   └── sample_003.mp3
└── text/
    ├── sample_001.txt
    ├── sample_002.txt
    └── sample_003.txt
```

### File Naming Rules
*   **Matching Basenames:** The audio file and its corresponding text file **must have the exact same name** (ignoring the extension).
    *   ✅ `interview_clip.wav` matches `interview_clip.txt`
    *   ❌ `interview_clip.wav` will NOT match `interview_clip_transcript.txt`
*   **Extensions:**
    *   Audio: `.wav` or `.mp3`
    *   Text: `.txt`

### Content Guidelines
*   **Audio Quality:**
    *   **Single Speaker:** The dataset should contain the voice of a single speaker.
    *   **Short Clips:** Aim for clips between **5 to 15 seconds**. Clips longer than 30 seconds may degrade alignment accuracy.
    *   **Trim Silence:** Remove long periods of silence at the beginning and end of your audio clips.
*   **Text Quality:**
    *   **Verbatim:** The text must match the spoken audio exactly.
    *   **Format:** Plain text, UTF-8 encoding.

### How Much Data? (For Bangla/New Languages)
Since you are training on a new language (Bangla) that the model wasn't originally trained on:
*   **Minimum (Proof of Concept):** **1-2 hours**. The model will start to speak Bangla but might sound robotic or have a heavy foreign accent.
*   **Recommended (Good Quality):** **10-20 hours**. This is needed for the model to learn the proper pronunciation and prosody of the new language.
*   **Professional:** **50+ hours**.

*Note: Our test showed the tokenizer supports Bangla via byte-fallback. This means the model has to learn the language "from scratch" phonetically, so more data is better.*

### How to get Emotional/Natural Voice?
The model is a **mimic**. It will sound exactly like your dataset.
*   **Robotic Dataset = Robotic Output:** If your training audio is a person reading a book in a flat, boring voice, the model will sound robotic.
*   **Emotional Dataset = Emotional Output:** If you want the model to sound happy, sad, or excited, **your training audio must have those emotions**.
    *   **Tip:** Use audio from movies, dramas, or expressive storytelling (like YouTube vlogs) rather than news broadcasts or audiobooks.

### Should I use tags like `<laugh>` or `<cough>`?
**No.** For this specific fine-tuning setup, **do not use tags**.
*   **Why?** The training script uses a "heuristic alignment" (it guesses where words are). If you add tags like `<laugh>`, the script might align them incorrectly to a silent part or a spoken word, confusing the model.
*   **What to do instead:** Just let the **emotion in the voice** do the work. If the speaker laughs while saying "Hello", just write "Hello". The model will learn that "Hello" said in that specific way includes a laugh.

### Automatic Preprocessing
The training scripts automatically handle the following technical requirements, so you don't need to do them manually:
*   **Resampling:** Converts audio to the required **24kHz**.
*   **Mono Mixing:** Converts stereo audio to mono.
*   **Volume Normalization:** Normalizes audio volume.
*   **Text Cleaning:** Removes common punctuation to improve alignment.

---

## 2. How to Train

You have two options for training: using the command-line script or the Jupyter Notebook.

### Option A: Using the Python Script (`scripts/train_tts.py`)

This is best for running long training jobs in a terminal.

1.  **Open your terminal** (e.g., PowerShell, Command Prompt, or Terminal).
2.  **Navigate** to the project root directory.
3.  **Run the command:**

```bash
python scripts/train_tts.py --audio-dir "path/to/my_dataset/audio" --text-dir "path/to/my_dataset/text" --out-dir "checkpoints" --epochs 50
```

**Arguments:**
*   `--audio-dir`: Path to your audio folder.
*   `--text-dir`: Path to your text folder.
*   `--out-dir`: Where to save the trained model checkpoints (default: `checkpoints`).
*   `--epochs`: Number of training epochs (default: 10).
*   `--batch-size`: Number of samples per batch (default: 4). Lower this if you run out of GPU memory.

### Option B: Using the Jupyter Notebook (`train_tts.ipynb`)

This is best for experimentation and visualizing progress.

1.  **Open VS Code** or Jupyter Lab.
2.  **Open** the `train_tts.ipynb` file.
3.  **Edit the Configuration Cell:**
    ```python
    # --- CONFIGURATION ---
    AUDIO_DIR = "path/to/my_dataset/audio"  # <--- Update this path
    TEXT_DIR = "path/to/my_dataset/text"    # <--- Update this path
    ```
4.  **Run all cells** to start training.

---

## 3. Requirements

Ensure you have the necessary Python packages installed:

```bash
pip install moshi torch torchaudio sphn tqdm
```

**Hardware:** A GPU (NVIDIA CUDA) is highly recommended for training. Training on CPU will be extremely slow.
