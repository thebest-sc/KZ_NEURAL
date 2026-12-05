# KZ Neural

A lightweight character-level Transformer AI built from scratch using Python and PyTorch.

KZ Neural is an experimental AI project designed to generate text by learning character patterns from training data. It runs locally on your computer without requiring an internet connection or cloud APIs.

## Features

- Character-level Transformer architecture
- Local text generation
- Trainable with custom datasets
- User-provided training examples
- Conversation logging
- Simple graphical interface built with Tkinter
- Automatic model checkpoint backup

## Project Structure

```text
KZ-Neural/
│
├── model.py
├── train.py
├── chat.py
├── gui.py
│
├── dataset.txt
├── learning_data.txt
├── conversation_log.txt
│
├── kz_neural.pth
└── README.md
```

## Requirements

- Python 3.12 or newer
- PyTorch

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/KZ-Neural.git
```

Open the project folder:

```bash
cd KZ-Neural
```

Install PyTorch:

```bash
pip install torch
```

## Usage
first of all paste this command to powershell

```powershell
cd "$env:USERPROFILE\Desktop\KZ_NEURAL"
```

Start the graphical interface:

```bash
python gui.py
```

Or start the terminal version:

```bash
python chat.py
```

## Training

You can train KZ Neural using your own examples.

Add training pairs to `dataset.txt` or `learning_data.txt`:

```text
Kullanıcı: Merhaba!
KZ Neural: Merhaba! Ben KZ Neural.

Kullanıcı: Nasılsın?
KZ Neural: İyiyim, teşekkür ederim!
```

Start training:

```bash
python train.py
```

The model will be saved as `kz_neural.pth`.

An existing checkpoint is backed up as `kz_neural_backup.pth` before being replaced.

**Note:** Training currently starts a new model rather than continuing from existing model weights.

## Community Learning

Community-driven learning is a planned feature.

The goal is to allow contributors to share training examples and help improve KZ Neural.

Planned features:

- Shared community dataset
- Reviewed training contributions
- Community dataset updates
- Collaborative model development

## Important Notes

- KZ Neural is an experimental project.
- It is a small model trained from scratch.
- Its responses may be incorrect or contain meaningless text.
- Training quality depends heavily on the dataset.
- It does not have the capabilities of large pretrained language models.


**KZ Neural — Built from scratch, improved by the community.**
the first words  **"Ben küçük bir yabir yay yal"     -KZ_NEURAL**
