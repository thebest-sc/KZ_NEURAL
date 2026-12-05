
import random
import shutil
from pathlib import Path

import torch
import torch.nn as nn

from model import KZNeural


# ==========================================
# KZ NEURAL TRAINING v0.4.1
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILES = [
    BASE_DIR / "dataset.txt",
    BASE_DIR / "learning_data.txt"
]

CHECKPOINT_PATH = BASE_DIR / "kz_neural.pth"
BACKUP_PATH = BASE_DIR / "kz_neural_backup.pth"

DEVICE = torch.device("cpu")

BLOCK_SIZE = 128
BATCH_SIZE = 8
EPOCHS = 500
LEARNING_RATE = 0.001


# ==========================================
# VERİLERİ OKU
# ==========================================

def load_examples():

    examples = []

    for file_path in DATA_FILES:

        if not file_path.exists():
            continue

        lines = file_path.read_text(
            encoding="utf-8"
        ).splitlines()

        question = None

        for line in lines:

            line = line.strip()

            if line.startswith("Kullanıcı:"):

                question = line[len("Kullanıcı:"):].strip()

            elif line.startswith("KZ Neural:") and question is not None:

                answer = line[len("KZ Neural:"):].strip()

                if question and answer:
                    examples.append((question, answer))

                question = None

    return examples


# ==========================================
# ÖRNEKLERİ YÜKLE
# ==========================================

examples = load_examples()

if not examples:

    raise RuntimeError(
        "Eğitim verisi bulunamadı! "
        "dataset.txt dosyanı kontrol et."
    )

print(f"Toplam örnek: {len(examples)}")


# ==========================================
# TAM EĞİTİM METİNLERİNİ OLUŞTUR
# ==========================================

training_texts = []

for question, answer in examples:

    prompt = (
        f"Kullanıcı: {question}\n"
        "KZ Neural:"
    )

    full_text = (
        prompt
        + " "
        + answer
        + "\n"
    )

    training_texts.append(
        (prompt, full_text)
    )


# ==========================================
# KARAKTER SÖZLÜĞÜ
# ==========================================

all_text = ""

for prompt, full_text in training_texts:
    all_text += full_text

# Modelin prompt içinde kullanacağı karakterleri de ekle
all_text += "Kullanıcı: KZ Neural:\n "

chars = sorted(set(all_text))

stoi = {
    char: index
    for index, char in enumerate(chars)
}

itos = {
    index: char
    for char, index in stoi.items()
}

vocab_size = len(chars)

print(f"Karakter sayısı: {vocab_size}")


# ==========================================
# TOKENLARA ÇEVİR
# ==========================================

training_examples = []

for prompt, full_text in training_texts:

    ids = [
        stoi[char]
        for char in full_text
    ]

    prompt_length = len(prompt)

    ids = ids[:BLOCK_SIZE + 1]

    x_ids = ids[:-1]
    y_ids = ids[1:]

    # Prompt kısmını loss hesabından çıkar.
    # Model yalnızca cevabı öğrenir.
    for index in range(len(y_ids)):

        target_position = index + 1

        if target_position < prompt_length:
            y_ids[index] = -100

    if x_ids and y_ids:

        training_examples.append(
            (x_ids, y_ids)
        )


if not training_examples:

    raise RuntimeError(
        "Eğitim örnekleri oluşturulamadı."
    )


# ==========================================
# BATCH OLUŞTUR
# ==========================================

def make_batch():

    selected = random.choices(
        training_examples,
        k=BATCH_SIZE
    )

    x_batch = []
    y_batch = []

    for x_ids, y_ids in selected:

        x = x_ids[:BLOCK_SIZE]
        y = y_ids[:BLOCK_SIZE]

        x += [0] * (BLOCK_SIZE - len(x))
        y += [-100] * (BLOCK_SIZE - len(y))

        x_batch.append(x)
        y_batch.append(y)

    x_tensor = torch.tensor(
        x_batch,
        dtype=torch.long,
        device=DEVICE
    )

    y_tensor = torch.tensor(
        y_batch,
        dtype=torch.long,
        device=DEVICE
    )

    return x_tensor, y_tensor


# ==========================================
# MODELİ OLUŞTUR
# ==========================================

model = KZNeural(vocab_size).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

loss_function = nn.CrossEntropyLoss(
    ignore_index=-100
)


# ==========================================
# EĞİTİM
# ==========================================

print("\nKZ Neural eğitiliyor...\n")

model.train()

for epoch in range(EPOCHS):

    x, y = make_batch()

    logits = model(x)

    loss = loss_function(
        logits.reshape(-1, vocab_size),
        y.reshape(-1)
    )

    optimizer.zero_grad()

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        1.0
    )

    optimizer.step()

    if (epoch + 1) % 50 == 0:

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {loss.item():.4f}"
        )


# ==========================================
# ESKİ MODELİ YEDEKLE
# ==========================================

if CHECKPOINT_PATH.exists():

    shutil.copy2(
        CHECKPOINT_PATH,
        BACKUP_PATH
    )

    print("\nEski model yedeklendi.")


# ==========================================
# YENİ MODELİ KAYDET
# ==========================================

torch.save(
    {
        "model_state": model.state_dict(),
        "stoi": stoi,
        "itos": itos,
        "vocab_size": vocab_size
    },
    CHECKPOINT_PATH
)

print("\nKZ Neural eğitimi tamamlandı!")
print("Model kaydedildi:", CHECKPOINT_PATH)
