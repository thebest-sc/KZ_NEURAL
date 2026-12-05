
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from model import KZNeural


# ==========================================
# KZ NEURAL CHAT ENGINE
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = BASE_DIR / "kz_neural.pth"
LOG_PATH = BASE_DIR / "conversation_log.txt"

DEVICE = torch.device("cpu")
BLOCK_SIZE = 128


# ==========================================
# MODELİ YÜKLE
# ==========================================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

stoi = checkpoint["stoi"]
itos = checkpoint["itos"]
vocab_size = checkpoint["vocab_size"]

model = KZNeural(vocab_size).to(DEVICE)
model.load_state_dict(checkpoint["model_state"])
model.eval()


# ==========================================
# CEVAP ÜRET
# ==========================================

def generate_text(prompt, max_new_chars=120):

    input_ids = [
        stoi[char]
        for char in prompt
        if char in stoi
    ]

    if not input_ids:
        return "Bu karakterleri henüz tanımıyorum."

    x = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=DEVICE
    )

    generated = []

    with torch.no_grad():

        for _ in range(max_new_chars):

            x_input = x[:, -BLOCK_SIZE:]

            logits = model(x_input)
            logits = logits[:, -1, :]
            logits = logits / 0.8

            probabilities = F.softmax(
                logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            token_id = next_token.item()
            next_char = itos[token_id]

            generated.append(next_char)

            x = torch.cat(
                [x, next_token],
                dim=1
            )

            if next_char == "\n":
                break

    return "".join(generated).strip()


# ==========================================
# SOHBETİ KAYDET
# ==========================================

def save_conversation(user_message, ai_answer):

    entry = (
        f"Kullanıcı: {user_message}\n"
        f"KZ Neural: {ai_answer}\n\n"
    )

    with open(
        LOG_PATH,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(entry)


# ==========================================
# TERMINAL SOHBETİ
# ==========================================

if __name__ == "__main__":

    print("KZ Neural hazır!")
    print("Çıkmak için 'exit' yaz.\n")

    while True:

        prompt = input("Sen: ").strip()

        if prompt.lower() == "exit":
            print("KZ Neural kapatılıyor...")
            break

        answer = generate_text(
            f"Kullanıcı: {prompt}\nKZ Neural:"
        )

        print("KZ Neural:", answer)

        save_conversation(
            prompt,
            answer
        )
