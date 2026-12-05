
import tkinter as tk
from tkinter import scrolledtext, simpledialog, messagebox
import threading
from pathlib import Path

from chat import generate_text, save_conversation


# ==========================================
# KZ NEURAL GUI v0.4
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
LEARNING_PATH = BASE_DIR / "learning_data.txt"

BG = "#171717"
PANEL = "#222222"
INPUT_BG = "#303030"
BLUE = "#1683FF"
WHITE = "#FFFFFF"
GRAY = "#AAAAAA"

last_question = None


# ==========================================
# PENCERE
# ==========================================

root = tk.Tk()
root.title("KZ Neural")
root.geometry("700x600")
root.minsize(450, 400)
root.configure(bg=BG)


# ==========================================
# ÜST BAŞLIK
# ==========================================

header = tk.Frame(root, bg=PANEL, height=65)
header.pack(fill="x")
header.pack_propagate(False)

tk.Label(
    header,
    text="KZ Neural",
    font=("Segoe UI", 18, "bold"),
    fg=BLUE,
    bg=PANEL
).pack(side="left", padx=20)

status_label = tk.Label(
    header,
    text="Local AI | Öğrenme sistemi",
    font=("Segoe UI", 10),
    fg=GRAY,
    bg=PANEL
)
status_label.pack(side="right", padx=20)


# ==========================================
# SOHBET ALANI
# ==========================================

chat_area = scrolledtext.ScrolledText(
    root,
    bg=BG,
    fg=WHITE,
    font=("Segoe UI", 11),
    wrap="word",
    state="disabled",
    borderwidth=0,
    padx=15,
    pady=15
)

chat_area.pack(
    fill="both",
    expand=True,
    padx=5,
    pady=5
)

chat_area.tag_config(
    "user",
    foreground=BLUE,
    font=("Segoe UI", 11, "bold")
)

chat_area.tag_config(
    "ai",
    foreground=WHITE,
    font=("Segoe UI", 11)
)

chat_area.tag_config(
    "system",
    foreground=GRAY,
    font=("Segoe UI", 9, "italic")
)


# ==========================================
# MESAJ EKLE
# ==========================================

def add_message(sender, message, tag):

    chat_area.configure(state="normal")

    chat_area.insert(
        "end",
        sender + "\n",
        tag
    )

    chat_area.insert(
        "end",
        message + "\n\n",
        "ai"
    )

    chat_area.configure(state="disabled")
    chat_area.see("end")


# ==========================================
# CEVAP ÜRET
# ==========================================

def generate_reply(message):

    try:

        prompt = (
            f"Kullanıcı: {message}\n"
            "KZ Neural:"
        )

        answer = generate_text(prompt)

        save_conversation(
            message,
            answer
        )

        root.after(
            0,
            finish_reply,
            message,
            answer
        )

    except Exception as error:

        root.after(
            0,
            finish_reply,
            message,
            f"Hata: {error}"
        )


# ==========================================
# CEVAP TAMAMLANDI
# ==========================================

def finish_reply(question, answer):

    global last_question

    last_question = question

    add_message(
        "KZ Neural",
        answer,
        "ai"
    )

    send_button.configure(state="normal")
    teach_button.configure(state="normal")
    message_entry.configure(state="normal")

    status_label.configure(text="Hazır")

    message_entry.focus()


# ==========================================
# MESAJ GÖNDER
# ==========================================

def send_message(event=None):

    message = message_entry.get().strip()

    if not message:
        return

    message_entry.delete(0, "end")

    add_message(
        "Sen",
        message,
        "user"
    )

    send_button.configure(state="disabled")
    teach_button.configure(state="disabled")
    message_entry.configure(state="disabled")

    status_label.configure(
        text="KZ Neural düşünüyor..."
    )

    worker = threading.Thread(
        target=generate_reply,
        args=(message,),
        daemon=True
    )

    worker.start()


# ==========================================
# MODELİ ÖĞRET
# ==========================================

def teach_model():

    if not last_question:
        messagebox.showinfo(
            "KZ Neural",
            "Önce bir soru sor."
        )
        return

    correct_answer = simpledialog.askstring(
        "KZ Neural'ı Öğret",
        f"Soru:\n{last_question}\n\n"
        "Doğru cevap ne olmalı?"
    )

    if correct_answer is None:
        return

    correct_answer = correct_answer.strip()

    if not correct_answer:
        return

    example = (
        f"Kullanıcı: {last_question}\n"
        f"KZ Neural: {correct_answer}\n\n"
    )

    with open(
        LEARNING_PATH,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(example)

    add_message(
        "Sistem",
        "Örnek öğrenme dosyasına kaydedildi. "
        "Modeli geliştirmek için train.py çalıştır.",
        "system"
    )

    status_label.configure(
        text="Yeni eğitim örneği kaydedildi"
    )


# ==========================================
# ALT PANEL
# ==========================================

bottom_panel = tk.Frame(
    root,
    bg=PANEL
)

bottom_panel.pack(
    fill="x",
    padx=12,
    pady=12
)


message_entry = tk.Entry(
    bottom_panel,
    bg=INPUT_BG,
    fg=WHITE,
    insertbackground=WHITE,
    font=("Segoe UI", 11),
    relief="flat",
    borderwidth=0
)

message_entry.pack(
    side="left",
    fill="x",
    expand=True,
    padx=8,
    pady=10,
    ipady=8
)

message_entry.bind(
    "<Return>",
    send_message
)


teach_button = tk.Button(
    bottom_panel,
    text="Öğret",
    command=teach_model,
    bg="#444444",
    fg=WHITE,
    activebackground="#555555",
    activeforeground=WHITE,
    font=("Segoe UI", 10, "bold"),
    relief="flat",
    borderwidth=0,
    cursor="hand2",
    padx=12,
    pady=10,
    state="disabled"
)

teach_button.pack(
    side="right",
    padx=4
)


send_button = tk.Button(
    bottom_panel,
    text="Gönder",
    command=send_message,
    bg=BLUE,
    fg=WHITE,
    activebackground="#0066CC",
    activeforeground=WHITE,
    font=("Segoe UI", 10, "bold"),
    relief="flat",
    borderwidth=0,
    cursor="hand2",
    padx=15,
    pady=10
)

send_button.pack(
    side="right",
    padx=4
)


# ==========================================
# KARŞILAMA
# ==========================================

add_message(
    "KZ Neural",
    "Merhaba! Ben KZ Neural.\n"
    "Yanlış cevap verirsem Öğret butonuyla "
    "bana doğru cevabı gösterebilirsin.",
    "ai"
)

message_entry.focus()

root.mainloop()
