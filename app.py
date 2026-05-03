import tkinter as tk
from tkinter import ttk
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Load model
model_name = "facebook/m2m100_418M"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
print("Ready!")

# Language codes
LANG_CODES = {
    "Hindi": "hi",
    "Telugu": "te_IN",
    "Kannada": "kn_IN",
    "Tamil": "ta_IN",
    "Malayalam": "ml_IN"
}

def translate_text():
    text = input_text.get("1.0", tk.END).strip()
    lang_name = lang_var.get()

    if not text:
        output_text.delete("1.0", tk.END)
        output_text.insert(tk.END, "Enter text first")
        return

    lang_code = LANG_CODES[lang_name]

    tokenizer.src_lang = "en"
    encoded = tokenizer(text, return_tensors="pt")

    generated = model.generate(
        **encoded,
        forced_bos_token_id=tokenizer.get_lang_id(lang_code)
    )

    result = tokenizer.decode(generated[0], skip_special_tokens=True)

    output_text.delete("1.0", tk.END)
    output_text.insert(tk.END, result)


# GUI setup
root = tk.Tk()
root.title("Offline Translator")
root.geometry("500x500")

tk.Label(root, text="Enter Text:").pack()

input_text = tk.Text(root, height=5)
input_text.pack()

tk.Label(root, text="Select Language:").pack()

lang_var = tk.StringVar()
lang_dropdown = ttk.Combobox(root, textvariable=lang_var)
lang_dropdown["values"] = list(LANG_CODES.keys())
lang_dropdown.current(0)
lang_dropdown.pack()

tk.Button(root, text="Translate", command=translate_text).pack(pady=10)

tk.Label(root, text="Output:").pack()

output_text = tk.Text(root, height=5)
output_text.pack()

root.mainloop()