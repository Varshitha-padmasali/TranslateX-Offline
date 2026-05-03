from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

model_name = "facebook/m2m100_418M"

print("Loading multilingual model...")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

print("Ready!")

# Language codes
LANG_CODES = {
    "hi": "hi",
    "te": "te",
    "kn": "kn",
    "ta": "ta",
    "ml": "ml"
}

while True:
    text = input("\nEnter text (or 'exit'): ")

    if text.lower() == "exit":
        break

    langs = input("Enter target languages (hi,te,kn,ta,ml): ")
    lang_list = [l.strip() for l in langs.split(",")]

    for lang in lang_list:
        if lang not in LANG_CODES:
            print(f"❌ {lang} not supported")
            continue

        tokenizer.src_lang = "en"

        encoded = tokenizer(text, return_tensors="pt")

        generated = model.generate(
            **encoded,
            forced_bos_token_id=tokenizer.get_lang_id(lang)
        )

        output = tokenizer.decode(generated[0], skip_special_tokens=True)

        print(f"{lang} → {output}")