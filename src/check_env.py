import sys
import importlib

modules = [
    "numpy", "pandas", "librosa", "soundfile", "jiwer",
    "rapidfuzz", "gtts", "langdetect", "sklearn",
    "sentence_transformers", "transformers", "faiss", "gradio",
]

print("Python :", sys.version)
for m in modules:
    try:
        importlib.import_module(m)
        print(f"OK      {m}")
    except Exception as e:
        print(f"ERREUR  {m} -> {e}")