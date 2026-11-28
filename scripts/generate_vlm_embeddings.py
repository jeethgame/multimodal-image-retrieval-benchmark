import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer



def remove_builtin_normalization(model: SentenceTransformer) -> None:
    """Remove model-level L2 normalization so saved vectors retain magnitude."""
    for name, module in list(model._modules.items()):
        if module.__class__.__name__ == "Normalize":
            del model._modules[name]

CAPTIONS_FILE = Path("../metadata/vlm_captions.csv")
OUTPUT_DIR = Path("../embeddings/vlm")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

df = pd.read_csv(CAPTIONS_FILE)

captions = df["caption"].tolist()

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    local_files_only=True,
)
remove_builtin_normalization(model)

embeddings = model.encode(
    captions,
    batch_size=32,
    # Store raw embeddings so every metric applies only its own operation.
    normalize_embeddings=False,
    convert_to_numpy=True,
    show_progress_bar=True
)

np.save(
    OUTPUT_DIR / "vlm_embeddings.npy",
    embeddings
)

df.to_csv(
    OUTPUT_DIR / "vlm_paths.csv",
    index=False
)

print("Done")
print("Shape:", embeddings.shape)