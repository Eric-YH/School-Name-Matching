# school_checker_from_excel.py
import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re

# ---------------- Config ----------------
BASE_DIR = r"D:\NLP\Update-Name"  # 修改为你实际路径
EXCEL_FILE = os.path.join(BASE_DIR, "Key Glossary School location-FINAL Dynamic.xlsx")
NEW_SCHOOL_FILE = os.path.join(BASE_DIR, "new school.txt")
OUTPUT_FILE = os.path.join(BASE_DIR, "new_school_checked.txt")
SIMILARITY_THRESHOLD = 0.88  # 可调

# ---------------- Helper ----------------
def normalize_name(name: str) -> str:
    """Normalize school name for comparison"""
    if not name:
        return ""
    name = re.sub(r"[，,。.\s/？?、·\-—_]+", "", name)
    name = re.sub(r"\(.*?\)", "", name)
    name = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9]", "", name)
    return name.strip()

def load_glossary(excel_file: str):
    """Load glossary from Excel, column A starting at row 48"""
    df = pd.read_excel(excel_file, usecols=[0], header=None)
    glossary_raw = df.iloc[47:300, 0].dropna().astype(str).tolist()
    glossary = [normalize_name(s) for s in glossary_raw]
    print(f"📚 Loaded {len(glossary)} glossary entries")
    return glossary

def load_new_schools(new_file: str):
    """Load new schools from txt"""
    with open(new_file, "r", encoding="utf-8") as f:
        schools = [normalize_name(line.strip()) for line in f if line.strip()]
    print(f"🏫 Loaded {len(schools)} new school entries")
    return schools

# ---------------- Embedding Logic ----------------
def check_new_schools_embedding(glossary, schools, threshold=SIMILARITY_THRESHOLD):
    print("🔍 Loading embedding model...")
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    print("📐 Encoding glossary embeddings...")
    glossary_embs = model.encode(
        glossary,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    print("📐 Encoding new school embeddings...")
    schools_embs = model.encode(
        schools,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    new_schools = []

    for idx, school in enumerate(schools):
        sims = cosine_similarity(
            schools_embs[idx].reshape(1, -1),
            glossary_embs
        )[0]
        max_sim = float(np.max(sims))

        if max_sim < threshold:
            print(f"✅ NEW ({max_sim:.3f}): {school}")
            new_schools.append(school)
        else:
            print(f"🟢 EXISTING ({max_sim:.3f}): {school}")

    return new_schools

def save_new_schools(new_schools, output_file=OUTPUT_FILE):
    """Save new schools to txt"""
    with open(output_file, "w", encoding="utf-8") as f:
        for s in new_schools:
            f.write(s + "\n")
    print(f"💾 Saved new schools to '{output_file}'")

# ---------------- Main ----------------
if __name__ == "__main__":
    glossary = load_glossary(EXCEL_FILE)
    new_schools = load_new_schools(NEW_SCHOOL_FILE)

    new_detected = check_new_schools_embedding(glossary, new_schools)
    save_new_schools(new_detected)
    print("\n✅ Done!")