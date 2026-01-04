# School Name Matching (Embedding-Based)

A deterministic, offline pipeline for checking whether a school name already exists in a glossary.  
Designed to replace unstable LLM-based matching with **exact + embedding similarity**.

---

## How It Works

1. **Exact match** after normalization  
2. **Embedding similarity** using `all-MiniLM-L6-v2`  
3. A school is **new** only if both checks fail  

✔ No randomness  
✔ Fully reproducible  

---

## Project Structure

```text
.
├── Key Glossary School location-FINAL Dynamic.xlsx   # Glossary (A48–A300)
├── new school.txt                                   # Input schools (one per line)
├── school_match_embedding.py                        # Main script
├── output_new_schools.txt                           # Result
└── README.md
