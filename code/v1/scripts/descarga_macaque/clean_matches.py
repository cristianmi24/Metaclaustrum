import os

base_dir = r"c:\Users\Cristian\Desktop\Metaclaustrum-main\scratch"
txt_path = os.path.join(base_dir, "full_paper_text.txt")
out_path = os.path.join(base_dir, "cleaned_matches.txt")

if not os.path.exists(txt_path):
    # Intentar crearlo leyendo el PDF directamente
    import pypdf
    pdf_path = r"c:\Users\Cristian\Desktop\Metaclaustrum-main\Nature_2_Endogenous_Metacognitive_Governance-2 (1).pdf"
    reader = pypdf.PdfReader(pdf_path)
    all_text = []
    for idx, page in enumerate(reader.pages):
        all_text.append(f"--- PAGE {idx+1} ---")
        all_text.append(page.extract_text())
    os.makedirs(base_dir, exist_ok=True)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(all_text))

with open(txt_path, "r", encoding="utf-8") as f:
    text = f.read()

keywords = ["brake", "impasse", "settling", "theta", "equation", "C(t)", "epistemic"]

found_lines = []
for line in text.split("\n"):
    line_lower = line.lower()
    if any(kw in line_lower for kw in keywords):
        cleaned = line.replace("\u03b8", "theta").replace("\u03c3", "sigma").replace("\u03b7", "eta").replace("\u03c0", "pi").replace("\u03bb", "lambda").replace("\u03b3", "gamma")
        cleaned = cleaned.encode('ascii', errors='replace').decode('ascii')
        found_lines.append(cleaned.strip())

with open(out_path, "w", encoding="utf-8") as out:
    out.write("\n".join(found_lines))

print(f"Cleaned matches count: {len(found_lines)}")
