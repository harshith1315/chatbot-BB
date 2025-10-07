import json
from collections import defaultdict

# Load your JSON file
file_path = "summaries.json"
with open(file_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# Merge summaries by pdf_file
merged = defaultdict(list)
for item in data:
    merged[item["pdf_file"]].append((item["page_number"], item["summary"]))

# Sort by page number and join into one string
final_data = []
for pdf, items in merged.items():
    items.sort(key=lambda x: x[0])  # sort by page_number
    full_summary = " ".join(summary for _, summary in items)
    final_data.append({
        "pdf_file": pdf,
        "summary": full_summary
    })

# Save merged data
with open("merged_summaries.json", "w", encoding="utf-8") as f:
    json.dump(final_data, f, indent=4, ensure_ascii=False)

print
print("✅ Merged policies saved to merged_summaries.json")
