import pandas as pd
from sentence_transformers import SentenceTransformer, util
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# ============================================================
# Step 1: Load dataset
# ============================================================
dataset_path = "team_20_dataset.txt"
df = pd.read_csv(dataset_path)

print("Dataset loaded with", len(df), "rows")
print("Columns:", df.columns.tolist())

# ============================================================
# Step 2: Initialize embedding model
# ============================================================
embedder = SentenceTransformer("all-MiniLM-L6-v2")  # for semantic search

# Build corpus of text to search (combine key fields for best context)
df["search_text"] = df["test_description"].fillna("") + " " + df["test_steps"].fillna("")
corpus_embeddings = embedder.encode(df["search_text"].tolist(), convert_to_tensor=True)

print(df.columns)

# ============================================================
# Step 3: Requirement → find best matching test pattern
# ============================================================
def find_best_pattern(requirement, top_k=1):
    query_embedding = embedder.encode(requirement, convert_to_tensor=True)
    hits = util.semantic_search(query_embedding, corpus_embeddings, top_k=top_k)
    top_hit = hits[0][0]  # best match
    return df.iloc[top_hit["corpus_id"]]

# ============================================================
# Step 4: Load HuggingFace Llama2 model from local cache
# ============================================================
model_name = "distilgpt2"  # Use a small model for debugging

tokenizer = AutoTokenizer.from_pretrained(model_name)
hf_model = AutoModelForCausalLM.from_pretrained(model_name)
hf_model = hf_model.to("cpu")

# ============================================================
# Step 5: Generate test case with HuggingFace
# ============================================================
def generate_test_case(requirement):
    best_match = find_best_pattern(requirement)
    # Build context prompt (short for small model)
    prompt = f"Requirement: {requirement}. Test Category: {best_match['test_category']}. OWASP Category: {best_match['owasp_category']}. Description: {best_match['test_description']}"
    print(f"Prompt for generation: {prompt}")
    inputs = tokenizer(prompt, return_tensors="pt").to("cpu")
    outputs = hf_model.generate(**inputs, max_new_tokens=50)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Raw model output: {result}")
    return result

if __name__ == "__main__":
    # # -------------------------------
    # # Single requirement test (debug)
    # # -------------------------------
    # requirement = "User login with User ID and PIN (app/web)"
    # test_case = generate_test_case(requirement)
    # print("\nGenerated Test Case:\n", test_case)

    # -------------------------------------------------
    # Original loop commented out for now
    # -------------------------------------------------
    with open("example_app_requirements_dbs.txt", "r", encoding="utf-8") as f:
        requirements = [line.strip() for line in f if line.strip()]

    # Only filter out section headers (e.g., lines that start with a digit and a dot)
    import re
    filtered_requirements = [req for req in requirements if not re.match(r"^\d+\. ", req)]

    print(f"Total requirements loaded: {len(requirements)}")
    print(f"Requirements to process: {len(filtered_requirements)}")
    print("Sample requirements:", filtered_requirements[:3])

    results = []
    for req in filtered_requirements:
        print(f"Generating test case for: {req}")
        try:
            output = generate_test_case(req)
            print(f"Generated test case:\n{output}\n{'-'*40}")
            best_match_row = find_best_pattern(req)
            row_dict = best_match_row.to_dict()
            row_dict["generated_test_case"] = output
            results.append(row_dict)
        except Exception as e:
            import traceback
            print(f"Error generating test case for '{req}': {e}")
            traceback.print_exc()

    try:
        results_df = pd.DataFrame(results)
        results_df.to_csv("generated_test_cases.csv", index=False, encoding="utf-8")
        print(f"Saved {len(results)} test cases to generated_test_cases.csv")
    except Exception as e:
        print(f"Error saving CSV: {e}")


