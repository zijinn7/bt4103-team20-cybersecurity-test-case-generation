import pandas as pd
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline
from huggingface_hub import login

# ============================================================
# Step 0: Login to HF API
# ============================================================
# Replace "YOUR_HF_API_TOKEN" with your HuggingFace API token
login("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")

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

# ============================================================
# Step 3: Requirement → find best matching test pattern
# ============================================================
def find_best_pattern(requirement, top_k=1):
    query_embedding = embedder.encode(requirement, convert_to_tensor=True)
    hits = util.semantic_search(query_embedding, corpus_embeddings, top_k=top_k)
    top_hit = hits[0][0]  # best match
    return df.iloc[top_hit["corpus_id"]]

# ============================================================
# Step 4: Initialize HuggingFace hosted API pipeline
# ============================================================
generator = pipeline(
    "text-generation",
    model="meta-llama/Llama-2-7b-hf",
    device=-1,            # CPU, use 0 for GPU if available
    use_auth_token=True,  # call hosted API instead of loading locally
)

# ============================================================
# Step 5: Generate test case function
# ============================================================
def generate_test_case(requirement):
    best_match = find_best_pattern(requirement)
    
    prompt = f"""
Requirement: {requirement}

Relevant OWASP Test Pattern:
- Test Category: {best_match['test_category']}
- OWASP Category: {best_match['owasp_category']}
- Description: {best_match['test_description']}
- Steps: {best_match['test_steps']}
- Example Payload: {best_match['payload_example']}
- Expected Outcome: {best_match['expected_outcome']}

Now adapt this into a customized security test case.

Format strictly as:
Test Name: ...
Objective: ...
Steps: ...
Expected Result: ...
Risk Level: High/Medium/Low
"""
    # Generate text from HF API
    output = generator(prompt, max_new_tokens=300, do_sample=True, temperature=0.7)
    return output[0]["generated_text"]

# ============================================================
# Step 6: Loop through requirements and save to CSV
# ============================================================
if __name__ == "__main__":
    # Load your extracted requirements document (one requirement per line)
    with open("example_app_requirements_dbs.txt", "r", encoding="utf-8") as f:
        requirements = [line.strip() for line in f if line.strip()]

    # Filter out category headers like "1. Authentication & Identity"
    requirements = [req for req in requirements if not req[0].isdigit() and ":" not in req]

    results = []

    for req in requirements:
        print("\n=== Requirement ===")
        print(req)
        try:
            output = generate_test_case(req)
            print("\nGenerated Test Case:\n", output)
            results.append({
                "requirement": req,
                "generated_test_case": output
            })
        except Exception as e:
            print("Error generating test case:", e)
            results.append({
                "requirement": req,
                "generated_test_case": f"ERROR: {e}"
            })

    # Save results into CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv("generated_test_cases.csv", index=False, encoding="utf-8")
    print("\n✅ Results saved to generated_test_cases.csv")
