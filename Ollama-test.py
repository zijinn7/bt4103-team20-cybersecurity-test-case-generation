import pandas as pd
from sentence_transformers import SentenceTransformer, util
import ollama

# ============================================================
# Step 1: Load dataset
# ============================================================
dataset_path = "team_20_dataset.txt"
df = pd.read_csv(dataset_path, sep="\t", encoding="utf-8")  # adjust sep if not tab-delimited

print("Dataset loaded with", len(df), "rows")
print("Columns:", df.columns.tolist())

# ============================================================
# Step 2: Initialize embedding model
# ============================================================
model = SentenceTransformer("all-MiniLM-L6-v2")  # lightweight, good for semantic search

# Build corpus of text to search (combine key fields for best context)
df["search_text"] = df["test_description"].fillna("") + " " + df["test_steps"].fillna("")

corpus_embeddings = model.encode(df["search_text"].tolist(), convert_to_tensor=True)

# ============================================================
# Step 3: Requirement → find best matching test pattern
# ============================================================
def find_best_pattern(requirement, top_k=1):
    query_embedding = model.encode(requirement, convert_to_tensor=True)
    hits = util.semantic_search(query_embedding, corpus_embeddings, top_k=top_k)
    top_hit = hits[0][0]  # best match
    return df.iloc[top_hit["corpus_id"]]

# ============================================================
# Step 4: Generate test case with Ollama
# ============================================================
def generate_test_case(requirement):
    # Find best dataset row
    best_match = find_best_pattern(requirement)
    
    # Build context prompt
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

    response = ollama.generate(
        model="llama2:7b",
        prompt=prompt,
        options={"temperature": 0.5}
    )
    return response["response"]

# ============================================================
# Step 5: Demo run
# ============================================================
if __name__ == "__main__":
    requirement = "SOP for Security Testing of DBS Dig.txt"
    print("Requirement:", requirement)
    output = generate_test_case(requirement)
    print("\nGenerated Test Case:\n")
    print(output)
