from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

def load_model_and_tokenizer():
    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-2-7b-hf",
        torch_dtype=torch.float32,  # CPU-safe
        device_map={"": "cpu"}      # Force CPU
    )
    return tokenizer, model

def generate_test_case(prompt, tokenizer, model):
    generator = pipeline("text-generation", model=model, tokenizer=tokenizer, device=-1)  # device=-1 for CPU
    outputs = generator(
        prompt,
        max_length=512,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        num_return_sequences=1
    )
    return outputs[0]["generated_text"]

if __name__ == "__main__":
    tokenizer, model = load_model_and_tokenizer()

    input_prompt = (
        "You are an expert in cybersecurity. Generate a test case to evaluate a web application's resistance "
        "to SQL injection attacks. Include expected input, attack vector, and expected output.\n\nTest Case:"
    )

    result = generate_test_case(input_prompt, tokenizer, model)
    print("\n=== Generated Test Case ===\n")
    print(result)
