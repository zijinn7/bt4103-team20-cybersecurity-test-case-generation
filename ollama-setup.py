from transformers import AutoModelForCausalLM, AutoTokenizer

# Load the Llama2-7B model
model_name = "meta-llama/Llama-2-7b-hf"

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir="D:/llama2-7b")
model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir="D:/llama2-7b", device_map="auto", torch_dtype="auto")

# TEST RUN
# Read input from txt file
with open('SOP for Security Testing of DBS Dig.txt', 'r', encoding='utf-8') as f:
    input_text = f.read()

# Tokenize input
inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

# Generate output
outputs = model.generate(**inputs, max_new_tokens=200)
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(generated_text)
