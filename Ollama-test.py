from transformers import AutoModelForCausalLM, AutoTokenizer

# Load the Llama2-7B model
model_name = "meta-llama/Llama-2-7b-hf"

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir="D:/llama2-7b")
model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir="D:/llama2-7b", device_map="auto", torch_dtype="auto")

