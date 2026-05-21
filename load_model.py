# models/load_model.py

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def load_model():
    """
    Load tokenizer and model.
    Fixed version - handles CPU-only machines correctly.
    """

    print(f"Loading model: {MODEL_NAME}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    # Add padding token if missing
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


    # Check if GPU is available
    if torch.cuda.is_available():
        print("GPU detected. Loading on CUDA...")
        device = "cuda"
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16,   # float16 for GPU
            device_map="auto",
            trust_remote_code=True
        )
    else:
        print("No GPU found. Loading on CPU...")
        device = "cpu"
        # KEY FIX: On CPU, do NOT use device_map
        # Use low_cpu_mem_usage=True instead
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float32,   # float32 for CPU
            low_cpu_mem_usage=True,      # Reduces RAM during loading
            trust_remote_code=True
            # NO device_map here - this was causing the error
        )
        # Manually move model to cpu
        model = model.to("cpu")

    model.eval()  # Set to evaluation mode

    print(f"Model loaded on: {device}")
    return tokenizer, model


def generate_response(prompt, tokenizer, model, max_new_tokens=300):

    # Detect which device the model is on
    device = next(model.parameters()).device


    # Tokenize input
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,        # Limit input length
        padding=False
    )

    # Move ALL inputs to same device as model
    inputs = {key: val.to(device) for key, val in inputs.items()}

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode only newly generated tokens
    input_length = inputs["input_ids"].shape[1]
    generated_tokens = outputs[0][input_length:]
    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return response.strip()

