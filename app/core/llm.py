import os
from dotenv import load_dotenv
from langchain_community.llms import ctransformers

load_dotenv()


LOCAL_LLM_PATH = "models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"


def get_llm():

    print(f"Initializing local LLM from {LOCAL_LLM_PATH}...")
    if not os.path.exists(LOCAL_LLM_PATH):
        raise FileNotFoundError(f"local LLM model not found at {LOCAL_LLM_PATH}. Please download a .gguf model into the 'models' directory. ")
    

    return ctransformers.CTransformers(model=LOCAL_LLM_PATH, model_type="mistral",config= {'max_new_tokens': 512,
            'context_length': 2048,  # Reduced context window
            'gpu_layers': 0,  # Increase if GPU available
            'batch_size': 8,
            'threads': 8,
            'temperature': 0.3,
            'top_k': 40,
            'top_p': 0.95,
            'stream': True,
            'mmap': True 
            })