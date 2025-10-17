import os
from dotenv import load_dotenv
from langchain_community.llms import ctransformers

load_dotenv()


LOCAL_LLM_PATH = "models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"


def get_llm():

    print(f"Initializing local LLM from {LOCAL_LLM_PATH}...")
    if not os.path.exists(LOCAL_LLM_PATH):
        raise FileNotFoundError(f"local LLM model not found at {LOCAL_LLM_PATH}. Please download a .gguf model into the 'models' directory. ")
    

    return ctransformers.CTransformers(model=LOCAL_LLM_PATH, model_type="mistral",config= {'temperature':0.3, 'max_new_tokens':512, 'context_length':4096})