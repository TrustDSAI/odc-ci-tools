import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from dotenv import load_dotenv
from github import Auth, Github, Repository
from gitlab import Gitlab
from gitlab.v4.objects import Project
from tqdm import tqdm

from functions.commit_utils import process_commit
from functions.data_utils import csv_reader

# ---- Configuração ----
USE_PAID_MODELS = True   # True -> OpenAI / Gemini | False -> Ollama
MAX_WORKERS = 5 if USE_PAID_MODELS else 2
NUM_RUNS = 5
# ----------------------

prompt = "A defect type can be one of the following categories: 1) Assignment/Initialization: a problem related to an assignment of a variable or no assignment at all; 2) Checking: a problem with conditional logic (e.g., condition in a if-clause or in a loop); 3) Timing: a problem with serialization of shared resources; 4) Algorithm/Method: a problem with implementation that does not require a design change to be fixed; 5) Function: a problem that needs a reasonable amount of code to be fixed due to incorrect implementation or no implementation at all; 6) Interface: a problem in the interaction between components (e.g., parameter list). With this in mind, what’s the defect type of the orthogonal defect classification (ODC) in the following commit? On the other hand, a defect qualifier can be one of the following categories: 1) Missing: new code needs to be added to fix the defect; 2) Incorrect: the code is incorrectly implemented and needs adjustment to fix the defect; 3) Extraneous: unnecessary. With that in mind, what’s the defect type of the orthogonal defect classification (ODC) in the following commit? With this in mind, what’s the defect type and defect qualifier of the orthogonal defect classification (ODC) in the following commit?"

if USE_PAID_MODELS:

    models_by_provider = {
        "vertexai": [
            # "gemini-3.8-flash",
            # "gemini-3.7-flash",
            # "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            # "gemini-2.5-flash-lite",
            # "gemini-2.5-flash",
            # "gemini-2.5-pro",
        ],
        "openai": [
            # "gpt-5.4-mini",
            # "gpt-5.4-nano",
            # "gpt-5-mini",
            # "gpt-5-nano",
            # "gpt-4.1-mini",
            # "gpt-4.1-nano",
            # "gpt-4o-mini",
        ],
    }
    # Lista simples de nomes, para o loop igual ao do main
    models = [m for provider_models in models_by_provider.values() for m in provider_models]

    df_real = csv_reader("dataset_cve")
else:

    models = [
        "deepseek-coder-v2:latest",
        "gemma4:31b",
        "qwen3-coder:30b",
        "qwen3.8:27b",
    ]

    df_real = csv_reader("dataset_cve_parsed")

repo_cache: dict[str, Repository.Repository | Project] = {}

load_dotenv()
token = os.getenv("GITHUB_TOKEN")
if token is None:
    raise RuntimeError("GITHUB_TOKEN environment variable not set.")
auth = Auth.Token(token)
g = Github(auth=auth)
gl = Gitlab()

times_taken = {}
for model in models:
    print(f"\n=== Model: {model} ===")

    start = time.time()
    for run_idx in range(1, NUM_RUNS + 1):
        run_id = f"run_{run_idx}"
        print(f"\n--- {model} | {run_id} ({run_idx}/{NUM_RUNS}) ---")

        executor_func = partial(
            process_commit,
            prompt=prompt,
            model=model,
            g=g,
            gl=gl,
            repo_cache=repo_cache,
            run_id=run_id,
        )

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            list(
                tqdm(
                    executor.map(executor_func, df_real.itertuples(index=False)),
                    total=len(df_real),
                    desc=f"{model} ({run_id})",
                    unit=" commits",
                )
            )
    end = time.time()
    times_taken[model] = end - start

times_file = f"times_taken_{'paid' if USE_PAID_MODELS else 'local'}.csv"
with open(times_file, "w", encoding="utf-8") as f:
    f.write("Model,Time Taken (seconds)\n")
    for model, time_taken in times_taken.items():
        f.write(f"{model},{time_taken}\n")