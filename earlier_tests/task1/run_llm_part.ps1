# Run the LLM part after Ollama (>= 0.12.11) is installed. Run from the Task 1 project folder.
# Optional: choose where Ollama keeps its model files (set this before the Ollama server starts):
#   setx OLLAMA_MODELS <folder for the model files>
# Then restart Ollama and pull the model chosen by the VRAM rule:
#   ollama pull qwen2.5:7b
$py = ".\.venv\Scripts\python.exe"
& $py src\dev_check.py            # dev only: check the prompts (50 attack + 50 normal)
& $py src\freeze_prompts.py       # freeze prompts.json (writes prompts.lock); never change it after this
& $py src\score_all.py            # timing pilot (50 calls), then clean, P1, P2 for M1-M4
& $py src\m5_classic.py           # M5 again, now including P2 (needs results\p2_targets.csv)
& $py src\evaluate.py             # 1000 splits, tables, decision (no new LLM calls)
& $py src\make_figures.py
& $py tests\test_m4_p1.py         # unit test for M4 and P1
& $py src\run_info.py
