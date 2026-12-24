# Task 2 STEP 3: freeze task2/prompts.json by writing its SHA-256 to prompts.lock (once).
from common import sha256_file
from methods import PROMPTS_LOCK, PROMPTS_PATH

if PROMPTS_LOCK.exists():
    raise SystemExit("prompts.lock already exists; the prompt is frozen and must not change")
PROMPTS_LOCK.write_text(sha256_file(PROMPTS_PATH) + "\n")
print("frozen", PROMPTS_LOCK.read_text().strip())
