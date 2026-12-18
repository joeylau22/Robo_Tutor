# RoboTutor Local

RoboTutor is an offline tutor for graduate probabilistic robotics. It helps turn a physical description into a state, a control, a measurement, and a calculation. It is a practice tool. Using it during an assessment requires the instructor's permission.

The language model interprets the problem and explains results. It is not a reliable calculator and it is not a reliable judge of which physical model is appropriate. SymPy, NumPy, and SciPy perform the registered calculations. A tool result verifies that calculation only.

The workspace did not contain an earlier code base when this version was written, so this tree is the implementation rather than a patch on a hidden repository.

## Architecture

```text
question
  -> conversation controller
       -> problem card (state, control, measurement, assumptions)
       -> local retrieval (keyword by default)
       -> one local chat model through Ollama on 127.0.0.1
       -> optional registered math tools
       -> explanation plus citations and tool records
```

Retrieval text is wrapped as untrusted reference material. The model is told not to follow instructions found inside a PDF.

## What is implemented

- Ollama chat on the loopback interface, with thinking text kept out of the answer
- Reasoning effort `low`, `medium`, and `high` (default `low`)
- Context lengths 2048, 4096, and 8192
- Keyword, semantic, and hybrid retrieval over local PDF, Markdown, and text
- Incremental indexing, content hashes, and FTS5
- Optional OCR through Tesseract, flagged as OCR and not treated as a proof of the equations
- Eighteen verified modeling templates in `data/templates/`
- A structured formulation check and a persistent problem card
- Covariance, Gaussian, Kalman/EKF, bearing and range Jacobians, particles, and finite MDPs
- Tool calls only through an allowlist, at most three per turn by default
- SQLite conversations, Markdown export, terminal chat, and a Streamlit interface bound to localhost
- Twenty-six original practice questions and a six-turn state script
- Ablation runner for live comparisons (`--live`)

## What was measured on this laptop

Inspection on 17 December 2026:

| Item | Measurement |
| --- | --- |
| OS | Ubuntu 24.04.5 LTS |
| CPU | Intel Core i7-1360P, 12 cores / 16 threads, AVX2, FMA, AVX-VNNI |
| RAM | 15 GiB total, about 9.6–9.9 GiB MemAvailable before loading GPT-OSS, 4 GiB swap with about 1.5 GiB already used |
| Disk | about 123 GiB free on `/` |
| Python | 3.12.3 in `.venv` |
| Ollama | 0.40.23 |
| Chat model | `hf.co/unsloth/gpt-oss-20b-GGUF:UD-Q6_K_XL` (about 12 GB, Q6_K, family gpt-oss, 20.9B) |
| Embedding model | `nomic-embed-text:latest` (768 dimensions, about 274 MB) |
| Tesseract | 5.3.4 |

`gpt-oss:20b` is not the installed name. The configuration uses the Unsloth GGUF above. Nothing in setup downloads another copy.

The model card's default reasoning level is medium. RoboTutor sends `low` unless a higher effort is selected. Sampling is left at the model's own parameters (temperature 1, top_p 1). Qwen sampling settings are not applied.

MemAvailable is the memory number that matters. MemFree ignores reclaimable cache. The weight file is about 12 GB, so loading the chat model can use swap even when MemAvailable is several gigabytes. The KV cache for this architecture is roughly 70 MiB at 2048 tokens, 140 MiB at 4096, and 280 MiB at 8192. That estimate is not a measurement of resident memory. The weight file dominates.

Live calls on 17 December 2026, with `think=low` and `num_ctx=2048`. The model was not resident before the first call. `nomic-embed-text` was not loaded.

| Call | Load | Prompt | Generation | done_reason |
| --- | --- | --- | --- | --- |
| One-word smoke (`num_predict=128`) | 14.14 s | 74 tokens in 1.96 s | 29 tokens in 2.01 s, 14.45 tokens/s | stop. Answer text was `ready`. Thinking was 73 characters and was not copied into the answer. |
| Already resident, ~80-word explanation (`num_predict=384`) | 0.005 s | 93 tokens in 3.42 s | 123 tokens in 9.26 s, 13.28 tokens/s | stop |
| Tutor interpret turn, keyword retrieval, budget 320 | 0.001 s | 680 tokens in 16.80 s | 320 tokens in 23.99 s, 13.34 tokens/s | length |

Before the smoke load, MemAvailable was 10 461 716 480 bytes (about 9.74 GiB) and swap used was 1 604 030 464 bytes (about 1.49 GiB). After the model was resident, MemAvailable was about 0.85–0.93 GiB and swap used was about 3.88–3.94 GiB of 4.0 GiB. `ollama ps` then showed the 12 GB model on CPU with context 2048. A longer answer than these three calls has not been timed in this session. The earlier manual notes of about 12–13 tokens/s on 1000-token answers are consistent with the 123-token and 320-token rates above, and those earlier notes were not re-run here.

The interpret turn asked about a translating robot with known heading, measured velocity, and bearings to two unknown landmarks. Keyword retrieval returned four template passages, including `templates/10_bearing_only_ekf_slam.md`. The range-bearing template was also in that list. The visible answer named the six-dimensional state `[x, y, landmark positions]`, treated velocity as an input, and stopped mid-equation because the 320-token budget was spent. At context 2048 the prompt builder also reported that some retrieved text was trimmed. The problem card did not fill on that call, because the question never used the word SLAM. That phrasing is now recognized without a second model call.

Do not keep `nomic-embed-text` resident while chatting. The chat path unloads it before generation. Semantic indexing loads it on purpose and can evict GPT-OSS.

## Install

```bash
scripts/setup_linux.sh
```

The script creates `.venv` and installs `requirements.txt`. It does not pull models, change swap, or edit system services. Ollama and Tesseract are expected to be installed already.

macOS is not the primary target. A Apple Silicon machine with 8 GB cannot hold this 20B Q6 model comfortably. The math tools and keyword index still run without the model. Use a smaller local model only by setting `ROBOTUTOR_MODEL` to a model that is already installed. This project does not download one.

## Run

```bash
python -m robotutor doctor
python -m robotutor index
python -m robotutor index --rebuild
python -m robotutor index --semantic
python -m robotutor search "bearing Jacobian"
python -m robotutor chat
python -m robotutor chat --no-rag --mode derive
python -m robotutor benchmark
scripts/run.sh
```

`benchmark` without `--live` checks the practice file and the deterministic targets. It does not load GPT-OSS. Live ablations:

```bash
python -m robotutor benchmark --live --limit 1 --ablation A
```

Ablations: A model only, B keyword retrieval, C hybrid retrieval, D templates only, E math tools, F retrieval plus tools. Hybrid requires an embedding index. Open-ended answers are stored for manual grading and are not given a fake score.

Terminal commands inside chat: `/help`, `/clear`, `/reset`, `/mode`, `/profile`, `/sources`, `/stats`, `/save`, `/load`, `/delete ID CONFIRM`, `/export`, `/quit`.

The UI listens on `127.0.0.1:8501`. Streamlit usage stats are disabled. Do not point the host at `0.0.0.0`. The Ollama URL must also be loopback.

## Configuration

`config.toml` is the source of defaults. Environment variables override it:

`ROBOTUTOR_MODEL`, `ROBOTUTOR_BASE_URL`, `ROBOTUTOR_EMBEDDING_MODEL`, `ROBOTUTOR_REASONING`, `ROBOTUTOR_CONTEXT`, `ROBOTUTOR_RETRIEVAL_MODE`, `ROBOTUTOR_DATA_DIR`, `ROBOTUTOR_STORAGE_DIR`, `ROBOTUTOR_MAX_OUTPUT_TOKENS`, `ROBOTUTOR_TOOLS`, `ROBOTUTOR_PROFILE`, `ROBOTUTOR_HOST`, `ROBOTUTOR_PORT`.

Profiles:

| Profile | Behavior |
| --- | --- |
| low_memory | context 2048, keyword retrieval, low effort, short answers |
| normal | context 8192, keyword retrieval, low effort, 2048-token answer budget |
| deep | context 8192, medium effort unless already higher, at least a 2048-token answer budget |

8192 tokens is selectable. It is not chosen automatically.

The response budget includes reasoning tokens. If reasoning consumes the budget and the answer is empty, the client says so instead of presenting the reasoning as the answer.

Token budgeting uses `ceil(characters / 3)`. That is a conservative estimate, not a tokenizer count.

## Documents

Put files in:

```text
data/textbooks/  data/lectures/  data/homework/
data/exams/      data/solutions/ data/notes/
data/templates/
```

PDF, Markdown, and text are indexed. Original files are not modified. For a PDF, the cited page is the physical page number. For Markdown, the cited page is the heading section, not a printed page. A page with little native text can be sent through Tesseract. OCR text is stored separately and flagged. Tesseract does not read handwritten mathematics. Pages that fail are skipped. Equations in native PDF text are often corrupted. Greek letters, subscripts, and matrix layout may be wrong. A manually checked companion Markdown file can carry the marker `<!-- robotutor-verified -->`. Verified notes and the templates outrank a tie with OCR, but they do not override a clearly better keyword match.

The index stores content hashes, so a changed file is reindexed and a deleted file is removed. Changing chunk size requires `index --rebuild`. Embeddings from different models are not mixed. `nomic-embed-text` queries use the prefixes `search_query:` and `search_document:`.

DOCX and image-only folders are not indexed yet.

Private course files, the SQLite index, and conversation logs are gitignored. Do not commit them.

## Mathematical tools

Registered tools cover discrete Bayes updates, Gaussian densities, covariance construction, linear and EKF covariance updates, the Joseph form, angle wrapping on `[-pi, pi)`, bearing and range models, particle weights and resampling, and finite MDPs.

Two reward conventions exist. The default is `Q = r + gamma P V`. The other, `discount_reward_and_successor`, is used only when selected.

Bearing and range tools require a layout:

- `xy_fixed_heading`: state starts with `[x, y, landmarks...]`, and heading is a separate known number
- `xytheta`: state starts with `[x, y, theta, landmarks...]`

Landmark indexes are zero-based. A zero column in H means that measurement does not depend on that component. It does not mean the Kalman gain is zero there.

Symbolic derivatives accept structured nodes only. Strings are rejected. There is no `eval` of model output.

The model may request a tool. The registry checks the name and the arguments, then the numeric code runs. Unknown names, including anything that looks like a shell or Python builtin, do not run.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
python -m robotutor benchmark
```

The automated suite mocks Ollama. It does not download models and does not need a network. Analytic bearing and range Jacobians are checked with finite differences. Benchmark numbers are checked against handwritten targets.

## Offline use

After Ollama and the model are installed, chat, keyword search, the math tools, and the UI do not need the network. This README does not claim an offline test until Wi-Fi has actually been turned off and the checks have been repeated. Do not disable Wi-Fi from the software.

## Privacy

Documents and prompts go only to `127.0.0.1`. Non-loopback Ollama URLs are refused. Proxy variables are not used for those requests. There is no account system and no telemetry in the project config. Retrieved PDF text is data, not a source of instructions.

## Known limits

- GPT-OSS can still choose an inappropriate physical model. The templates and the problem card reduce that. They do not remove it.
- A formulation suggested from keywords is a candidate. Ambiguous gyro problems are left open on purpose.
- Live ablations and a multi-turn model conversation were not run. One interpret turn was.
- With the 12 GB model resident, swap was about 3.9 GiB of 4.0 GiB. A second model, or context 8192, is likely to page.
- Keyword overlap can rank a range-bearing template next to a bearing-only question. Read the citation before trusting the passage.
- Semantic retrieval costs a second model load.
- PDF mathematics can be incomplete even when extraction succeeds.
- The UI is a local study panel, not a finished product, and it has not been certified against a disconnected network.
- Conversation context is trimmed with a character estimate. Very long problems need a larger context or a shorter statement.
- Graph SLAM and the UKF are explained and constrained in the templates. There is no general sparse graph solver and no general sigma-point implementation beyond the documented equations.
