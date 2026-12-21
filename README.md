# EvoWiki

**EvoWiki: Incremental State Overwriting and Traceable Question Answering for Cross-Meeting Knowledge Evolution**  
Dongsheng Chen, Tianyu Wang, Wenhui Que · AAAI 2027

EvoWiki tracks how decisions change across meetings. An offline Builder writes
a structured Wiki for each project. A Reader answers questions from the Wiki
and identifies the states that support each answer.

This release implements the EvoWiki pipeline for **CrossMeet-EN** and
**CrossMeet-ZH**. It includes data preparation, incremental construction,
Wiki-only reading, evidence tracing, grading and five-run aggregation.
It is a revised implementation of the method described in the paper. The
other four benchmarks, comparison systems, ablations and human evaluation
are outside this release.

## Local setup

Use Python 3.8 or newer. From the directory containing this README, run

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
~~~

The tests use synthetic model responses. They require no API keys, network
access or benchmark downloads once the dependency is installed.

### Prepare CrossMeet

Both datasets are included in [`data/`](data/), alongside the preparation script.

~~~text
EvoWiki/
├── data/
│   ├── CrossMeet-EN.json
│   ├── CrossMeet-ZH.json
│   └── prepare_crossmeet.py
├── method/
├── run/
├── tests/
├── .gitignore
├── LICENSE
├── LICENSE-DATA
├── README.md
└── requirements.txt
~~~

From the repository root, run

~~~bash
python data/prepare_crossmeet.py
~~~

Each language has 100 projects, 500 meetings and 2,000 questions. The converter
checks meeting order, dates and question IDs and creates one record per question
under `data/CrossMeet-EN/unified/all.jsonl` and
`data/CrossMeet-ZH/unified/all.jsonl`. Allow about 400 MB for those
generated files. A project transcript is shared by all questions for that project.
Only meeting dates are taken from the project blueprint. Reference answers and
annotation metadata stay out of both the Builder and Reader prompts.

To use a single file elsewhere, run

~~~bash
python data/prepare_crossmeet.py --lang EN --src /path/to/CrossMeet-EN.json
~~~

An explicit `--src` takes priority. If `data/CrossMeet-EN.json` is missing,
the script checks `CrossMeet-EN.json` in the repository root, then
`data/CrossMeet-EN/crossmeet_full.json`. The same rule applies to Chinese.

## Model configuration

All model requests use an OpenAI-compatible chat completions endpoint. Export the
variables for each role in your shell. Use the actual model IDs from your provider.

| Role | Model used in the paper | CLI alias | Environment prefix |
|---|---|---|---|
| Builder and Reader | DeepSeek-V4-Flash | deepseek-v4 | EVOWIKI_DEEPSEEK |
| Second Reader | Qwen3.5-397B-A17B | qwen3.5-397b-a17b | EVOWIKI_QWEN |
| Judge | Gemini 3.1 Pro | gemini-3.1-pro | EVOWIKI_GEMINI |

For each prefix, set the model ID and base URL. Set the API key if the endpoint
requires it. For example, replace the placeholder values before running

~~~bash
export EVOWIKI_DEEPSEEK_API_MODEL="your-deepseek-v4-flash-id"
export EVOWIKI_DEEPSEEK_BASE_URL="https://your-endpoint.example/v1"
export EVOWIKI_DEEPSEEK_API_KEY="your-key"

export EVOWIKI_QWEN_API_MODEL="your-qwen3.5-397b-a17b-id"
export EVOWIKI_QWEN_BASE_URL="https://your-endpoint.example/v1"
export EVOWIKI_QWEN_API_KEY="your-key"

export EVOWIKI_GEMINI_API_MODEL="your-gemini-3.1-pro-id"
export EVOWIKI_GEMINI_BASE_URL="https://your-endpoint.example/v1"
export EVOWIKI_GEMINI_API_KEY="your-key"
~~~

Keep credentials outside version control. Keep the Builder configuration
available during Read so the runner can verify the stored Wiki. Reader
temperature is 0, the output cap is 1,024 tokens and top-p follows the endpoint
default. Disable explicit reasoning output on the server. The Qwen preset also
requests this through the chat template. Check the model settings in
`method/common/llm_api.py` if your gateway uses different options
or context limits.

## Run a small project

**The commands below send requests to your configured endpoints and may incur
charges.** Try a single project before launching a full run. The Build limit
counts projects. The Read limit counts questions.

~~~bash
python run/build_wiki.py --dataset CrossMeet-EN --limit 1
python run/run_experiment.py --method EvoWiki --dataset CrossMeet-EN \
  --model deepseek-v4 --tag demo --limit 5 --judge
~~~

The first command processes the five meetings in order. The second reads the
saved Wiki, answers the first five questions and grades the answer text. Omit
`--judge` to inspect predictions and traces without a Judge endpoint.
Limited runs are diagnostics and never enter the five-run mean.

## Run both languages and both Readers

Build once, then reuse the same Wikis for all Readers and all five passes.
The full workflow can issue 1,000 Builder requests, 40,000 Reader requests
and 40,000 Judge requests before retries. Adjust concurrency to your rate limits.

~~~bash
python run/build_wiki.py --dataset CrossMeet-EN,CrossMeet-ZH --project-workers 4 || exit 1
for n in 1 2 3 4 5; do
  python run/run_experiment.py --method EvoWiki \
    --dataset CrossMeet-EN,CrossMeet-ZH \
    --model deepseek-v4,qwen3.5-397b-a17b \
    --workers 4 --tag "run$n" --judge --judge-model gemini-3.1-pro || exit 1
done
python run/aggregate_results.py
~~~

Tags distinguish independent online passes with matched decoding settings.
A repeated invocation with the same tag resumes that pass. Each complete
language mean requires five distinct tags from `run1` through
`run5`, all questions graded and consistent data, model settings and
Wiki fingerprints. Both Readers must share the same Wikis when compared.
The **CrossMeet-only macro** weights the English and Chinese means equally.
The paper's six-dataset macro requires four additional benchmarks.

## How the pipeline handles a change

1. **Build.** A single logical model call per meeting receives the previous
   Wiki index and the current dated dialogue. It resolves time and references,
   separates proposals from decisions and classifies each update. The Builder
   uses temperature 0 and a maximum of 8,000 output tokens.
2. **Overwrite.** Each pair of canonical entity and attribute has its own
   history. Changing the budget leaves the owner intact. A resolved revision
   closes the previous interval, labels that version `Overturned`
   and links the new `Active` state to it. An unresolved
   `Pending` proposal leaves the current decision in effect. A
   supplement adds dated evidence to its parent. A slot has at most one
   active state. The end of a validity interval is exclusive.
3. **Read.** The model receives the question and all Wiki cards, including
   historical versions and recorded evidence. It selects the supporting states.
   The raw transcript is used locally as a cache key and is never supplied as
   additional Reader context. There is no retrieval step. If the full Wiki
   cannot fit, the question fails explicitly. Cards are never dropped.
4. **Trace.** The Reader returns a JSON object like the example below.
   The runner validates every ID, stores the answer separately, and follows
   predecessor links to recover version history. IDs are local to the
   project and Wiki version. Each evidence span uses zero-based Python
   character indices in the original meeting dialogue. The end index is
   exclusive, so `dialogue[start:end]` recovers the source quote.
5. **Judge.** Gemini receives the question, reference and answer text alone.
   The rubric gives 1 for a complete correct answer, 0.5 for a factually
   correct but incomplete multi-part answer, and 0 for an incorrect answer.
   The primary metric is the average grade. Exact match, token F1 and
   cover-EM are additional diagnostics.

~~~json
{"answer": "The budget was approved.", "supporting_state_ids": ["S000004"]}
~~~

An abstention uses the literal answer `Unanswerable` with an
empty list of supporting IDs. All CrossMeet questions are answerable. The
runner counts abstentions separately from failed API calls.

## Inspect and resume

The file paths below are relative to the repository root.

| Location | Contents |
|---|---|
| wiki_store/ | One versioned Wiki per Builder, dataset and project context |
| result/EvoWiki/&lt;dataset&gt;/*.preds.jsonl | Answer text, question and project IDs, Wiki fingerprint, supporting IDs and trace |
| result/EvoWiki/&lt;dataset&gt;/*.judge.jsonl | Per-question grades or grading errors |
| result/EvoWiki/&lt;dataset&gt;/*.metrics.json | Run configuration, coverage, abstentions, metrics and breakdowns |
| result/summary.md and result/summary.csv | Individual runs and coverage details |
| result/five_run_summary.csv | Eligible language and CrossMeet means, with reasons for omitted values |

- **Failed Build.** Fix the cause and rerun the Build command to process missing,
  failed or incompatible entries. Use `--retry-failed` to restrict
  recovery to existing failed or stale files. Old caches from earlier releases
  must be rebuilt. A malformed update or unlocatable evidence quote blocks the
  entire project from Read.
- **Failed Read.** Rerun the original command with the same tag. The latest
  row per question takes precedence. Use `--overwrite` to regenerate
  the selected predictions. Keep Build and Read in separate stages.
- **Failed Judge.** Invalid grades are retried and any remaining failures are
  recorded as missing. Resume grading with `--judge-only` and the
  same tag. Add `--overwrite-judge` to replace all selected grades.
  Only complete runs receive a final Judge Accuracy. Partial diagnostics appear
  separately in `judge_acc_partial`.
- **Changed configuration.** If the Builder settings or Wiki contents change,
  rebuild as needed and repeat every affected pass. Rerun aggregation after
  any changes. Keep different experimental configurations in separate working
  directories.

~~~bash
python run/run_experiment.py --method EvoWiki --dataset CrossMeet-EN \
  --model deepseek-v4 --tag run1 --judge-only
python run/aggregate_results.py
~~~

## Citation

```bibtex
@inproceedings{chen2027evowiki,
  title     = {EvoWiki: Incremental State Overwriting and Traceable Question Answering for
               Cross-Meeting Knowledge Evolution},
  author    = {Chen, Dongsheng and Wang, Tianyu and Que, Wenhui},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

- **Code.** The EvoWiki source code, including the data preparation scripts and tests, is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE).
- **Datasets.** [CrossMeet-EN.json](data/CrossMeet-EN.json) and [CrossMeet-ZH.json](data/CrossMeet-ZH.json) are licensed under [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](LICENSE-DATA).

**Suggested dataset credit**

[CrossMeet](https://github.com/joeydschen/EvoWiki) by Dongsheng Chen, Tianyu Wang and Wenhui Que, licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

When sharing the data, indicate whether you made changes and retain any previous modification notices.

For commercial use outside the permissions granted by these licenses, please contact the authors to request separate permission.
