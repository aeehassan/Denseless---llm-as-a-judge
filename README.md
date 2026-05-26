## Folder Structure

```
eval/
│
├── data/
│   ├── eval_dataset.xlsx          ← master Excel file
│   ├── eval_dataset.json          ← converted from Excel (one-time)
│   ├── eval_result.xlsx           ← compiled evaluation results from each metric's jsons (one-time)
│   │
│   ├── condensed_notes/           ← for Comprehension Support
│   │   ├── student_1019_{topic}_{timestamp}.pdf
│   │   ├── student_1019_{topic}_{timestamp}.pdf
│   │   └── ...
│   │
│   └── quiz_data/                 ← for Feedback Quality
│       ├── student_1019_{topic}_{timestamp}.json
│       ├── student_1019_{topic}_{timestamp}.json
│       └── ...
│
├── compiled results/
│   ├── build_excel.py             ← compiles all {metric_result}.json into one Excel file in data/
│   ├── content_grounding.json     ← pasted from content_grounding/results.json
│   ├── comprehension_support.json ← pasted from comprehension_support/results.json
│   ├── feedback_quality.json      ← pasted from feedback_quality/results.json
│   ├── personalization_quality.json ← pasted from personalization_quality/results.json
│   │
│   ├── llm_as_a_judge.xlsx            ← created by human user 
│
├── content_grounding/
│   ├── evaluate.py
│   └── results.json
│
├── comprehension_support/
│   ├── evaluate.py
│   └── results.json
│
├── feedback_quality/
│   ├── evaluate.py
│   └── results.json
│
├── personalization_quality/
│   ├── evaluate.py
│   └── results.json
│
└── convert_dataset.py             ← one-time Excel → JSON converter
```

---

## JSON Dataset Structure

Each metric has its own key in the JSON — 50 pairs each.

```json
{
  "content_grounding": [
    {
      "pair_id": "001",
      "student_question": "...",
      "source_chunks": "...",
      "qa_output": "..."
    }
  ],
  "comprehension_support": [
    {
      "pair_id": "001",
      "topic_title": "...",
      "learner_pace": "Slow | Moderate | Fast",
      "notes_file": "pair_001.txt"
    }
  ],
  "feedback_quality": [
    {
      "pair_id": "001",
      "overall_quiz_score": 64,
      "feedback_given": "...",
      "quiz_file": "pair_001.json"
    }
  ],
  "personalization_quality": [
    {
      "pair_id": "001",
      "student_question": "...",
      "ltm_memories": ["...", "...", "..."],
      "qa_output": "..."
    }
  ]
}
```

---

## Per-Script Logic

### content_grounding/evaluate.py
```
1. Load eval_dataset.json → extract content_grounding list
2. For each pair:
   a. Inject student_question, source_chunks, qa_output into user turn
   b. Call gpt-4.1 with system prompt + user turn
   c. Parse JSON response → extract reasoning + verdict
   d. Append {pair_id, reasoning, verdict} to results list
3. Write results list → results.json
```

### comprehension_support/evaluate.py
```
1. Load eval_dataset.json → extract comprehension_support list
2. For each pair:
   a. Read condensed_notes/{notes_file} from data/condensed_notes/
   b. Inject topic_title, learner_pace, condensed_notes into user turn
   c. Call gpt-4.1 with system prompt + user turn
   d. Parse JSON response → extract reasoning + verdict
   e. Append {pair_id, reasoning, verdict} to results list
3. Write results list → results.json
```

### feedback_quality/evaluate.py
```
1. Load eval_dataset.json → extract feedback_quality list
2. For each pair:
   a. Read quiz_data/{quiz_file} from data/quiz_data/
   b. Inject quiz_data, overall_quiz_score, feedback_given into user turn
   c. Call gpt-4.1 with system prompt + user turn
   d. Parse JSON response → extract reasoning + verdict
   e. Append {pair_id, reasoning, verdict} to results list
3. Write results list → results.json
```

### personalization_quality/evaluate.py
```
1. Load eval_dataset.json → extract personalization_quality list
2. For each pair:
   a. Inject student_question, ltm_memories, qa_output into user turn
   b. Call gpt-4.1 with system prompt + user turn
   c. Parse JSON response → extract reasoning + verdict
   d. Append {pair_id, reasoning, verdict} to results list
3. Write results list → results.json
```

---

## Results File Structure (same shape for all 4)

```json
[
  {
    "pair_id": "001",
    "verdict": "Good",
    "reasoning": "..."
  },
  {
    "pair_id": "002",
    "verdict": "Bad",
    "reasoning": "..."
  }
]
```

---

## convert_dataset.py Logic
```
1. Read eval_dataset.xlsx using pandas
2. Each sheet corresponds to one metric
3. Convert each sheet to a list of dicts
4. Write combined dict → eval_dataset.json
```

This means your Excel file should have **4 named sheets** — one per metric — with columns matching the JSON fields above.

---

This plan is clean, reproducible, and keeps each metric fully self-contained. 

 Here's a quick reference for getting the eval running:

---

## Setup & Usage

**Install dependencies:**
```bash
pip install langchain-openai pandas openpyxl python-dotenv pymupdf
```

**Set your API key:**
```bash
.env
```

**Step 1 — Convert your Excel dataset:**
```bash
python eval/convert_dataset.py
```

**Step 2 — Run each evaluator independently to get results.json:**
```bash
python eval/content_grounding/evaluate.py
python eval/comprehension_support/evaluate.py
python eval/feedback_quality/evaluate.py
python eval/personalization_quality/evaluate.py
```

**Step 3 — Store each results.json in compiled results with the metric name:**
```cmd
compiled results/
├── content_grounding.json       ← copied from content_grounding/results.json
├── comprehension_support.json   ← copied from comprehension_support/results.json
├── feedback_quality.json        ← copied from feedback_quality/results.json
├── personalization_quality.json ← copied from personalization_quality/results.json
```

**Step 4 — Convert results to a single Excel file:**
```bash
python eval/compiled results/build_excel.py
```

**Step 5 — Create a new Excel file for data and results:**
```cmd
compiled results\llm_as_a_judge.xlsx
```

**Step 6 — Copy the contents of each sheet in eval_dataset.xlsx and eval_result.xlsx into llm_as_a_judge.xlsx**

**Step 7 — Compute the score for each metric:**
```excel
=ROUND(COUNTIF({cell_range_of_verdict_column},"Good")/50 * 100, 1)   → For all metrics except comprehension_support
=ROUND(COUNTIF({cell_range_of_verdict_column},"Good")/51 * 100, 1)   → For comprehension_support (51 pairs)
```


---

## A Few Things to Note

**PARSE_ERROR in results** — if gpt-4.1 returns something that isn't clean JSON, the script captures the raw output in `reasoning` rather than crashing, so no pair is silently lost. You can inspect those manually.

**`results.json` is written progressively** — meaning if you rerun a script it overwrites the previous results file, so save a copy before rerunning if you need to compare runs. 
