# 🌾 Krishi QA — Indian Agricultural Question Answering

Fine-tuned `flan-t5-base` on the **BhashaBench-Krishi (BBK)** benchmark — India's first large-scale agricultural AI evaluation dataset.

---

## 📂 Repository Structure

```
krishi-qa/
├── kaggle_finetune.ipynb   # Full training pipeline (run on Kaggle GPU)
├── app.py                  # Gradio UI (deploy to HF Spaces)
├── requirements.txt        # Python dependencies
└── README.md
```

---

## 🚀 How to Run (Step by Step)

### Step 1 — Fine-tune on Kaggle

1. Upload `kaggle_finetune.ipynb` to [Kaggle Notebooks](https://kaggle.com/notebooks)
2. Enable GPU: **Settings → Accelerator → GPU T4 x2**
3. Add your HF token: **Add-ons → Secrets → `HF_TOKEN`**
4. Edit **Cell 15**: set `HF_USERNAME = "your-huggingface-username"`
5. Run all cells — model trains for ~5 epochs and auto-pushes to HF Hub

> ⏱️ Expected training time: ~30–60 min on T4 GPU

---


## 📊 Dataset — BhashaBench-Krishi

| Property | Value |
|---|---|
| Source | `bharatgenai/BhashaBench-Krishi` |
| Size | ~15,405 questions |
| Languages | English, Hindi |
| Question Types | MCQ, Fill in Blanks, Assertion-Reasoning, Match the Column |
| Domain | Indian agriculture, crop science, government schemes |
| Access | Gated (HF token required) |

---

## 🧠 Model Details

| Property | Value |
|---|---|
| Base Model | `google/flan-t5-base` |
| Task | Seq2Seq MCQ — input → option letter (A/B/C/D) |
| Training | 5 epochs, lr=3e-4, batch=16, fp16 |
| Metric | Exact Match Accuracy |

---

## 📌 Citation

```bibtex
@misc{bhashabench2024,
  title  = {BhashaBench: A Multi-task Multilingual Benchmark for Indian LLMs},
  author = {BharatGen AI, IIT Bombay TIH},
  year   = {2024},
  url    = {https://huggingface.co/datasets/bharatgenai/BhashaBench-Krishi}
}
```
