"""
🌾 Krishi QA — Agricultural Question Answering App
Fine-tuned on BhashaBench-Krishi (bharatgenai) dataset

Deploy to HuggingFace Spaces:
  - Runtime: CPU (or GPU for faster inference)
  - SDK: Gradio
"""

import gradio as gr
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import torch
import os

# ── Config ───────────────────────────────────────────────────────────────────
# ⚠️  Replace with your actual HuggingFace repo after training
MODEL_REPO = os.environ.get("MODEL_REPO", "Noparking123/krishi-qa-flan-t5")
DEVICE = 0 if torch.cuda.is_available() else -1

print(f"Loading model from: {MODEL_REPO}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_REPO)
model.eval()

qa_pipeline = pipeline(
    "text2text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=16,
    device=DEVICE
)

OPTION_LABELS = ["A", "B", "C", "D"]

OPTION_COLORS = {
    "A": "#4CAF50",
    "B": "#2196F3",
    "C": "#FF9800",
    "D": "#9C27B0",
}

EXAMPLE_QS = [
    [
        "What is the recommended spacing for paddy cultivation under SRI method?",
        "25×25 cm", "20×20 cm", "30×30 cm", "15×15 cm"
    ],
    [
        "Which fertilizer is most suitable for nitrogen deficiency in wheat?",
        "Urea", "Single Super Phosphate", "Muriate of Potash", "Zinc Sulphate"
    ],
    [
        "The Minimum Support Price (MSP) for crops in India is recommended by which body?",
        "NABARD", "CACP", "FCI", "APMC"
    ],
    [
        "Which soil type is best suited for cotton cultivation?",
        "Sandy soil", "Alluvial soil", "Black/Regur soil", "Laterite soil"
    ],
    [
        "Kisan Credit Card (KCC) scheme was introduced in which year?",
        "1995", "1998", "2001", "2004"
    ],
]


def predict(question: str, opt_a: str, opt_b: str, opt_c: str, opt_d: str):
    """Run model inference and return formatted results."""
    question = question.strip()
    opts = [opt_a.strip(), opt_b.strip(), opt_c.strip(), opt_d.strip()]

    if not question:
        return "❌ Please enter a question.", "", ""

    # Build the same format used during training
    options_str = " ".join([f"{OPTION_LABELS[i]}. {opts[i]}" for i in range(4) if opts[i]])
    if options_str:
        input_text = f"question: {question} options: {options_str}"
    else:
        input_text = f"question: {question}"

    result = qa_pipeline(input_text)[0]["generated_text"].strip().upper()
    predicted_letter = result[0] if result and result[0] in OPTION_LABELS else result

    # Build explanation card
    if predicted_letter in OPTION_LABELS:
        idx = OPTION_LABELS.index(predicted_letter)
        predicted_answer = opts[idx] if opts[idx] else "(no option provided)"
        explanation = f"The model predicts **Option {predicted_letter}: {predicted_answer}**"
    else:
        predicted_answer = result
        explanation = f"Model output: **{result}**"

    # Build options HTML
    options_html = "<div style='display:flex;flex-direction:column;gap:8px;margin-top:12px'>"
    for i, (label, opt) in enumerate(zip(OPTION_LABELS, opts)):
        if not opt:
            continue
        is_predicted = label == predicted_letter
        bg = "#e8f5e9" if is_predicted else "#f5f5f5"
        border = f"2px solid {OPTION_COLORS.get(label, '#ccc')}" if is_predicted else "1px solid #ddd"
        icon = "✅ " if is_predicted else ""
        options_html += (
            f"<div style='padding:10px 14px;background:{bg};border:{border};"
            f"border-radius:8px;font-size:15px'>"
            f"<strong>{icon}{label}.</strong> {opt}</div>"
        )
    options_html += "</div>"

    return predicted_letter, explanation, options_html


def load_example(example):
    """Fill form from example list."""
    return example[0], example[1], example[2], example[3], example[4]


# ── UI ────────────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="🌾 Krishi QA — Agricultural AI",
    theme=gr.themes.Default(
        primary_hue="green",
        secondary_hue="emerald",
        font=[gr.themes.GoogleFont("Noto Sans"), "sans-serif"]
    ),
    css="""
        .header-box {
            background: linear-gradient(135deg, #1b5e20 0%, #388e3c 50%, #66bb6a 100%);
            padding: 28px 32px;
            border-radius: 14px;
            color: white;
            margin-bottom: 20px;
        }
        .header-box h1 { margin: 0; font-size: 2rem; }
        .header-box p  { margin: 6px 0 0; opacity: 0.9; font-size: 1.05rem; }
        .result-badge {
            font-size: 3rem;
            font-weight: 800;
            text-align: center;
            padding: 20px;
            border-radius: 12px;
            background: #e8f5e9;
            border: 3px solid #4caf50;
        }
        footer { display: none !important; }
    """
) as demo:

    # Header
    gr.HTML("""
        <div class="header-box">
            <h1>🌾 Krishi QA — Agricultural Question Answering</h1>
            <p>Fine-tuned on <strong>BhashaBench-Krishi</strong> | Indian agricultural domain | English & Hindi</p>
        </div>
    """)

    with gr.Row():
        # ── Input Column ──────────────────────────────
        with gr.Column(scale=3):
            question_input = gr.Textbox(
                label="📝 Question",
                placeholder="Enter your agricultural question here...",
                lines=3
            )

            gr.Markdown("**Options** *(leave blank for open-ended questions)*")
            with gr.Row():
                opt_a = gr.Textbox(label="A.", placeholder="Option A")
                opt_b = gr.Textbox(label="B.", placeholder="Option B")
            with gr.Row():
                opt_c = gr.Textbox(label="C.", placeholder="Option C")
                opt_d = gr.Textbox(label="D.", placeholder="Option D")

            submit_btn = gr.Button("🔍 Get Answer", variant="primary", size="lg")
            clear_btn  = gr.Button("🗑️ Clear", variant="secondary")

        # ── Output Column ─────────────────────────────
        with gr.Column(scale=2):
            gr.Markdown("### 🎯 Prediction")
            predicted_letter = gr.Textbox(
                label="Predicted Answer",
                interactive=False,
                elem_classes=["result-badge"]
            )
            explanation_out  = gr.Markdown()
            options_html_out = gr.HTML()

    # Examples
    gr.Markdown("---\n### 📚 Try Example Questions")
    for ex in EXAMPLE_QS:
        with gr.Row():
            ex_btn = gr.Button(f"📌 {ex[0][:70]}...", size="sm")
            ex_btn.click(
                fn=lambda e=ex: e,
                inputs=[],
                outputs=[question_input, opt_a, opt_b, opt_c, opt_d]
            )

    # Event handlers
    submit_btn.click(
        fn=predict,
        inputs=[question_input, opt_a, opt_b, opt_c, opt_d],
        outputs=[predicted_letter, explanation_out, options_html_out]
    )
    clear_btn.click(
        fn=lambda: ("", "", "", "", "", "", "", ""),
        inputs=[],
        outputs=[question_input, opt_a, opt_b, opt_c, opt_d,
                 predicted_letter, explanation_out, options_html_out]
    )
    question_input.submit(
        fn=predict,
        inputs=[question_input, opt_a, opt_b, opt_c, opt_d],
        outputs=[predicted_letter, explanation_out, options_html_out]
    )

    gr.Markdown("""
    ---
    **Model**: `flan-t5-base` fine-tuned on BhashaBench-Krishi  
    **Dataset**: ~15,405 MCQ questions on Indian agriculture (English + Hindi)  
    **Topics**: Crop cultivation, fertilizers, government schemes, soil science, pest management & more
    """)

if __name__ == "__main__":
    demo.launch(share=True)
