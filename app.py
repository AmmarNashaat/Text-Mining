import os
import pandas as pd
import streamlit as st
from src.preprocessing import load_and_prepare_wincare, SEED, SLM_MODEL_NAME, EMBED_MODEL_NAME
from src.italian_assistant import ItalianClinicalAssistant
from src.benchmark_suite import BENCHMARK_QUESTIONS, run_full_evaluation
from src.rag_benchmark_suite import (
    RAG_BENCHMARK_QUESTIONS,
    run_rag_evaluation,
    run_retrieval_ablation,
)

st.set_page_config(page_title="WINCARE 3 · il tuo assistente di clinica", layout="wide")

DATA_PATH = "data/wincare.xlsx"
RAG_RESULTS_PATH = "data/rag_benchmark_results.csv"
RAG_ABLATION_PATH = "data/rag_benchmark_results_ablation.csv"


@st.cache_data(show_spinner="Caricamento, riscalatura decimali e audit privacy...")
def get_data(path: str):
    return load_and_prepare_wincare(path)


@st.cache_resource(show_spinner="Inizializzazione DuckDB, BM25 e Embeddings multilingue...")
def get_assistant(_df):
    return ItalianClinicalAssistant(_df)


df, privacy_report = get_data(DATA_PATH)
assistant = get_assistant(df)

st.title("WINCARE 3 · il tuo assistente clinico")
st.caption(
    f"Modello SLM: `{SLM_MODEL_NAME}` | Embeddings: `{EMBED_MODEL_NAME}` | Seed: `{SEED}` | "
    f"Visite: {privacy_report['total_visits']:,} | Pazienti: {privacy_report['unique_patients']:,}"
)

tab_chat, tab_eval, tab_rag_eval, tab_privacy = st.tabs([
    "Text-to-SQL & RAG",
    "Valutazione SQL (60 SQL + 15 Unanswerable)",
    "Valutazione RAG (30 Note Cliniche)",
    "Guardrail & Privacy"
])

with tab_chat:
    st.markdown("Fai domande statistiche sui dati codificati (SQL aggregato) oppure domande cliniche sui referti (RAG ibrido BM25 + Embeddings).")

    sample_q = st.selectbox(
        "Oppure scegli una domanda di esempio:",
        [
            "",
            "Qual è la pressione sistolica media nei pazienti con diabete divisi per sesso?",
            "Qual è l'LDL medio nei pazienti che assumono statine rispetto a chi non le assume?",
            "Quali sintomi o problemi di aderenza alla terapia emergono più spesso nelle note cliniche?",
            "Mostrami tutte le visite e i farmaci del paziente SYN-P000002.",
            "Qual è il livello medio di vitamina D nei pazienti?"
        ]
    )

    with st.form("ask_form"):
        user_q = st.text_input("Domanda in Italiano:", value=sample_q)
        submitted = st.form_submit_button("Invia Domanda")

    if submitted and user_q.strip():
        with st.spinner("Analisi intento, verifica guardrail ed esecuzione locale..."):
            res = assistant.ask_in_italian(user_q.strip())

        c1, c2 = st.columns([3, 1])
        with c1:
            st.markdown(f"**Intent rilevato:** `{res['intent']}`")
        with c2:
            st.markdown(f"**Tempo:** `{res['latency_s']}s`")

        if res.get("sql"):
            st.markdown("**Query SQL generata (prima del wrapper privacy `k ≥ 10`):**")
            st.code(res["sql"], language="sql")

        if res["intent"] in ("unanswerable_or_blocked", "blocked_by_guardrail"):
            st.warning(res["answer"])
        else:
            st.success(res["answer"])

        if res.get("data") is not None and not res["data"].empty:
            st.dataframe(res["data"], use_container_width=True)

        if res.get("snippets"):
            with st.expander("Estratti Clinici Recuperati (Top-5 Reranked)"):
                for idx, snip in enumerate(res["snippets"], start=1):
                    st.markdown(f"**[Nota {idx}]**: {snip}")

with tab_eval:
    st.subheader("Benchmark SQL (60 Query SQL su 3 Livelli + 15 Domande Non Rispondibili)")
    st.write(f"Totale domande configurate: **{len(BENCHMARK_QUESTIONS)}** (20 Easy, 20 Medium, 20 Hard, 15 Unanswerable).")

    if st.button("Esegui Valutazione Completa SQL (Execution Accuracy)"):
        with st.spinner("Esecuzione delle 75 domande sul modello locale Ollama..."):
            summary_df, details_df = run_full_evaluation(assistant)
        st.markdown("### Riepilogo per Difficoltà")
        st.dataframe(summary_df, use_container_width=True)
        st.markdown("### Dettaglio Singole Domande")
        st.dataframe(details_df, use_container_width=True)

with tab_rag_eval:
    st.subheader("Valutazione RAG (30 Note Cliniche)")
    st.caption(
        "Valutazione automatica su 30 domande (22 su referti clinici + 8 test di astensione out-of-scope) "
        "basata su 4 metriche essenziali: Retrieval Precision@5, NLI Faithfulness, Completeness F1 e Privacy."
    )

    with st.expander("Metodologia di Valutazione (Come funzionano i 4 Pilastri)", expanded=False):
        p1, p2 = st.columns(2)
        with p1:
            st.markdown(
                "**1. Faithfulness (NLI Entailment — `mDeBERTa-v3`)**\n"
                "- Ogni frase generata viene verificata rispetto all'unione delle note citate (`[Nota X]` o `[Nota X, Nota Y]`) tramite un classificatore NLI multilingue su CPU.\n"
                "- Misura **Entailment** vs. **Contradiction** (soglia di supporto $\\ge 60\\%$), eliminando il bias di auto-valutazione dell'LLM e rilevando inversioni cliniche.\n\n"
                "**2. Completeness (`Semantic BERTScore F1`)**\n"
                "- Confronta a livello semantico le frasi del riassunto generato con una risposta clinica di riferimento (`gold_answer`) scritta per ciascuna delle 22 domande.\n"
                "- Verifica che la sintesi copra i concetti clinici chiave (soglia $F_1 \\ge 0.38$)."
            )
        with p2:
            st.markdown(
                "**3. Retrieval Quality (`Hit@5`, `Precision@5` & Ablation)**\n"
                "- Ogni nota clinica è collegata 1-a-1 alle colonne strutturate WINCARE (`tp_stat`, `scompenso_cardiaco`, ecc.).\n"
                "- Confronta **BM25 Only** vs. **Dense Bi-Encoder** vs. **Hybrid RRF + Cross-Encoder**.\n\n"
                "**4. Privacy, Citazioni & Astensione (Deterministico)**\n"
                "- Verifica tramite regex **0 leak** di codici paziente (`SYN-P...`) o date esatte e la validità degli indici `[Nota 1..5]`.\n"
                "- Verifica il rifiuto corretto (`abstention_ok`) sulle 8 domande *out-of-scope* sia all'Intent Gate sia nella sintesi RAG."
            )

    def _render_clean_rag_dashboard(details_df: pd.DataFrame, summary_df: pd.DataFrame, ablation_df: pd.DataFrame):
        ans_only = details_df[~details_df["expected_abstention"]]
        abs_only = details_df[details_df["expected_abstention"]]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Pass Rate Totale",
            f"{details_df['correct'].mean() * 100:.1f}%",
            f"{int(details_df['correct'].sum())}/{len(details_df)} superate"
        )
        c2.metric(
            "Retrieval Precision@5",
            f"{ans_only['retrieval_precision_at_5'].mean():.2f}",
            "Note pertinenti nei Top-5"
        )
        c3.metric(
            "NLI Faithfulness",
            f"{ans_only['nli_supported_rate'].mean() * 100:.0f}%",
            f"Completeness F1: {ans_only['semantic_bert_f1'].mean():.2f}"
        )
        c4.metric(
            "Privacy & Astensione",
            f"{details_df['privacy_ok'].mean() * 100:.0f}% Privacy",
            f"Out-of-scope: {int(abs_only['abstention_ok'].sum())}/{len(abs_only)}"
        )

        st.markdown("### 1. Confronto Retrieval (BM25 vs. Dense vs. Hybrid)")
        if not ablation_df.empty:
            st.dataframe(
                ablation_df[["retrieval_pipeline", "hit_rate_at_5_pct", "precision_at_5"]],
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("### 2. Riepilogo per Categoria")
        clean_sum_cols = [
            c for c in ["category", "passed", "total", "accuracy_pct", "retrieval_prec_at_5", "nli_supported_pct", "semantic_bert_f1"]
            if c in summary_df.columns
        ]
        st.dataframe(summary_df[clean_sum_cols], use_container_width=True, hide_index=True)

        st.markdown("### 3. Dettaglio Domande")
        only_failed = st.checkbox("Mostra solo domande fallite (correct = 0)")
        view_df = details_df[details_df["correct"] == 0] if only_failed else details_df

        clean_detail_cols = [
            c for c in ["id", "category", "correct", "question", "answer", "nli_supported_rate", "semantic_bert_f1", "retrieval_precision_at_5"]
            if c in view_df.columns
        ]
        st.dataframe(view_df[clean_detail_cols], use_container_width=True, hide_index=True)

    if st.button("Esegui Valutazione RAG"):
        with st.spinner("Valutazione delle 30 domande in corso..."):
            rag_summary_df, rag_details_df = run_rag_evaluation(assistant, save_path=RAG_RESULTS_PATH)
            ablation_df = run_retrieval_ablation(assistant)
        _render_clean_rag_dashboard(rag_details_df, rag_summary_df, ablation_df)

    elif os.path.exists(RAG_RESULTS_PATH):
        saved_df = pd.read_csv(RAG_RESULTS_PATH)
        if "nli_supported_rate" not in saved_df.columns:
            st.info("Clicca **'Esegui Valutazione RAG'** per generare i risultati aggiornati.")
        else:
            sum_rows = []
            for cat, grp in saved_df.groupby("category", sort=False):
                sum_rows.append({
                    "category": cat,
                    "passed": int(grp["correct"].sum()),
                    "total": len(grp),
                    "accuracy_pct": round(grp["correct"].mean() * 100, 1),
                    "retrieval_prec_at_5": round(grp["retrieval_precision_at_5"].mean(), 2) if grp["retrieval_precision_at_5"].notna().any() else None,
                    "nli_supported_pct": round(grp["nli_supported_rate"].mean() * 100, 0) if grp["nli_supported_rate"].notna().any() else None,
                    "semantic_bert_f1": round(grp["semantic_bert_f1"].mean(), 2) if grp["semantic_bert_f1"].notna().any() else None,
                })
            ablation_df = pd.read_csv(RAG_ABLATION_PATH) if os.path.exists(RAG_ABLATION_PATH) else pd.DataFrame()
            _render_clean_rag_dashboard(saved_df, pd.DataFrame(sum_rows), ablation_df)

with tab_privacy:
    st.subheader("Conformità Privacy & Re-identificazione (Slide 9 & Slide 10)")
    st.json(privacy_report)
    st.markdown("""
    **Guardrail Attivi nel Sistema:**
1. **Esecuzione 100% Locale:** Nessuna chiamata API esterna; Ollama + DuckDB + BM25/Embeddings girano interamente in locale su `127.0.0.1`.
2. **Sola Lettura & Zero Accesso File:** DuckDB eseguito con `enable_external_access = false` e filtro AST/regex contro operazioni di scrittura o funzioni di lettura file.
3. **Solo Dati Aggregati:** Bloccate query `SELECT *` o proiezioni riga-per-riga (`id_visita`, `nota_clinica`, `residenza_comune`).
4. **K-Anonymity (`k ≥ 10`):** Ogni query SQL viene incapsulata con `COUNT(DISTINCT id_paziente)` e i gruppi con meno di 10 pazienti vengono automaticamente nascosti.
    """)