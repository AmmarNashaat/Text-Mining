from src.preprocessing import load_and_prepare_wincare
from src.italian_assistant import ItalianClinicalAssistant
from src.benchmark_suite import run_full_evaluation

DATA_PATH = "data/wincare.xlsx"

if __name__ == "__main__":
    df, privacy_report = load_and_prepare_wincare(DATA_PATH)
    print("\n=== SLIDE 10 PRIVACY & DE-IDENTIFICATION AUDIT ===")
    for k, v in privacy_report.items():
        print(f"  {k}: {v}")

    assistant = ItalianClinicalAssistant(df)
    summary_df, details_df = run_full_evaluation(assistant)

    print("\n=== SLIDE 9 EXECUTION ACCURACY BENCHMARK (60 SQL + 15 UNANSWERABLE) ===")
    print(summary_df.to_string(index=False))

    details_df.to_csv("data/eval_results.csv", index=False)
    print("\nSaved detailed per-question logs to data/eval_results.csv")