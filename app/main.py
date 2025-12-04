from preprocess import load_dataset, prepare_data
from models import get_models
from evaluation import evaluate_models


def main():
    print("\n=== IA Project: Comparação de Classificadores ===")

    df = load_dataset()
    print("\nPrimeiras linhas do dataset:")
    print(df.head())

    X, y = prepare_data(df)

    models = get_models()

    results_df = evaluate_models(X, y, models)

    print("\n\n===== RESULTADOS FINAIS =====")
    print(results_df)

    results_df.to_csv("resultados_classificacao.csv", index=False)
    print("\nArquivo salvo: resultados_classificacao.csv")


if __name__ == "__main__":
    main()
