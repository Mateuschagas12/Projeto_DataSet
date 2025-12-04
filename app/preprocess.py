import pandas as pd
import kagglehub
import os

def load_dataset():
    """
    Faz download automático do dataset no KaggleHub
    e retorna o dataframe carregado.
    """
    print("📥 Baixando dataset do KaggleHub...")
    path = kagglehub.dataset_download("fedesoriano/heart-failure-prediction")

    print("Dataset salvo em:", path)

    # O arquivo correto está dentro da pasta retornada
    csv_path = os.path.join(path, "heart.csv")

    df = pd.read_csv(csv_path)
    return df


def prepare_data(df):
    """
    Separa atributos e rótulos.
    Nenhum pré-processamento adicional é necessário para este dataset.
    """
    X = df.drop("HeartDisease", axis=1)
    y = df["HeartDisease"]
    return X, y
