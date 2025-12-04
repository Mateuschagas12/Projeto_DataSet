from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier


def get_models():
    """
    Retorna o dicionário com modelos e seus grids para o GridSearchCV.
    """
    models = {
        "DecisionTree": (
            DecisionTreeClassifier(),
            {
                "classifier__max_depth": [3, 5, 10],
                "classifier__criterion": ["gini", "entropy"]
            }
        ),

        "KNN": (
            KNeighborsClassifier(),
            {
                "classifier__n_neighbors": [3, 5, 7],
                "classifier__weights": ["uniform", "distance"]
            }
        ),

        "NaiveBayes": (
            GaussianNB(),
            {
                "classifier__var_smoothing": [1e-9, 1e-8, 1e-7]
            }
        ),

        "LogisticRegression": (
            LogisticRegression(max_iter=3000),
            {
                "classifier__C": [0.1, 1.0, 10],
                "classifier__solver": ["lbfgs", "liblinear"]
            }
        ),

        "MLP": (
            MLPClassifier(max_iter=3000),
            {
                "classifier__hidden_layer_sizes": [(20,), (50,), (50, 30)],
                "classifier__activation": ["relu", "tanh"]
            }
        ),
    }

    return models
