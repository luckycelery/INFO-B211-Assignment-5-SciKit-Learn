from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import pandas as pd


# -------------------------------------------------
# Evaluation Function (Reusable for All Models)
# -------------------------------------------------
def evaluate_model(model, X_test, y_test):
    #based off of the insights pulled from .fit() from each model 
    predictions = model.predict(X_test)

    return {
        #returns the relevant metrics used for comparison of each model
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1": f1_score(y_test, predictions)
    }


# -------------------------------------------------
# Random Forest Variations
# -------------------------------------------------
def rf_default(X_train, X_test, y_train, y_test):
    #this rf model works with all defaults aside from assigned RS of 50
    model = RandomForestClassifier(random_state=50)
    # fits the Random Forest on the training data so it can learn patterns for classification.
    model.fit(X_train, y_train)
    #calls evaluation model to pull metrics from the model
    return evaluate_model(model, X_test, y_test)


def rf_more_trees(X_train, X_test, y_train, y_test):
    #this rf model specifies the number of estimators of 200 and keeps RS of 50
    model = RandomForestClassifier(n_estimators=200, random_state=50)
    # fits the Random Forest on the training data so it can learn patterns for classification.
    model.fit(X_train, y_train)
    #calls evaluation model to pull metrics from the model in alignement with testing data
    return evaluate_model(model, X_test, y_test)


def rf_entropy(X_train, X_test, y_train, y_test):
    #this rf has an assigned criterion of entropy and keeps the RS of 50
    model = RandomForestClassifier(criterion="entropy", random_state=50)
    # fits the Random Forest on the training data so it can learn patterns for classification.
    model.fit(X_train, y_train)
    #calls evaluation model to pull metrics from the model in alignement with testing data
    return evaluate_model(model, X_test, y_test)


# -------------------------------------------------
# SVC Variations
# -------------------------------------------------
def svc_linear(X_train, X_test, y_train, y_test):
    #ths svc model has a linear kernel and a RS of 50
    model = SVC(kernel='linear', random_state=50)
    #mathematically finds boundary that sepparates the two classes and maximizes margins
    model.fit(X_train, y_train)
    #calls evaluation model to pull metrics from the model in alignement with testing data
    return evaluate_model(model, X_test, y_test)


def svc_rbf(X_train, X_test, y_train, y_test):
    #this svc model has a kernel of rbf, C value of 1 and keeps RS of 50
    model = SVC(kernel='rbf', C=1.0, random_state=50)
    #mathematically finds boundary that sepparates the two classes and maximizes margins
    model.fit(X_train, y_train)
    #calls evaluation model to pull metrics from the model in alignement with testing data
    return evaluate_model(model, X_test, y_test)


def svc_high_c(X_train, X_test, y_train, y_test):
    #this svc model keeps the kernel of rbf but increases the C value to 10 and keeps RS of 50
    model = SVC(kernel='rbf', C=10.0, random_state=50)
    #mathematically finds boundary that sepparates the two classes and maximizes margins
    model.fit(X_train, y_train)
    #calls evaluation model to pull metrics from the model in alignement with testing data
    return evaluate_model(model, X_test, y_test)


# -------------------------------------------------
# KNN Variations
# -------------------------------------------------
def knn_5(X_train, X_test, y_train, y_test):
    #this knn model keeps defaults and assigns n_neighbors to 5
    model = KNeighborsClassifier(n_neighbors=5)
    #stores the training data 
    model.fit(X_train, y_train)
    #calls evaluation model to pull metrics from the model in alignement with testing data
    return evaluate_model(model, X_test, y_test)


def knn_10(X_train, X_test, y_train, y_test):
    #this knn model keeps defaults but changes n_neighbors to 10
    model = KNeighborsClassifier(n_neighbors=10)
    #stores the training data 
    model.fit(X_train, y_train)
    #calls evaluation model to pull metrics from the model in alignement with testing data
    return evaluate_model(model, X_test, y_test)


def knn_distance(X_train, X_test, y_train, y_test):
    #this knn model keeps most defualts and reverts n_neighbors back to 5 but applies weight according to distance
    model = KNeighborsClassifier(n_neighbors=5, weights="distance")
    #stores the training data
    model.fit(X_train, y_train)
    #calls evaluation model to pull metrics from the model in alignement with testing data
    return evaluate_model(model, X_test, y_test)

# -------------------------------------------------
# Main Execution of Program
# -------------------------------------------------
if __name__ == "__main__":

    # Load dataset and designate x_data and y_data for data splitting
    BC_Data = datasets.load_breast_cancer()

    X_data = BC_Data.data
    y_data = BC_Data.target

    #print basic metrics to terminal for viewing 
    print("Feature count:", X_data.shape[1])
    print("Sample count:", X_data.shape[0])

    # Train/test split for use in the models
    X_train, X_test, y_train, y_test = train_test_split(
        X_data, y_data, test_size=0.2, random_state=50
    )

    results = []

    # Random Forest metrics are appended to results with clean formatting
    results.append({"Model": "RandomForest", "Variant": "Default", **rf_default(X_train, X_test, y_train, y_test)})
    results.append({"Model": "RandomForest", "Variant": "200 Trees", **rf_more_trees(X_train, X_test, y_train, y_test)})
    results.append({"Model": "RandomForest", "Variant": "Entropy", **rf_entropy(X_train, X_test, y_train, y_test)})

    # SVC metrics are appended to results with clean formatting
    results.append({"Model": "SVC", "Variant": "Linear", **svc_linear(X_train, X_test, y_train, y_test)})
    results.append({"Model": "SVC", "Variant": "RBF", **svc_rbf(X_train, X_test, y_train, y_test)})
    results.append({"Model": "SVC", "Variant": "High C", **svc_high_c(X_train, X_test, y_train, y_test)})

    # KNN metrics are appended to results with clean formatting
    results.append({"Model": "KNN", "Variant": "k=5", **knn_5(X_train, X_test, y_train, y_test)})
    results.append({"Model": "KNN", "Variant": "k=10", **knn_10(X_train, X_test, y_train, y_test)})
    results.append({"Model": "KNN", "Variant": "Distance Weight", **knn_distance(X_train, X_test, y_train, y_test)})

    # Convert results into a DataFrame
    df = pd.DataFrame(results)

    # Save DF to CSV
    df.to_csv("model_comparison_full.csv", index=False)

    #Print out instructions to terminal to access the table in external csv
    print("\nResults saved to model_comparison_full.csv")
    print(df)