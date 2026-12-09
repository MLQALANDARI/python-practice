
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix,accuracy_score
from sklearn.ensemble import RandomForestClassifier

def main():
    # 1.load data
    wine = load_wine()
    # Create dataFrame for exploration
    df = pd.DataFrame(wine.data, columns = wine.feature_names)
    df["Target"] = wine.target 
    
    # 2.Prepare Data
    x = wine.data
    y = wine.target 
    
    # Splite data into train and test sets
    x_train, x_test, y_train,  y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    
    # 3. Model 1: Decision Tree Classifier
    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(x_train, y_train)
    y_pred_dt= dt_model.predict(x_test)
    
    dt_accuracy = accuracy_score(y_test, y_pred_dt)
    dt_cm = confusion_matrix(y_test,y_pred_dt)
    # 3. Model 2: Random Forest Classifier
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(x_train, y_train)
    y_pred_rf = rf_model.predict(x_test)
    
    rf_accuracy = accuracy_score(y_test, y_pred_rf)
    rf_cm = confusion_matrix(y_test, y_pred_rf)
    
    # 5. Print results
    print(f"Decision Tree Accuracy:, {dt_accuracy:.4f} (dt_accuracy *100:.2f)%)")
    print(f"Random Forest Accuracy:, {rf_accuracy:.4f} (rf_accuracy *100:.2f)%)\n")
    print("Decision Tree Confusion Matrix:\n",dt_cm)
    print("Random Forest Confusion Matrix:\n", rf_cm)
    
    # 6. Visualize Results
    model = ["Decision Tree", "Random Forest"]
    accuracies = [dt_accuracy, rf_accuracy]
    plt.bar(model, accuracies, color= ['skyblue', 'lightgreen'])
    plt.title("Model Accurcy Comparison")
    plt.xlabel("Machine Learning Model")
    plt.ylabel("Accuracy")
    plt.ylim(0,1.1)
    
    # Add text labels on top of bars
    for i,v in enumerate(accuracies):
        plt.text(i, v + 0.02, f"{v:.4f}", ha='center', fontweight='bold')
    plt.show()
if __name__ == "__main__":
    main()
