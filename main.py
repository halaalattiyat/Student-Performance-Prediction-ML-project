import os
import sys

# Fixing path issues
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.preprocessor import load_and_clean_data, prepare_features
from src.model_trainer import get_models, train_and_evaluate
from src.visualizer import plot_feature_importance, plot_model_comparison

def main():
    # Create results directory if it doesn't exist
    if not os.path.exists('results'):
        os.makedirs('results')

    print("--- 1. Loading and Preprocessing Data ---")
    # Make sure the path to your CSV is correct
    df = load_and_clean_data('data/student_performance.csv')
    X_train, X_test, y_train, y_test, feat_names = prepare_features(df)

    print("--- 2. Training Models (Comparing 6 Algorithms) ---")
    models = get_models()
    results = train_and_evaluate(models, X_train, X_test, y_train, y_test)

    print("\n--- 3. Model Results ---")
    for name, res in results.items():
        print(f"Model: {name:20} | Accuracy: {res['accuracy']:.4f}")

    print("\n--- 4. Generating Visualizations ---")
    plot_model_comparison(results)
    
    # Analyze Feature Importance using Random Forest
    best_model = results["Random Forest"]["model"]
    plot_feature_importance(best_model, feat_names)

    print("\nProject execution completed successfully. Check the 'results' folder.")

if __name__ == "__main__":
    main()